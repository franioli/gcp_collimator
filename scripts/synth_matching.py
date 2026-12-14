"""Generate a synthetic dataset of image pairs for template-matching evaluation.

Each pair is a clean reference image and a degraded target image of the same
scene; the point to find sits at the centre of the warp that maps one to the
other, so the true position in the target is known exactly. The dataset is
written to disk (PNG images + `pairs.csv` + `dataset.json`) and evaluated by
`scripts/eval_matching.py`, which knows nothing about how it was made. Any
dataset with the same `pairs.csv` columns (for instance real image pairs with
manual measurements) can be evaluated the same way.

Scenes (what is in the image):
    texture   band-limited random texture, no object;
    target    a survey-target-like shape (2x2 checkerboard, dark disc,
              bullseye, cross) of random type, size, rotation and oblique
              aspect on a weak random background;
    mixed     the same on a strong fine texture, plus distractor shapes;
    repeated  a lattice of identical targets (rival correlation peaks) on a
              weak background; the point is the central one.

Conditions (what is done to the target image only; the reference stays clean):
    noise (Gaussian + signal dependent), low contrast, haze, defocus blur,
    soft shadow, affine warp (rotation, scale, shear), perspective warp, a
    `hard` mix of all of them but the shadow (with rain-like streaks and
    sharpening) and an `extreme` one that adds the shadow.

The degradations follow the augmentations used to train the GCP detector of
Blanch et al. (github.com/xabierblanch/AI_GCP, GPL-3.0; only ideas and
parameter ranges are taken, no code): shear up to 15 degrees, perspective,
brightness / contrast, ISO noise, Gaussian blur, fog, rain, random shadow and
sharpening, with the keypoint carried through every geometric transform.

The displacement of the point (`shift`) and the error of the initial guess
(`guess_error`) grow with the condition, up to 50 px and 25 px: a matcher with
a search radius of 40 px (the evaluation default, always larger than the
guess error) can then still lose the point completely, as it does in practice
when the prediction is poor. Conditions also
carry large rotations (up to 60 degrees) and scale changes.

Everything is deterministic for a given `--seed`.

Usage:
    python scripts/synth_matching.py [--out DIR] [--trials N] [--seed S]
"""

from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass, fields
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

IMAGE_SIZE = 320
REF_RANGE = (100.0, 220.0)  # px, where the point of interest is drawn
TRUE_MARGIN = 20  # px, the true position keeps this far from the border
SEARCH_MARGIN = 55  # px, so a window of half template 15 + radius 40 fits at the guess
SUPERSAMPLE = 4  # sub-samples per pixel and axis when drawing shapes
PSF_SIGMA = 0.8  # px, camera blur of drawn shapes
BG_MEAN = 127.5
BG_WEAK, BG_STRONG = (0.25, 3.0), (0.6, 1.5)  # (amplitude, texture sigma)
TARGET_LOW, TARGET_HIGH = 40.0, 200.0  # dark / bright grey level of a shape
TARGET_RADIUS = (8.0, 14.0)  # px, half size
TARGET_ASPECT = (0.75, 1.0)  # minor / major axis (oblique view)
DISTRACTOR_RADIUS = (6.0, 12.0)
DISTRACTOR_DISTANCE = (25.0, 60.0)  # px from the target
N_DISTRACTORS = 3
LATTICE_SPACING = (16.0, 24.0)
LATTICE_RADIUS = (5.0, 8.0)
LATTICE_HALF = 3  # (2 * 3 + 1)^2 = 49 targets
HAZE_LEVEL = 215.0
KINDS = ("checker", "disc", "ring", "cross")

SCENES = {
    "texture": "random texture, no object",
    "target": "one target (checker, disc, ring or cross) on a weak background",
    "mixed": "one target on a strong texture with 3 distractor shapes",
    "repeated": "lattice of identical targets on a weak background (rival peaks)",
}


@dataclass(frozen=True)
class Condition:
    """Degradation of the target image."""

    name: str
    shift: float = 6.0  # max displacement of the point between the images [px per axis]
    guess_error: float = 2.0  # max distance of the initial guess from the truth [px]
    noise: float = 0.0  # Gaussian std [grey levels]
    shot: float = 0.0  # signal-dependent noise: variance += shot * intensity
    contrast: float = 1.0  # about the image mean
    brightness: float = 0.0  # additive [grey levels]
    haze: float = 0.0  # fog opacity
    blur: float = 0.0  # extra Gaussian blur sigma [px]
    shadow: float | None = None  # intensity factor on one side of an edge
    penumbra: float = 0.0  # px, width of the shadow edge
    rotation: float = 0.0  # max, degrees
    scale: float = 0.0  # max relative change
    shear: float = 0.0  # max, degrees
    perspective: float = 0.0  # max, 1/px
    streaks: int = 0  # rain-like streaks
    sharpen: float = 0.0  # unsharp-mask amount

    @property
    def description(self) -> str:
        """The non-default settings, readable."""
        text = {
            "shift": "shift up to {:g} px",
            "guess_error": "guess off by up to {:g} px",
            "noise": "noise {:g}",
            "shot": "shot noise {:g}",
            "contrast": "contrast x{:g}",
            "brightness": "brightness {:+g}",
            "haze": "haze {:g}",
            "blur": "extra blur {:g} px",
            "shadow": "shadow x{:g}",
            "penumbra": "penumbra {:g} px",
            "rotation": "rotation +-{:g} deg",
            "scale": "scale +-{:g}",
            "shear": "shear +-{:g} deg",
            "perspective": "perspective +-{:g}/px",
            "streaks": "{:g} streaks",
            "sharpen": "sharpen {:g}",
        }
        parts = []
        for f in fields(self):
            value = getattr(self, f.name)
            if f.name in text and value not in (None, 0, 0.0, 1.0):
                parts.append(text[f.name].format(value))
        return ", ".join(parts)


MID = {"shift": 15.0, "guess_error": 8.0}
CONDITIONS = [
    Condition("easy", noise=3, contrast=1.15, brightness=5),
    Condition("noisy", noise=45, shot=0.3, **MID),
    Condition("lowcontrast", noise=5, contrast=0.1, **MID),
    Condition("haze", noise=4, haze=0.85, **MID),
    Condition("blur", noise=3, blur=4.0, **MID),
    Condition("shadow", noise=3, shadow=0.45, penumbra=6, **MID),
    Condition("affine", noise=3, rotation=45, scale=0.3, shear=20, **MID),
    Condition(
        "perspective",
        noise=3,
        rotation=15,
        scale=0.15,
        perspective=0.005,
        **MID,
    ),
    Condition(
        "hard",
        shift=30.0,
        guess_error=15.0,
        noise=12,
        shot=0.08,
        contrast=0.4,
        blur=1.0,
        haze=0.3,
        rotation=25,
        scale=0.2,
        shear=10,
        perspective=0.003,
        streaks=6,
        sharpen=0.3,
    ),
    Condition(
        "extreme",
        shift=50.0,
        guess_error=25.0,
        noise=10,
        shot=0.08,
        contrast=0.5,
        blur=1.2,
        haze=0.15,
        shadow=0.6,
        penumbra=4,
        rotation=60,
        scale=0.3,
        shear=15,
        perspective=0.004,
        streaks=8,
        sharpen=0.4,
    ),
]


@dataclass(frozen=True)
class Shape:
    """A shape of a scene, placed relative to the point of interest."""

    kind: str
    dx: float
    dy: float
    radius: float
    angle: float
    aspect: float


# ------------------------------------------------------------------ primitives
def quantise(img: np.ndarray) -> np.ndarray:
    """Round to 8 bit."""
    return np.clip(np.rint(img), 0, 255).astype(np.uint8)


def texture(sigma: float, rng: np.random.Generator) -> np.ndarray:
    """Band-limited random texture (periodic), 0-255 float."""
    f = np.fft.fft2(rng.normal(size=(IMAGE_SIZE, IMAGE_SIZE)))
    fy, fx = np.meshgrid(
        np.fft.fftfreq(IMAGE_SIZE), np.fft.fftfreq(IMAGE_SIZE), indexing="ij"
    )
    f *= np.exp(-2 * (np.pi * sigma) ** 2 * (fx**2 + fy**2))
    img = np.fft.ifft2(f).real
    return 255 * (img - img.min()) / np.ptp(img)


def gaussian_blur(img: np.ndarray, sigma: float) -> np.ndarray:
    """Gaussian low-pass (periodic, FFT)."""
    fy, fx = np.meshgrid(
        np.fft.fftfreq(img.shape[0]), np.fft.fftfreq(img.shape[1]), indexing="ij"
    )
    gain = np.exp(-2 * (np.pi * sigma) ** 2 * (fx**2 + fy**2))
    return np.fft.ifft2(np.fft.fft2(img) * gain).real


def warp_image(img: np.ndarray, h: np.ndarray) -> np.ndarray:
    """`out(H x) = img(x)`. Pure translations are exact (Fourier shift)."""
    if np.allclose(h[:2, :2], np.eye(2)) and np.allclose(h[2, :2], 0):
        fy, fx = np.meshgrid(
            np.fft.fftfreq(img.shape[0]), np.fft.fftfreq(img.shape[1]), indexing="ij"
        )
        ramp = np.exp(-2j * np.pi * (fx * h[0, 2] + fy * h[1, 2]))
        return np.fft.ifft2(np.fft.fft2(img) * ramp).real
    out = cv2.warpPerspective(
        img.astype(np.float32),
        h,
        (IMAGE_SIZE, IMAGE_SIZE),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT,
    )
    return np.asarray(out, dtype=np.float64)


def apply_h(h: np.ndarray, x: float, y: float) -> tuple[float, float]:
    """Image of the point `(x, y)` under the homography `h`."""
    p = h @ np.array([x, y, 1.0])
    return float(p[0] / p[2]), float(p[1] / p[2])


# ----------------------------------------------------------------------- shapes
def draw_shape(
    img: np.ndarray, shape: Shape, ref_uv: tuple[float, float], h: np.ndarray
) -> None:
    """Draw `shape` into `img` as seen through the homography `h` (in place).

    Evaluated on a `SUPERSAMPLE`-times finer grid of the target pixels, mapped
    back to the reference frame with `h^-1`, and averaged per pixel: anti-aliased
    edges and exact geometry, also under a warp.
    """
    k = SUPERSAMPLE
    cx, cy = ref_uv[0] + shape.dx, ref_uv[1] + shape.dy
    tx, ty = apply_h(h, cx, cy)
    win = int(np.ceil(2.6 * shape.radius)) + 4
    x0, x1 = max(int(tx) - win, 0), min(int(tx) + win + 1, IMAGE_SIZE)
    y0, y1 = max(int(ty) - win, 0), min(int(ty) + win + 1, IMAGE_SIZE)
    if x1 <= x0 or y1 <= y0:
        return
    xs = x0 + (np.arange((x1 - x0) * k) + 0.5) / k
    ys = y0 + (np.arange((y1 - y0) * k) + 0.5) / k
    gx, gy = np.meshgrid(xs, ys)
    hi = np.linalg.inv(h)
    w = hi[2, 0] * gx + hi[2, 1] * gy + hi[2, 2]
    x = (hi[0, 0] * gx + hi[0, 1] * gy + hi[0, 2]) / w - cx
    y = (hi[1, 0] * gx + hi[1, 1] * gy + hi[1, 2]) / w - cy
    ca, sa = np.cos(shape.angle), np.sin(shape.angle)
    u = ca * x + sa * y
    v = (-sa * x + ca * y) / shape.aspect
    r2, rad = u * u + v * v, shape.radius
    if shape.kind == "checker":
        mask = (np.abs(u) < rad) & (np.abs(v) < rad)
        bright = (u > 0) == (v > 0)
    elif shape.kind == "disc":
        mask, bright = r2 < rad**2, np.zeros_like(r2, dtype=bool)
    elif shape.kind == "ring":
        mask, bright = r2 < rad**2, r2 > (0.4 * rad) ** 2
    elif shape.kind == "cross":
        arm = 0.28 * rad
        mask = ((np.abs(u) < rad) & (np.abs(v) < arm)) | (
            (np.abs(v) < rad) & (np.abs(u) < arm)
        )
        bright = np.zeros_like(mask)
    else:
        raise ValueError(f"unknown shape {shape.kind!r}")

    def down(a: np.ndarray) -> np.ndarray:
        n_y, n_x = (y1 - y0), (x1 - x0)
        return a.astype(np.float32).reshape(n_y, k, n_x, k).mean((1, 3))

    cover, light = down(mask), down(mask & bright)
    region = img[y0:y1, x0:x1]
    img[y0:y1, x0:x1] = (
        region * (1 - cover) + TARGET_LOW * cover + (TARGET_HIGH - TARGET_LOW) * light
    )


def make_shapes(
    scene: str, rng: np.random.Generator
) -> tuple[list[Shape], dict[str, float | str]]:
    """Shapes of a scene (the point of interest is the last, central one)."""
    meta: dict[str, float | str] = {}
    if scene == "texture":
        return [], meta
    kind = str(rng.choice(KINDS))
    angle = float(rng.uniform(0, np.pi))
    aspect = float(rng.uniform(*TARGET_ASPECT))
    shapes: list[Shape] = []
    if scene == "repeated":
        radius = float(rng.uniform(*LATTICE_RADIUS))
        spacing = max(float(rng.uniform(*LATTICE_SPACING)), 2.5 * radius)
        psi = float(rng.uniform(-0.17, 0.17))  # lattice rotation, +-10 deg
        meta["lattice_spacing_px"] = spacing
        for i in range(-LATTICE_HALF, LATTICE_HALF + 1):
            for j in range(-LATTICE_HALF, LATTICE_HALF + 1):
                if (i, j) != (0, 0):
                    dx = spacing * (i * np.cos(psi) - j * np.sin(psi))
                    dy = spacing * (i * np.sin(psi) + j * np.cos(psi))
                    shapes.append(
                        Shape(kind, float(dx), float(dy), radius, psi, aspect)
                    )
        angle = psi
    else:
        radius = float(rng.uniform(*TARGET_RADIUS))
        if scene == "mixed":
            for _ in range(N_DISTRACTORS):
                phi = rng.uniform(0, 2 * np.pi)
                dist = rng.uniform(*DISTRACTOR_DISTANCE)
                shapes.append(
                    Shape(
                        str(rng.choice(KINDS)),
                        float(dist * np.cos(phi)),
                        float(dist * np.sin(phi)),
                        float(rng.uniform(*DISTRACTOR_RADIUS)),
                        float(rng.uniform(0, np.pi)),
                        float(rng.uniform(*TARGET_ASPECT)),
                    )
                )
    shapes.append(Shape(kind, 0.0, 0.0, radius, angle, aspect))
    meta.update(target_kind=kind, target_radius_px=radius, target_size_px=2 * radius)
    return shapes, meta


def render(
    background: np.ndarray,
    shapes: list[Shape],
    ref_uv: tuple[float, float],
    h: np.ndarray,
) -> np.ndarray:
    """Background plus shapes seen through `h`, blurred by the camera PSF."""
    img = background.copy()
    for shape in shapes:
        draw_shape(img, shape, ref_uv, h)
    return gaussian_blur(img, PSF_SIGMA) if shapes else img


# ------------------------------------------------------------------------ warp
def make_warp(
    cond: Condition,
    rng: np.random.Generator,
    ref_uv: tuple[float, float],
    shift: tuple[float, float],
) -> tuple[np.ndarray, dict[str, float]]:
    """Homography reference -> target that moves the point by exactly `shift`.

    The affine part (rotation, scale, anisotropy, shear) and the perspective
    part act about the point, which therefore lands on `ref_uv + shift`.
    """
    theta = np.radians(rng.uniform(-cond.rotation, cond.rotation))
    scale = 1 + rng.uniform(-cond.scale, cond.scale)
    aniso = 1 + (0.5 * rng.uniform(-cond.scale, cond.scale) if cond.scale else 0.0)
    phi = np.radians(rng.uniform(-cond.shear, cond.shear))
    px, py = rng.uniform(-cond.perspective, cond.perspective, 2)
    rot = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
    a = rot @ np.array([[1, np.tan(phi)], [0, 1]]) @ np.diag([scale, scale * aniso])
    hm = np.eye(3)
    hm[:2, :2] = a
    hm[2, :2] = (px, py)
    to_point, back = np.eye(3), np.eye(3)
    to_point[:2, 2] = (-ref_uv[0], -ref_uv[1])
    back[:2, 2] = (ref_uv[0] + shift[0], ref_uv[1] + shift[1])
    meta = {
        "warp_rotation_deg": float(np.degrees(theta)),
        "warp_scale": float(scale),
        "warp_shear_deg": float(np.degrees(phi)),
        "warp_perspective_x": float(px),
        "warp_perspective_y": float(py),
    }
    return back @ hm @ to_point, meta


# ---------------------------------------------------------------- degradations
def degrade(
    img: np.ndarray,
    cond: Condition,
    rng: np.random.Generator,
    true_uv: tuple[float, float],
) -> tuple[np.ndarray, dict[str, float]]:
    """Photometric degradation of the target image (float in, uint8 out)."""
    meta: dict[str, float] = {}
    if cond.blur:
        img = gaussian_blur(img, cond.blur)
    if cond.haze:
        ramp = 30 * (np.arange(IMAGE_SIZE)[None, :] / IMAGE_SIZE - 0.5)
        img = img * (1 - cond.haze) + cond.haze * (HAZE_LEVEL + ramp)
    if cond.contrast != 1 or cond.brightness:
        m = img.mean()
        img = m + cond.contrast * (img - m) + cond.brightness
    if cond.shadow is not None:
        angle = float(rng.uniform(0, 2 * np.pi))
        edge = float(rng.uniform(-8, 8))
        yy, xx = np.mgrid[:IMAGE_SIZE, :IMAGE_SIZE] + 0.5
        d = (xx - true_uv[0]) * np.cos(angle) + (yy - true_uv[1]) * np.sin(angle) + edge
        t = np.clip(d / max(cond.penumbra, 1e-6) + 0.5, 0, 1)
        t = t * t * (3 - 2 * t)  # smoothstep penumbra
        img = img * (1 - (1 - cond.shadow) * t)
        meta.update(shadow_angle_deg=float(np.degrees(angle)), shadow_edge_px=edge)
    if cond.sharpen:
        img = img + cond.sharpen * (img - gaussian_blur(img, 1.5))
    if cond.streaks:
        layer = np.zeros((IMAGE_SIZE, IMAGE_SIZE), np.uint8)
        for _ in range(cond.streaks):
            cx = true_uv[0] + rng.uniform(-40, 40)
            cy = true_uv[1] + rng.uniform(-40, 40)
            ang = np.radians(rng.uniform(75, 105))
            half = rng.uniform(10, 25)
            p1 = (int(cx - half * np.cos(ang)), int(cy - half * np.sin(ang)))
            p2 = (int(cx + half * np.cos(ang)), int(cy + half * np.sin(ang)))
            cv2.line(layer, p1, p2, int(rng.uniform(60, 110)), 1, cv2.LINE_AA)
        img = img + gaussian_blur(layer.astype(np.float64), 0.7)
    if cond.noise or cond.shot:
        sigma = np.sqrt(cond.noise**2 + cond.shot * np.maximum(img, 0))
        img = img + rng.normal(size=img.shape) * sigma
    return quantise(img), meta


# ------------------------------------------------------------------------- pair
def sample_points(
    cond: Condition, rng: np.random.Generator, err_max: float
) -> tuple[tuple[float, float], tuple[float, float], tuple[float, float]]:
    """Reference point, true target position and initial guess.

    The displacement is uniform in a box of `cond.shift` px per axis and the
    guess is a uniformly distributed distance up to `err_max` from the truth, in
    a random direction. Draws are repeated until the true position and the guess
    (with room for the search window) are inside the image.
    """
    for _ in range(1000):
        ref = rng.uniform(*REF_RANGE, 2)
        true = ref + rng.uniform(-cond.shift, cond.shift, 2)
        dist, ang = err_max * rng.uniform(), rng.uniform(0, 2 * np.pi)
        guess = true + dist * np.array([np.cos(ang), np.sin(ang)])
        if (
            (true >= TRUE_MARGIN).all()
            and (true <= IMAGE_SIZE - TRUE_MARGIN).all()
            and (guess >= SEARCH_MARGIN).all()
            and (guess <= IMAGE_SIZE - SEARCH_MARGIN).all()
        ):
            as_tuple = lambda v: (float(v[0]), float(v[1]))  # noqa: E731
            return as_tuple(ref), as_tuple(true), as_tuple(guess)
    raise RuntimeError("no valid point placement found")


def make_pair(
    scene: str, cond: Condition, seed_seq: list[int]
) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
    """One reference / target pair and its ground truth."""
    rng = np.random.default_rng(seed_seq)
    shapes, meta = make_shapes(scene, rng)
    # In a lattice the guess may be closer to a neighbour than to the target.
    err_max = cond.guess_error
    if scene == "repeated":
        err_max = max(err_max, 0.45 * float(meta["lattice_spacing_px"]))
    ref_uv, true_uv, guess_uv = sample_points(cond, rng, err_max)
    shift = (true_uv[0] - ref_uv[0], true_uv[1] - ref_uv[1])
    amplitude, sigma = (
        BG_WEAK
        if scene in ("target", "repeated")
        else BG_STRONG
        if scene != "texture"
        else (1.0, 0)
    )
    if scene == "texture":
        sigma = float(rng.uniform(1.5, 3.0))
        background = texture(sigma, rng)
    else:
        background = BG_MEAN + amplitude * (texture(sigma, rng) - BG_MEAN)
    h, warp_meta = make_warp(cond, rng, ref_uv, shift)
    identity = np.eye(3)
    reference = render(background, shapes, ref_uv, identity)
    target = render(warp_image(background, h), shapes, ref_uv, h)
    target_u8, degrade_meta = degrade(target, cond, rng, true_uv)
    row: dict[str, object] = {
        "ref_u": ref_uv[0],
        "ref_v": ref_uv[1],
        "true_u": true_uv[0],
        "true_v": true_uv[1],
        "guess_u": guess_uv[0],
        "guess_v": guess_uv[1],
        "background_sigma_px": sigma,
        **meta,
        **warp_meta,
        **degrade_meta,
    }
    return quantise(reference), target_u8, row


COLUMNS = [
    "case", "scene", "condition", "index", "reference", "target",
    "ref_u", "ref_v", "true_u", "true_v", "guess_u", "guess_v",
    "target_kind", "target_size_px", "target_radius_px", "lattice_spacing_px",
    "background_sigma_px", "warp_rotation_deg", "warp_scale", "warp_shear_deg",
    "warp_perspective_x", "warp_perspective_y", "shadow_angle_deg", "shadow_edge_px",
]  # fmt: skip


def main() -> None:
    """Write the dataset."""
    root = Path(__file__).resolve().parent.parent / "eval_out" / "synthetic"
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, default=root)
    parser.add_argument("--trials", type=int, default=40, help="pairs per case")
    parser.add_argument("--seed", type=int, default=12345)
    args = parser.parse_args()

    out: Path = args.out
    rows = []
    cases = []
    for si, scene in enumerate(SCENES):
        for ci, cond in enumerate(CONDITIONS):
            case = f"{scene}-{cond.name}"
            cases.append(
                {
                    "name": case,
                    "scene": scene,
                    "condition": cond.name,
                    "description": f"{SCENES[scene]}; {cond.description}",
                }
            )
            (out / "images" / case).mkdir(parents=True, exist_ok=True)
            for i in range(args.trials):
                ref, tgt, row = make_pair(scene, cond, [args.seed, si, ci, i])
                names = {k: f"images/{case}/{i:03d}_{k}.png" for k in ("ref", "tgt")}
                Image.fromarray(ref).save(out / names["ref"])
                Image.fromarray(tgt).save(out / names["tgt"])
                rows.append(
                    {
                        "case": case,
                        "scene": scene,
                        "condition": cond.name,
                        "index": i,
                        "reference": names["ref"],
                        "target": names["tgt"],
                        **row,
                    }
                )
            print(f"{case}: {args.trials} pairs")
    with (out / "pairs.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS, restval="")
        writer.writeheader()
        writer.writerows(rows)
    meta = {
        "image_size": IMAGE_SIZE,
        "trials_per_case": args.trials,
        "seed": args.seed,
        "search_margin_px": SEARCH_MARGIN,
        "scenes": SCENES,
        "conditions": {c.name: c.description for c in CONDITIONS},
        "cases": cases,
        "note": "pairs.csv: reference/target are PNG paths relative to this folder; "
        "(true_u, true_v) is the point in the target, COLMAP pixel convention.",
    }
    (out / "dataset.json").write_text(json.dumps(meta, indent=2))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
