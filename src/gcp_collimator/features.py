"""Image-to-master transforms estimated from image features (SIFT or ORB).

A fixed camera moves a little between epochs. Matching local features of an image
against its series master, inside a stable-area mask, gives hundreds of
correspondences; a robust homography fitted to them is the transform that brings the
image onto the master (image -> master, COLMAP pixel coordinates, full resolution).
Unlike the marker-based transform it does not depend on how many markers are measured.

Only the correspondences are cached (small); descriptors would take gigabytes.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .matching._cv import require_cv2
from .project import Drift, FeatureSettings, Project
from .series import _residuals, coregistration_reference, group_series

log = logging.getLogger(__name__)

# Grows the mask around the stable area for the images: the camera moved, so the
# stable area is shifted by a few pixels (at the working resolution).
_MASK_DILATE_PX = 61
_DEBUG_LINES = 150  # matches drawn in a debug figure (a random subset)


@dataclass
class Keypoints:
    """Detected features of one image, in working-resolution pixels."""

    xy: np.ndarray  # (N, 2), OpenCV convention (pixel centre at integer coordinates)
    desc: np.ndarray
    size: tuple[int, int]  # full resolution (width, height)
    scale: tuple[float, float]  # working / full, per axis

    def full_res(self, idx: np.ndarray) -> np.ndarray:
        """COLMAP full-resolution pixels of the keypoints `idx`."""
        xy = self.xy[idx] + 0.5
        return np.asarray(xy / np.array(self.scale), float)


@dataclass
class FeatureReport:
    """What `estimate_transforms` did.

    Attributes:
        estimated: Names of the images that got a transform.
        failed: Image name -> why it has none.
        warnings: Image name -> warnings of its transform (`concentrated`, ...).
        cached: Number of images whose correspondences came from the cache.
        cancelled: The run was stopped before the end.
        skipped_series: Series key -> why it was not processed (no master...).
    """

    estimated: list[str] = field(default_factory=list)
    failed: dict[str, str] = field(default_factory=dict)
    warnings: dict[str, list[str]] = field(default_factory=dict)
    cached: int = 0
    cancelled: bool = False
    skipped_series: dict[str, str] = field(default_factory=dict)


def estimation_signature(project: Project, key: str) -> str:
    """What the image-feature transforms of series `key` depend on, as a short hash.

    The settings that change the result (not the debug option), the master, and the
    mask file (path, size, modification time). A different signature than the one
    stored with the transforms means they must be estimated again.
    """
    s = project.features
    mask = project.series_masks.get(key)
    stamp = "nomask"
    if mask is not None:
        stamp = f"{mask}|missing"
        if mask.exists():
            st = mask.stat()
            stamp = f"{mask}|{st.st_size}|{st.st_mtime_ns}"
    parts = [
        project.series_masters.get(key) or "",
        stamp,
        s.method,
        str(s.work_width),
        str(s.max_features),
        str(s.ratio),
        str(s.max_shift_px),
        str(s.clahe),
        s.model,
        s.robust,
        str(s.tolerance_px),
        str(s.min_inliers),
        str(s.min_coverage),
    ]
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:16]


def estimation_status(
    project: Project, key: str, members: Iterable[str]
) -> dict[str, Any]:
    """State of the image-feature transforms of a series.

    `state` is `none` (no image has one), `current` (estimated with the settings,
    mask and master in use) or `stale` (estimated with others: estimate again).
    `missing` counts the images that have none (too few inliers, or added since).
    """
    members = list(members)
    have = sum(
        1
        for n in members
        if n in project.transforms and project.transforms[n].source == "features"
    )
    master = project.reference_images().get(key)
    if have == 0:
        state = "none"
    elif project.feature_signature.get(key) == estimation_signature(project, key):
        state = "current"
    else:
        state = "stale"
    return {
        "state": state,
        "estimated": have,
        "missing": len([n for n in members if n != master]) - have,
    }


def load_stable_mask(path: Path) -> np.ndarray:
    """Stable-area mask as a boolean array (True = use), from any PNG or JPEG.

    White (or opaque and bright) pixels are used. For an image with an alpha channel
    the transparent pixels are ignored.
    """
    cv2 = require_cv2()
    raw = cv2.imread(str(path), cv2.IMREAD_UNCHANGED)
    if raw is None:
        raise ValueError(f"cannot read the mask {path}")
    if raw.ndim == 2:
        return np.asarray(raw > 127, bool)
    grey = cv2.cvtColor(raw[:, :, :3], cv2.COLOR_BGR2GRAY)
    keep = np.asarray(grey > 127, bool)
    if raw.shape[2] == 4 and raw[:, :, 3].min() < 255:
        keep &= np.asarray(raw[:, :, 3] > 127, bool)
    return keep


def _read_grey(path: Path, work_width: int) -> tuple[np.ndarray, tuple[int, int]]:
    """Grey image reduced to `work_width` (never enlarged) and its full size."""
    cv2 = require_cv2()
    with Image.open(path) as im:
        full = im.size
        grey = np.asarray(im.convert("L"))
    width = min(work_width, full[0])
    height = max(1, round(full[1] * width / full[0]))
    if width != full[0]:
        grey = cv2.resize(grey, (width, height), interpolation=cv2.INTER_AREA)
    return grey, full


def _detector(settings: FeatureSettings) -> Any:
    cv2 = require_cv2()
    if settings.method == "sift":
        return cv2.SIFT_create(nfeatures=settings.max_features)
    return cv2.ORB_create(nfeatures=settings.max_features)


def detect(
    path: Path,
    settings: FeatureSettings,
    mask: np.ndarray | None,
    dilate: bool,
) -> Keypoints:
    """Keypoints and descriptors of an image, inside the stable-area `mask`.

    Args:
        path: Image file.
        settings: Method, working width, feature count and contrast option.
        mask: Stable area in any size (it is resized to the image), or None.
        dilate: Grow the mask (for the images; the master uses it as drawn).
    """
    cv2 = require_cv2()
    grey, full = _read_grey(path, settings.work_width)
    scale = (grey.shape[1] / full[0], grey.shape[0] / full[1])
    if settings.clahe:
        grey = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(grey)
    det_mask = None
    if mask is not None:
        small = cv2.resize(
            mask.astype(np.uint8),
            (grey.shape[1], grey.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
        if dilate:
            kernel = np.ones((_MASK_DILATE_PX, _MASK_DILATE_PX), np.uint8)
            small = cv2.dilate(small, kernel)
        det_mask = small * 255
    keypoints, desc = _detector(settings).detectAndCompute(grey, det_mask)
    if desc is None or not keypoints:
        return Keypoints(np.zeros((0, 2)), np.zeros((0, 1), np.float32), full, scale)
    xy = np.array([k.pt for k in keypoints], float)
    return Keypoints(xy, desc, full, scale)


def match_features(
    img: Keypoints, master: Keypoints, settings: FeatureSettings
) -> tuple[np.ndarray, np.ndarray]:
    """Correspondences image -> master, in full-resolution COLMAP pixels.

    Brute-force matching of the descriptors, Lowe's ratio test, and a mutual check
    (the master feature must also pick this image feature).
    """
    cv2 = require_cv2()
    empty = np.zeros((0, 2))
    if len(img.xy) < 2 or len(master.xy) < 2:
        return empty, empty
    norm = cv2.NORM_L2 if settings.method == "sift" else cv2.NORM_HAMMING
    matcher = cv2.BFMatcher(norm)
    allowed = None
    if settings.max_shift_px > 0:
        # only candidates near the feature's own place in the master (fixed camera)
        a = img.full_res(np.arange(len(img.xy)))
        b = master.full_res(np.arange(len(master.xy)))
        far = settings.max_shift_px**2
        allowed = (((a[:, None, :] - b[None, :, :]) ** 2).sum(axis=2) <= far).astype(
            np.uint8
        )
    forward = matcher.knnMatch(img.desc, master.desc, k=2, mask=allowed)
    back = matcher.match(
        master.desc, img.desc, mask=None if allowed is None else allowed.T.copy()
    )
    back_of = {m.queryIdx: m.trainIdx for m in back}  # the list may skip a feature
    src: list[int] = []
    dst: list[int] = []
    for pair in forward:
        if len(pair) < 2:
            continue
        best, second = pair
        if best.distance >= settings.ratio * second.distance:
            continue
        if back_of.get(best.trainIdx) != best.queryIdx:
            continue
        src.append(best.queryIdx)
        dst.append(best.trainIdx)
    if not src:
        return empty, empty
    return img.full_res(np.array(src)), master.full_res(np.array(dst))


def _fit_model(
    model: str, robust: str, src: np.ndarray, dst: np.ndarray, tol: float
) -> np.ndarray | None:
    """Robust 3x3 matrix src -> dst (full-resolution pixels), or None."""
    cv2 = require_cv2()
    if model == "translation":
        shift = np.median(dst - src, axis=0)
        return np.array([[1, 0, shift[0]], [0, 1, shift[1]], [0, 0, 1.0]])
    if model == "similarity":
        method = cv2.LMEDS if robust == "lmeds" else cv2.RANSAC
        m, _ = cv2.estimateAffinePartial2D(
            src, dst, method=method, ransacReprojThreshold=tol
        )
        return None if m is None else np.vstack([m, [0.0, 0.0, 1.0]])
    method = {"ransac": cv2.RANSAC, "lmeds": cv2.LMEDS, "magsac": cv2.USAC_MAGSAC}[
        robust
    ]
    h, _ = cv2.findHomography(src, dst, method, tol)
    return None if h is None else h / h[2, 2]


def _coverage(pts: np.ndarray, size: tuple[int, int]) -> float:
    """Share of the image inside the convex hull of `pts`."""
    cv2 = require_cv2()
    if len(pts) < 3:
        return 0.0
    hull = cv2.convexHull(pts.astype(np.float32))
    return float(cv2.contourArea(hull) / (size[0] * size[1]))


def _evaluate(
    model: str,
    src: np.ndarray,
    dst: np.ndarray,
    size: tuple[int, int],
    settings: FeatureSettings,
) -> tuple[Drift | None, str]:
    """Fit `model`; the `Drift` with its statistics, or (None, why not)."""
    matrix = _fit_model(model, settings.robust, src, dst, settings.tolerance_px)
    if matrix is None:
        return None, "no model could be fitted"
    res = _residuals(matrix, src, dst)
    inliers = res <= settings.tolerance_px
    n_in = int(inliers.sum())
    if n_in < settings.min_inliers:
        return None, (
            f"only {n_in} inliers of {len(src)} matches (need {settings.min_inliers})"
        )
    coverage = _coverage(src[inliers], size)
    drift = Drift(
        model,
        [float(v) for v in matrix.ravel()],
        len(src),
        n_in,
        float(np.sqrt(np.mean(res[inliers] ** 2))),
        settings.robust,
        None,
        ["concentrated"] if coverage < settings.min_coverage else [],
        "features",
        settings.method,
        coverage,
    )
    return drift, ""


def fit_correspondences(
    src: np.ndarray,
    dst: np.ndarray,
    size: tuple[int, int],
    settings: FeatureSettings,
) -> tuple[Drift | None, str]:
    """Transform from the correspondences, or (None, why not).

    Returns the `Drift` (image -> master) and an empty reason, or None and the reason
    (too few matches or inliers). A model whose inliers cover little of the image
    extrapolates badly away from them, so then only a translation, which cannot run
    away, is accepted (flagged `concentrated` and `reduced_model`); if it does not
    agree with the matches either, the fit was an accident and there is no transform.
    """
    if len(src) < max(4, settings.min_inliers):
        return None, f"only {len(src)} matches (need {settings.min_inliers})"
    drift, why = _evaluate(settings.model, src, dst, size, settings)
    if (
        drift is not None
        and "concentrated" in drift.warnings
        and settings.model != "translation"
    ):
        shift, _ = _evaluate("translation", src, dst, size, settings)
        if shift is None:
            return None, (
                f"the {drift.n_inliers} agreeing matches cover only "
                f"{100 * (drift.coverage or 0):.0f} % of the image and a shift alone "
                "does not agree with them"
            )
        shift.warnings = ["concentrated", "reduced_model"]
        return shift, ""
    return drift, why


def _cache_key(
    image: Path, master: Path, mask_hash: str, settings: FeatureSettings
) -> str:
    """Name of a cache file: changes with the files and the detection settings."""

    def stamp(p: Path) -> str:
        st = p.stat()
        return f"{p.name}|{st.st_size}|{st.st_mtime_ns}"

    s = settings
    text = "|".join(
        [
            stamp(image),
            stamp(master),
            mask_hash,
            s.method,
            str(s.work_width),
            str(s.max_features),
            str(s.ratio),
            str(s.max_shift_px),
            str(s.clahe),
        ]
    )
    return hashlib.sha1(text.encode()).hexdigest()[:24]


def _correspondences(
    image: Path,
    master_path: Path,
    master: Keypoints,
    mask: np.ndarray | None,
    mask_hash: str,
    settings: FeatureSettings,
    cache_dir: Path | None,
) -> tuple[np.ndarray, np.ndarray, tuple[int, int], bool]:
    """Matches image -> master (cached), the image size, and whether it was cached."""
    file = None
    if cache_dir is not None:
        file = cache_dir / f"{_cache_key(image, master_path, mask_hash, settings)}.npz"
        if file.exists():
            try:
                with np.load(file) as z:
                    return z["src"], z["dst"], tuple(int(v) for v in z["size"]), True  # type: ignore[return-value]
            except (OSError, ValueError, KeyError):
                pass
    kp = detect(image, settings, mask, dilate=True)
    src, dst = match_features(kp, master, settings)
    if file is not None:
        file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(file, src=src, dst=dst, size=np.array(kp.size))
    return src, dst, kp.size, False


def _draw_debug(
    image: Path,
    master_path: Path,
    mask: np.ndarray | None,
    src: np.ndarray,
    dst: np.ndarray,
    drift: Drift | None,
    out: Path,
    tol: float,
) -> None:
    """Side by side image and master with the matches (inliers green, others red)."""
    cv2 = require_cv2()
    width = 900

    def small(p: Path) -> tuple[np.ndarray, float]:
        grey, full = _read_grey(p, width)
        return cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR), grey.shape[1] / full[0]

    a, sa = small(image)
    b, sb = small(master_path)
    if mask is not None:
        m = cv2.resize(
            mask.astype(np.uint8),
            (b.shape[1], b.shape[0]),
            interpolation=cv2.INTER_NEAREST,
        )
        contours, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(b, contours, -1, (0, 200, 255), 2)
    h = max(a.shape[0], b.shape[0])
    canvas = np.zeros((h, a.shape[1] + b.shape[1], 3), np.uint8)
    canvas[: a.shape[0], : a.shape[1]] = a
    canvas[: b.shape[0], a.shape[1] :] = b
    if len(src):
        if drift is not None:
            res = _residuals(np.array(drift.matrix).reshape(3, 3), src, dst)
            inlier = res <= tol
        else:
            inlier = np.zeros(len(src), bool)
        rng = np.random.default_rng(0)
        for i in rng.permutation(len(src))[:_DEBUG_LINES]:
            p = (int(src[i, 0] * sa), int(src[i, 1] * sa))
            q = (int(dst[i, 0] * sb) + a.shape[1], int(dst[i, 1] * sb))
            colour = (0, 200, 0) if inlier[i] else (0, 0, 230)
            cv2.line(canvas, p, q, colour, 1, cv2.LINE_AA)
    label = (
        f"{drift.n_inliers}/{drift.n} inliers, rms {drift.rms_px:.2f} px, "
        f"coverage {100 * (drift.coverage or 0):.0f} %"
        if drift is not None
        else "no transform"
    )
    cv2.putText(
        canvas,
        f"{image.name}: {label}",
        (10, 24),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.7,
        (255, 255, 255),
        2,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), canvas)


def estimate_transforms(
    project: Project,
    names: Iterable[str],
    progress: Callable[[int, int], None] | None = None,
    cancel: Callable[[], bool] | None = None,
    cache_dir: Path | None = None,
    debug_dir: Path | None = None,
) -> FeatureReport:
    """Estimate the image -> master transform of `names` from image features.

    The result is stored in `project.transforms` (replacing the transform of each
    image processed). Series without a master image, or with a missing image file, are
    skipped and reported. The stable-area mask of a series is `project.series_masks`.

    Args:
        project: Project with `sources.image_dir`, masters and `features` settings.
        names: Images to process (each series is matched against its master).
        progress: Called with (images done, images total).
        cancel: Returns True to stop; the images done so far are kept.
        cache_dir: Folder for the cached correspondences; None for no cache.
        debug_dir: Folder for the match figures (every `features.debug_every`-th).
    """
    folder = project.sources.image_dir
    if folder is None:
        raise ValueError("the project has no image folder")
    settings = project.features
    report = FeatureReport()
    groups = group_series(list(names))
    total = sum(len(v) for v in groups.values())
    done = 0
    for key, members in groups.items():
        reference = coregistration_reference(project, key, members)
        if reference is None:
            report.skipped_series[key] = "no master image"
            continue
        master_path = folder / reference
        if not master_path.exists():
            report.skipped_series[key] = f"master {reference} not found"
            continue
        mask_path = project.series_masks.get(key)
        mask = load_stable_mask(mask_path) if mask_path else None
        mask_hash = (
            hashlib.sha1(np.packbits(mask).tobytes()).hexdigest()[:12]
            if mask is not None
            else "nomask"
        )
        master = detect(master_path, settings, mask, dilate=False)
        log.info(
            "series %s: master %s, %d features, mask %s",
            key,
            reference,
            len(master.xy),
            mask_path.name if mask_path else "none",
        )
        project.transform_reference.pop(key, None)
        project.feature_signature.pop(key, None)
        if key not in project.series_masters:
            project.transform_reference[key] = reference
        for i, name in enumerate(members):
            if cancel is not None and cancel():
                report.cancelled = True
                return report
            done += 1
            if progress is not None:
                progress(done, total)
            if name == reference:
                project.transforms.pop(name, None)
                continue
            path = folder / name
            if not path.exists():
                report.failed[name] = "image file not found"
                project.transforms.pop(name, None)
                continue
            src, dst, size, cached = _correspondences(
                path, master_path, master, mask, mask_hash, settings, cache_dir
            )
            report.cached += int(cached)
            drift, why = fit_correspondences(src, dst, size, settings)
            if drift is None:
                report.failed[name] = why
                project.transforms.pop(name, None)
            else:
                project.transforms[name] = replace(drift, warnings=list(drift.warnings))
                report.estimated.append(name)
                if drift.warnings:
                    report.warnings[name] = list(drift.warnings)
            if (
                debug_dir is not None
                and settings.debug_every > 0
                and i % settings.debug_every == 0
            ):
                _draw_debug(
                    path,
                    master_path,
                    mask,
                    src,
                    dst,
                    drift,
                    debug_dir / f"{key}_{Path(name).stem}.jpg",
                    settings.tolerance_px,
                )
        project.feature_signature[key] = estimation_signature(project, key)
    return report


__all__ = [
    "FeatureReport",
    "Keypoints",
    "detect",
    "estimate_transforms",
    "fit_correspondences",
    "load_stable_mask",
    "match_features",
]
