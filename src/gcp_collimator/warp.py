"""Warp the images of a series onto their master with the estimated transforms.

A transform maps a pixel of an image to the master (image -> master, COLMAP pixels), so
warping the image with it gives the image as the master camera would have seen it: the
apparent displacement is gone and the images can be compared pixel by pixel. The warped
image has the size of the master; where the image does not reach, it is black.
"""

from __future__ import annotations

import logging
import shutil
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from .matching._cv import require_cv2
from .project import Project
from .series import group_series, to_opencv

log = logging.getLogger(__name__)

_JPEG_QUALITY = 95


@dataclass
class WarpReport:
    """What `export_warped` did.

    Attributes:
        written: Names of the images written (the master is copied unchanged).
        skipped: Image name -> why it was not written (no transform, no master).
        figures: Number of debug figures written.
        cancelled: The run was stopped before the end.
    """

    written: list[str] = field(default_factory=list)
    skipped: dict[str, str] = field(default_factory=dict)
    figures: int = 0
    cancelled: bool = False


def warp_to_master(
    image: np.ndarray, matrix: Sequence[float], size: tuple[int, int]
) -> tuple[np.ndarray, np.ndarray]:
    """Warp `image` with the image -> master `matrix` (COLMAP pixels).

    Args:
        image: 2D or 3D array (any channel order).
        matrix: The 3x3 transform, row-major.
        size: Output (width, height): the size of the master.

    Returns:
        The warped image and a mask (255 where the image covers the output).
    """
    cv2 = require_cv2()
    m = to_opencv(matrix)
    warped = cv2.warpPerspective(
        image, m, size, flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT
    )
    ones = np.full(image.shape[:2], 255, np.uint8)
    valid = cv2.warpPerspective(ones, m, size, flags=cv2.INTER_NEAREST)
    return warped, valid


def _read_small(path: Path, width: int) -> tuple[np.ndarray, float, tuple[int, int]]:
    """Grey image reduced to `width`, its scale (small / full) and the full size."""
    cv2 = require_cv2()
    with Image.open(path) as im:
        full = im.size
        small_w = min(width, full[0])
        im.draft("L", (small_w, max(1, round(full[1] * small_w / full[0]))))
        grey = np.asarray(im.convert("L"))
    h = max(1, round(full[1] * small_w / full[0]))
    grey = cv2.resize(grey, (small_w, h), interpolation=cv2.INTER_AREA)
    return grey, small_w / full[0], full


def debug_figure(
    image_path: Path,
    master_path: Path,
    matrix: Sequence[float],
    out: Path,
    width: int = 1600,
) -> None:
    """Figure of the warped image over the master, to judge the transform by eye.

    The master is drawn in cyan and the warped image in red, so where they agree the
    picture is grey and any misalignment shows as coloured fringes. The four corners
    of the image are marked at their position in the master frame (the figure grows
    beyond the master where they fall outside it); the yellow outline is the warped
    image, and the cyan bands inside the master frame are where the image does not
    reach (the black bands of the exported file).
    """
    cv2 = require_cv2()
    master, sm, _ = _read_small(master_path, width)
    img, si, isize = _read_small(image_path, width)
    h = np.array(matrix, float).reshape(3, 3)
    corners_full = np.array(
        [[0, 0], [isize[0], 0], [isize[0], isize[1]], [0, isize[1]]], float
    )
    homog = np.c_[corners_full, np.ones(4)] @ h.T
    in_master = homog[:, :2] / homog[:, 2:3]  # full-resolution master pixels
    pts = in_master * sm  # figure scale, origin at the master's corner
    pad = 12
    lo = np.minimum(pts.min(axis=0), 0) - pad
    hi = np.maximum(pts.max(axis=0), [master.shape[1], master.shape[0]]) + pad
    cw, ch = (int(np.ceil(v)) for v in hi - lo)
    # canvas coordinates = master small pixels - lo; the small image -> canvas matrix
    # is T D_m H D_i^-1 (D: scale, T: the shift into the canvas)
    d_i = np.diag([si, si, 1.0])
    d_m = np.diag([sm, sm, 1.0])
    t = np.array([[1, 0, -lo[0]], [0, 1, -lo[1]], [0, 0, 1.0]])
    m_small = t @ d_m @ h @ np.linalg.inv(d_i)
    warped = cv2.warpPerspective(
        img, to_opencv(m_small.ravel()), (cw, ch), flags=cv2.INTER_LINEAR
    )
    canvas = np.full((ch, cw, 3), 40, np.uint8)
    ox, oy = round(-lo[0]), round(-lo[1])
    mh, mw = master.shape
    cyan = np.zeros((ch, cw), np.uint8)
    cyan[oy : oy + mh, ox : ox + mw] = master
    inside = np.zeros((ch, cw), bool)
    inside[oy : oy + mh, ox : ox + mw] = True
    canvas[inside] = np.stack([cyan, cyan, cyan], axis=-1)[inside]
    canvas[inside, 2] = warped[inside]  # BGR: red channel = the warped image
    cv2.rectangle(canvas, (ox, oy), (ox + mw - 1, oy + mh - 1), (255, 255, 255), 1)
    poly = (pts - lo).astype(np.int32).reshape(-1, 1, 2)
    cv2.polylines(canvas, [poly], True, (0, 255, 255), 2, cv2.LINE_AA)
    names = ("TL", "TR", "BR", "BL")
    for (x, y), name, full in zip(poly[:, 0], names, in_master, strict=True):
        cv2.circle(canvas, (int(x), int(y)), 9, (255, 0, 255), -1, cv2.LINE_AA)
        text = f"{name} ({full[0]:.0f}, {full[1]:.0f})"
        tx = int(min(max(x + 12, 4), cw - 190))
        ty = int(min(max(y + 5, 18), ch - 6))
        cv2.putText(
            canvas, text, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 2
        )
    cv2.putText(
        canvas,
        image_path.name,
        (10, 22),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.65,
        (255, 255, 255),
        2,
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), canvas)


def _save(array: np.ndarray, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    image = Image.fromarray(array)
    if path.suffix.lower() in (".jpg", ".jpeg"):
        image.save(path, quality=_JPEG_QUALITY, subsampling=0)
    else:
        image.save(path)


def export_warped(
    project: Project,
    names: Iterable[str],
    out_dir: Path,
    progress: Callable[[int, int], None] | None = None,
    cancel: Callable[[], bool] | None = None,
    debug_dir: Path | None = None,
) -> WarpReport:
    """Write the images of `names` warped onto their series master into `out_dir`.

    Each file keeps its relative path (`p2/a.jpg` -> `out_dir/p2/a.jpg`) and format; the
    master is copied unchanged. An image with no transform is skipped and reported.

    Args:
        project: Project with the image folder, the masters and the transforms.
        names: Images to export.
        out_dir: Output folder; it must not be the image folder.
        progress: Called with (images done, images total).
        cancel: Returns True to stop; the files written so far stay.
        debug_dir: Where to write a figure of the warped image over the master for
            every `features.debug_every`-th image (None or 0: none).
    """
    folder = project.sources.image_dir
    if folder is None:
        raise ValueError("the project has no image folder")
    if (
        out_dir.resolve() == folder.resolve()
        or folder.resolve() in out_dir.resolve().parents
    ):
        raise ValueError("the output folder must not be the image folder or inside it")
    report = WarpReport()
    groups = group_series(list(names))
    total = sum(len(v) for v in groups.values())
    done = 0
    every = project.features.debug_every
    references = project.reference_images()
    for key, members in groups.items():
        master = references.get(key)
        if master is None or not (folder / master).exists():
            for name in members:
                report.skipped[name] = "no master image in the series"
            done += len(members)
            continue
        with Image.open(folder / master) as im:
            size = im.size
        for i, name in enumerate(members):
            if cancel is not None and cancel():
                report.cancelled = True
                return report
            done += 1
            if progress is not None:
                progress(done, total)
            target = out_dir / name
            if name == master:
                target.parent.mkdir(parents=True, exist_ok=True)
                shutil.copy2(folder / name, target)
                report.written.append(name)
                continue
            drift = project.transforms.get(name)
            if drift is None:
                report.skipped[name] = "no transform"
                continue
            with Image.open(folder / name) as im:
                array = np.asarray(im.convert("RGB"))
            warped, _ = warp_to_master(array, drift.matrix, size)
            _save(warped, target)
            report.written.append(name)
            if debug_dir is not None and every > 0 and i % every == 0:
                debug_figure(
                    folder / name,
                    folder / master,
                    drift.matrix,
                    debug_dir / f"{key}_{Path(name).stem}.jpg",
                )
                report.figures += 1
    return report
