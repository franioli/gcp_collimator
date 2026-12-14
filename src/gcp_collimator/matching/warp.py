"""Template resampling through a homography (pixel coordinates: COLMAP's)."""

from __future__ import annotations

import numpy as np

from ._cv import require_cv2


def homography_dlt(src: np.ndarray, dst: np.ndarray) -> np.ndarray | None:
    """Homography `H` with `dst ~ H src` from N >= 4 correspondences, least squares.

    Direct linear transform on Hartley-normalised points (Hartley & Zisserman,
    2nd ed., alg. 4.2); `None` if the points are degenerate.
    """
    cv2 = require_cv2()
    src = np.asarray(src, np.float64).reshape(-1, 2)
    dst = np.asarray(dst, np.float64).reshape(-1, 2)
    if len(src) < 4:
        return None
    h, _ = cv2.findHomography(src, dst, 0)
    if h is None or not np.all(np.isfinite(h)):
        return None
    return np.asarray(h / h[2, 2])


def apply_homography(h: np.ndarray, uv: tuple[float, float]) -> tuple[float, float]:
    """Image of a point under `h`."""
    p = h @ np.array([uv[0], uv[1], 1.0])
    return float(p[0] / p[2]), float(p[1] / p[2])


def warp_chip(
    image: np.ndarray,
    uv: tuple[float, float],
    half: int,
    h: np.ndarray | None = None,
    mask: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray | None] | None:
    """Window of `2 * half + 1` px centred on the image of `uv` under `h`.

    The chip is `image` resampled (bilinear) into the geometry `h` maps it to,
    so that the chip centre is exactly the point `h(uv)`, the one a match
    locates. With `h = None` it is the plain window around `uv`. `mask`, a
    boolean array like `image`, is resampled the same way and returned as a
    boolean chip (a pixel counts only if fully inside the mask).

    Returns:
        `(chip, mask_chip)`, or `None` if part of the window falls outside
        `image`.
    """
    cv2 = require_cv2()
    size = 2 * half + 1
    if h is None:
        h = np.eye(3)
    target = apply_homography(h, uv)
    # source index = colmap - 0.5; chip index = colmap_target - target + half
    to_index = np.array([[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1.0]])
    to_chip = np.array(
        [[1, 0, half - target[0]], [0, 1, half - target[1]], [0, 0, 1.0]]
    )
    m = to_chip @ h @ to_index
    # Footprint of the chip in the source (index coordinates); a homography maps
    # the convex chip to a convex quadrilateral, so its corners decide coverage.
    corners = np.array(
        [[0, 0, 1], [size - 1, 0, 1], [size - 1, size - 1, 1], [0, size - 1, 1]]
    ).T
    back = np.linalg.inv(m) @ corners
    if np.any(back[2] <= 1e-9):
        return None
    quad = (back[:2] / back[2]).T
    ih, iw = image.shape
    lo = np.floor(quad.min(axis=0)).astype(int) - 1
    hi = np.ceil(quad.max(axis=0)).astype(int) + 2
    if lo.min() < 0 or hi[0] > iw or hi[1] > ih:
        return None
    crop_shift = np.array([[1, 0, -lo[0]], [0, 1, -lo[1]], [0, 0, 1.0]])
    m_crop = m @ np.linalg.inv(crop_shift)  # source index of the crop -> chip

    def warp(array: np.ndarray) -> np.ndarray:
        part = np.ascontiguousarray(array[lo[1] : hi[1], lo[0] : hi[0]], np.float32)
        return np.asarray(
            cv2.warpPerspective(part, m_crop, (size, size), flags=cv2.INTER_LINEAR)
        )

    if mask is None:
        return warp(image), None
    return warp(image), warp(mask) > 0.999
