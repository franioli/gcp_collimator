"""Similarity surfaces between a template and a search window, and preprocessing."""

from __future__ import annotations

import numpy as np

from ._cv import require_cv2

_MIN_REL_STD = 1e-3  # windows flatter than this (relative to the chip) score 0


def _masked_zncc(
    search: np.ndarray, template: np.ndarray, mask: np.ndarray
) -> np.ndarray:
    """`zncc_surface` over the template pixels where `mask` is set only.

    With `tc` the template minus its mean over the mask, zeroed outside it, the
    numerator is the plain correlation of the window with `tc` (the window mean
    drops out because `tc` sums to zero), and the window variance over the mask
    footprint comes from two correlations with the mask itself (Padfield 2012,
    "Masked object registration in the Fourier domain", reduced to the spatial
    domain for a mask on the template only).
    """
    cv2 = require_cv2()
    m = mask.astype(np.float32)
    n = float(m.sum())
    if n < 2:
        shape = (
            search.shape[0] - template.shape[0] + 1,
            search.shape[1] - template.shape[1] + 1,
        )
        return np.zeros(shape, dtype=np.float32)
    tc = (template - float((template * m).sum()) / n) * m
    centred = search - search.mean()
    num = cv2.matchTemplate(centred, tc, cv2.TM_CCORR)
    s1 = cv2.matchTemplate(centred, m, cv2.TM_CCORR)
    s2 = cv2.matchTemplate(centred * centred, m, cv2.TM_CCORR)
    var = np.maximum(s2 - s1 * s1 / n, 0.0)
    den = np.sqrt(var * float((tc * tc).sum()))
    flat = var < n * (_MIN_REL_STD * max(float(search.std()), 1e-12)) ** 2
    surface = np.where(flat | (den < 1e-12), 0.0, num / np.maximum(den, 1e-12))
    return np.asarray(np.clip(surface, -1, 1), dtype=np.float32)


def zncc_surface(
    search: np.ndarray, template: np.ndarray, mask: np.ndarray | None = None
) -> np.ndarray:
    """Zero-mean normalised cross-correlation of `template` at every position.

    Lewis (1995), "Fast normalized cross-correlation". Entry `(i, j)` is the
    correlation of the template with the window whose top-left corner is
    `(j, i)`, so the surface has `search - template + 1` entries per axis.
    Invariant to a gain and offset of the whole window; windows with almost no
    texture score 0 instead of the numerically meaningless values OpenCV gives.

    Args:
        search: Search window, float32, 2D.
        template: Template, float32, 2D, smaller than `search`.
        mask: Optional boolean array like `template`: the pixels to use.
    """
    if mask is not None:
        return _masked_zncc(search, template, mask)
    cv2 = require_cv2()
    surface = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
    surface = np.clip(np.nan_to_num(surface, nan=0.0, posinf=0.0, neginf=0.0), -1, 1)

    th, tw = template.shape
    centred = search - search.mean()
    mean = cv2.boxFilter(centred, -1, (tw, th), normalize=True)
    mean_sq = cv2.boxFilter(centred * centred, -1, (tw, th), normalize=True)
    std = np.sqrt(np.maximum(mean_sq - mean * mean, 0.0))
    oh, ow = surface.shape
    std = std[th // 2 : th // 2 + oh, tw // 2 : tw // 2 + ow]
    surface[std < _MIN_REL_STD * max(float(search.std()), 1e-12)] = 0.0
    return np.asarray(surface, dtype=np.float32)


def _orientation(chip: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Unit gradient orientation `(cos, sin)` of every pixel; the 1 px frame is 0."""
    cv2 = require_cv2()
    gx = cv2.Sobel(chip, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(chip, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    mag = np.maximum(mag, 1e-3 * float(mag.max()) + 1e-12)
    ox, oy = gx / mag, gy / mag
    for o in (ox, oy):
        o[0, :] = o[-1, :] = o[:, 0] = o[:, -1] = 0.0
    return ox, oy


def oc_surface(
    search: np.ndarray, template: np.ndarray, mask: np.ndarray | None = None
) -> np.ndarray:
    """Orientation correlation of `template` at every position of `search`.

    Fitch, Kadyrov, Christmas & Kittler (2002): every pixel is replaced by the
    unit complex number of its gradient orientation, and the real part of the
    complex correlation is taken. Entry `(i, j)` is the mean over the template of
    `cos(orientation difference)`, in [-1, 1]; a gain, an offset or a smooth
    illumination change do not move it (they leave the orientations unchanged).
    Same layout as `zncc_surface`; `mask` removes template pixels from the mean.
    """
    cv2 = require_cv2()
    tx, ty = _orientation(template)
    if mask is not None:
        tx, ty = tx * mask, ty * mask
    sx, sy = _orientation(search)
    num = cv2.matchTemplate(sx, tx, cv2.TM_CCORR) + cv2.matchTemplate(
        sy, ty, cv2.TM_CCORR
    )
    norm = max(float(np.hypot(tx, ty).sum()), 1e-12)
    return np.asarray(np.clip(num / norm, -1, 1), dtype=np.float32)


def similarity_surface(
    search: np.ndarray,
    template: np.ndarray,
    name: str,
    mask: np.ndarray | None = None,
) -> np.ndarray:
    """Surface of the similarity measure `name` (`zncc` or `oc`)."""
    if name == "oc":
        return oc_surface(search, template, mask)
    return zncc_surface(search, template, mask)


WALLIS_SIGMA = 5.0  # px, scale of the local statistics
WALLIS_FLOOR = 4.0  # grey levels, limits the amplification of flat areas
CLAHE_TILE = 16  # px
PREPROCESS_PAD = {"none": 0, "wallis": 15, "clahe": CLAHE_TILE}  # context px needed


def wallis(chip: np.ndarray) -> np.ndarray:
    """Local contrast normalisation: `(I - local mean) / (local std + floor)`.

    The mean and standard deviation are Gaussian-weighted over `WALLIS_SIGMA`
    px (Wallis 1976), which removes slowly varying illumination and contrast.
    """
    cv2 = require_cv2()
    mean = cv2.GaussianBlur(chip, (0, 0), WALLIS_SIGMA)
    var = cv2.GaussianBlur(chip * chip, (0, 0), WALLIS_SIGMA) - mean * mean
    out = (chip - mean) / (np.sqrt(np.maximum(var, 0.0)) + WALLIS_FLOOR)
    return np.asarray(out, dtype=np.float32)


def clahe(chip: np.ndarray) -> np.ndarray:
    """Contrast limited adaptive histogram equalisation (Zuiderveld 1994), 8 bit."""
    cv2 = require_cv2()
    tiles = (
        max(round(chip.shape[1] / CLAHE_TILE), 1),
        max(round(chip.shape[0] / CLAHE_TILE), 1),
    )
    op = cv2.createCLAHE(clipLimit=2.0, tileGridSize=tiles)
    return np.asarray(
        op.apply(np.clip(chip, 0, 255).astype(np.uint8)), dtype=np.float32
    )


def preprocess(chip: np.ndarray, name: str) -> np.ndarray:
    """Apply the preprocessing `name` (`none`, `wallis`, `clahe`) to a float32 chip."""
    if name == "wallis":
        return wallis(chip)
    if name == "clahe":
        return clahe(chip)
    return chip
