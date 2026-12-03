"""Match a template cut from a reference image in a target image.

Pixel convention: COLMAP's, as everywhere in the app - pixel centres at +0.5.
Internally, array index coordinates (centres at integers) are used.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ._cv import require_cv2
from .methods import PREPROCESS_PAD, preprocess, similarity_surface
from .params import DEFAULT_PARAMS, FATAL_FLAGS, MatchParams, MatchResult
from .subpixel import ecc_offset, parabola_offset

_LOBE_RADIUS = 3  # px around the peak ignored when looking for the second peak


def _crop(image: np.ndarray, x0: int, y0: int, x1: int, y1: int) -> np.ndarray | None:
    """`image[y0:y1, x0:x1]` as float32, or None if it leaves the image."""
    h, w = image.shape
    if x0 < 0 or y0 < 0 or x1 > w or y1 > h:
        return None
    return np.ascontiguousarray(image[y0:y1, x0:x1], dtype=np.float32)


def extract_template(
    image: np.ndarray, uv: tuple[float, float], half: int
) -> np.ndarray | None:
    """Window of `2 * half + 1` pixels centred exactly on `uv` (bilinear).

    Returns None if the window leaves the image.
    """
    cv2 = require_cv2()
    ux, uy = uv[0] - 0.5, uv[1] - 0.5
    fx, fy = int(np.floor(ux)), int(np.floor(uy))
    x0, y0 = fx - half - 1, fy - half - 1
    crop = _crop(image, x0, y0, fx + half + 3, fy + half + 3)
    if crop is None:
        return None
    size = 2 * half + 1
    return np.asarray(cv2.getRectSubPix(crop, (size, size), (ux - x0, uy - y0)))


def _peak(surface: np.ndarray) -> tuple[int, int, float, float, float]:
    """Integer peak `(iy, ix)`, value, peak ratio and SNR of a similarity surface."""
    iy, ix = (int(i) for i in np.unravel_index(np.argmax(surface), surface.shape))
    score = float(surface[iy, ix])
    snr = score / max(float(np.abs(surface).mean()), 1e-12)
    others = surface.copy()
    others[
        max(iy - _LOBE_RADIUS, 0) : iy + _LOBE_RADIUS + 1,
        max(ix - _LOBE_RADIUS, 0) : ix + _LOBE_RADIUS + 1,
    ] = -np.inf
    second = float(others.max())
    return iy, ix, score, score / second if second > 0 else float("inf"), snr


def _ratio_key(ratio: float) -> float:
    """Sort key of a peak ratio: `inf` is the best, NaN the worst."""
    return -1.0 if np.isnan(ratio) else min(ratio, 1e9)


def match_chip(
    template: np.ndarray, search: np.ndarray, params: MatchParams = DEFAULT_PARAMS
) -> MatchResult:
    """Locate `template` in `search`.

    The template is compared with every integer position of the window with the
    similarity `params.similarity`, then the peak is refined to sub-pixel level
    as `params.subpixel` says. The offset is relative to the centre of `search`,
    which must be larger than `template` by an even number of pixels per axis
    (e.g. both odd).

    Args:
        template: 2D float32 array, already preprocessed if wanted (see
            `match_point`).
        search: 2D float32 array, same.
        params: Matching parameters (`similarity` and the sub-pixel options).

    Returns:
        The result; `offset` is `None` if the template has no texture or the
        peak lies on the edge of the search window.
    """
    th, tw = template.shape
    sh, sw = search.shape
    if sh < th or sw < tw or (sh - th) % 2 or (sw - tw) % 2:
        raise ValueError("search must exceed the template by an even number of px")
    if float(template.std()) < 1e-6 * max(float(np.abs(template).mean()), 1e-12):
        return MatchResult(flags=("flat",))

    if params.similarity == "auto":
        surfaces = [similarity_surface(search, template, n) for n in ("zncc", "oc")]
        peaks = [_peak(sf) for sf in surfaces]
        best = 1 if _ratio_key(peaks[1][3]) > _ratio_key(peaks[0][3]) else 0
        surface, (iy, ix, score, ratio, snr) = surfaces[best], peaks[best]
    else:
        surface = similarity_surface(search, template, params.similarity)
        iy, ix, score, ratio, snr = _peak(surface)
    h, w = surface.shape

    if ix in (0, w - 1) or iy in (0, h - 1):
        return MatchResult(score=score, peak_ratio=ratio, snr=snr, flags=("border",))

    # Centre of the search window in surface coordinates.
    cx, cy = (w - 1) / 2, (h - 1) / 2
    dx, dy = 0.0, 0.0
    flags: tuple[str, ...] = ()
    if params.subpixel != "none":
        dx, dy = parabola_offset(surface, iy, ix)
    if params.subpixel.startswith("ecc_"):
        # Template centre in search coordinates: surface index + half template.
        expected = (ix + dx + (tw - 1) / 2, iy + dy + (th - 1) / 2)
        motion = params.subpixel.removeprefix("ecc_")  # translation | affine
        refined = ecc_offset(template, search, iy, ix, motion, expected)
        if refined is None:
            flags = ("ecc_failed",)
        else:
            dx = refined[0] - (tw - 1) / 2 - ix
            dy = refined[1] - (th - 1) / 2 - iy
    offset = (ix + dx - cx, iy + dy - cy)
    return MatchResult(
        offset=offset, score=score, peak_ratio=ratio, snr=snr, flags=flags
    )


def match_point(
    reference: np.ndarray,
    ref_uv: tuple[float, float],
    target: np.ndarray,
    guess_uv: tuple[float, float],
    params: MatchParams = DEFAULT_PARAMS,
) -> MatchResult:
    """Find in `target` the point at `ref_uv` in `reference`.

    Args:
        reference: Reference image, 2D (grey).
        ref_uv: Point in the reference image (COLMAP pixel convention).
        target: Target image, 2D (grey).
        guess_uv: Expected position in the target; the search covers
            `params.search_radius` pixels around it.
        params: Matching parameters.

    Returns:
        The result with `uv` set; failed (`ok` is False, flag `outside`) when
        the template or the search window leaves an image. With
        `params.refine`, the position comes from the second stage.
    """
    if reference.ndim != 2 or target.ndim != 2:
        raise ValueError("images must be 2D (grey)")
    half, radius = params.half_template, params.search_radius
    pad = PREPROCESS_PAD[params.preprocess]  # context, so the borders are not biased
    template = extract_template(reference, ref_uv, half + pad)
    # Integer search centre: the search window is cut without resampling.
    cx, cy = (int(np.floor(g)) for g in guess_uv)
    reach = half + radius
    search = _crop(target, cx - reach, cy - reach, cx + reach + 1, cy + reach + 1)
    if template is None or search is None:
        return MatchResult(flags=("outside",))
    if params.preprocess != "none":
        template = preprocess(template, params.preprocess)[
            pad : -pad or None, pad : -pad or None
        ]
        search = preprocess(search, params.preprocess)
    result = match_chip(template, search, params)
    if result.offset is None or FATAL_FLAGS.intersection(result.flags):
        return result
    # Search-window centre is pixel (cx, cy), i.e. COLMAP coordinate + 0.5.
    uv = (cx + 0.5 + result.offset[0], cy + 0.5 + result.offset[1])
    result = replace(result, uv=uv)
    if params.refine is None:
        return result
    second = match_point(reference, ref_uv, target, uv, params.refine)
    if second.uv is None:
        return replace(result, flags=(*result.flags, "refine_failed"))
    flags = (*result.flags, *(f for f in second.flags if f not in result.flags))
    return replace(result, uv=second.uv, flags=flags)
