"""Match a template cut from a reference image in a target image.

Pixel convention: COLMAP's, as everywhere in the app - pixel centres at +0.5.
Internally, array index coordinates (centres at integers) are used.
"""

from __future__ import annotations

from dataclasses import replace

import numpy as np

from ._cv import require_cv2
from .methods import zncc_surface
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


def match_chip(
    template: np.ndarray, search: np.ndarray, params: MatchParams = DEFAULT_PARAMS
) -> MatchResult:
    """Locate `template` in `search`.

    The template is matched at every integer position of the window by
    zero-mean normalised cross-correlation, then the peak is refined to
    sub-pixel level as `params.subpixel` says. The offset is relative to the
    centre of `search`, which must be larger than `template` by an even number
    of pixels per axis (e.g. both odd).

    Args:
        template: 2D float32 array.
        search: 2D float32 array.
        params: Matching parameters (only the sub-pixel options are used).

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

    surface = zncc_surface(search, template)
    h, w = surface.shape
    iy, ix = (int(i) for i in np.unravel_index(np.argmax(surface), surface.shape))
    score = float(surface[iy, ix])
    snr = score / max(float(np.abs(surface).mean()), 1e-12)

    others = surface.copy()
    others[
        max(iy - _LOBE_RADIUS, 0) : iy + _LOBE_RADIUS + 1,
        max(ix - _LOBE_RADIUS, 0) : ix + _LOBE_RADIUS + 1,
    ] = -np.inf
    second = float(others.max())
    ratio = score / second if second > 0 else float("inf")

    if ix in (0, w - 1) or iy in (0, h - 1):
        return MatchResult(score=score, peak_ratio=ratio, snr=snr, flags=("border",))

    # Centre of the search window in surface coordinates.
    cx, cy = (w - 1) / 2, (h - 1) / 2
    dx, dy = 0.0, 0.0
    flags: tuple[str, ...] = ()
    if params.subpixel != "none":
        dx, dy = parabola_offset(surface, iy, ix)
    if params.subpixel == "ecc":
        # Template centre in search coordinates: surface index + half template.
        expected = (ix + dx + (tw - 1) / 2, iy + dy + (th - 1) / 2)
        refined = ecc_offset(template, search, iy, ix, params.ecc_motion, expected)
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
        the template or the search window leaves an image.
    """
    if reference.ndim != 2 or target.ndim != 2:
        raise ValueError("images must be 2D (grey)")
    half, radius = params.half_template, params.search_radius
    template = extract_template(reference, ref_uv, half)
    # Integer search centre: the search window is cut without resampling.
    cx, cy = (int(np.floor(g)) for g in guess_uv)
    reach = half + radius
    search = _crop(target, cx - reach, cy - reach, cx + reach + 1, cy + reach + 1)
    if template is None or search is None:
        return MatchResult(flags=("outside",))
    result = match_chip(template, search, params)
    if result.offset is None or FATAL_FLAGS.intersection(result.flags):
        return result
    # Search-window centre is pixel (cx, cy), i.e. COLMAP coordinate + 0.5.
    uv = (cx + 0.5 + result.offset[0], cy + 0.5 + result.offset[1])
    return replace(result, uv=uv)
