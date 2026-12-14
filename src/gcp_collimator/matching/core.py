"""Match a template cut from a reference image in a target image.

Pixel convention: COLMAP's, as everywhere in the app - pixel centres at +0.5.
Internally, array index coordinates (centres at integers) are used.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sequence
from dataclasses import replace

import numpy as np

from ._cv import require_cv2
from .methods import PREPROCESS_PAD, preprocess, similarity_surface
from .params import DEFAULT_PARAMS, FATAL_FLAGS, MatchParams, MatchResult
from .subpixel import ecc_offset, parabola_offset
from .warp import warp_chip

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


def _peak(
    surface: np.ndarray, valid: np.ndarray | None = None
) -> tuple[int, int, float, float, float]:
    """Integer peak `(iy, ix)`, value, peak ratio and SNR of a similarity surface.

    With `valid`, a boolean array like `surface`, only those positions compete.
    """
    if valid is not None:
        surface = np.where(valid, surface, -1.0)  # below any similarity value
    iy, ix = (int(i) for i in np.unravel_index(np.argmax(surface), surface.shape))
    score = float(surface[iy, ix])
    used = surface if valid is None else surface[valid]
    snr = score / max(float(np.abs(used).mean()), 1e-12)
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
    template: np.ndarray,
    search: np.ndarray,
    params: MatchParams = DEFAULT_PARAMS,
    mask: np.ndarray | None = None,
    valid: np.ndarray | None = None,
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
        mask: Boolean array like `template`: the pixels to compare.
        valid: Boolean array shaped like the similarity surface (`search - template
            + 1` per axis): the positions allowed for the peak (a band along an
            epipolar curve). A peak on the edge of the surface is then not a
            failure, it only gets no parabola refinement.

    Returns:
        The result; `offset` is `None` if the template has no texture or the
        peak lies on the edge of the search window.
    """
    th, tw = template.shape
    sh, sw = search.shape
    if sh < th or sw < tw or (sh - th) % 2 or (sw - tw) % 2:
        raise ValueError("search must exceed the template by an even number of px")
    used = template if mask is None else template[mask]
    if used.size < 4 or float(used.std()) < 1e-6 * max(
        float(np.abs(used).mean()), 1e-12
    ):
        return MatchResult(flags=("flat",))

    if params.similarity == "auto":
        surfaces = [
            similarity_surface(search, template, n, mask) for n in ("zncc", "oc")
        ]
        peaks = [_peak(sf, valid) for sf in surfaces]
        best = 1 if _ratio_key(peaks[1][3]) > _ratio_key(peaks[0][3]) else 0
        surface, (iy, ix, score, ratio, snr) = surfaces[best], peaks[best]
    else:
        surface = similarity_surface(search, template, params.similarity, mask)
        iy, ix, score, ratio, snr = _peak(surface, valid)
    h, w = surface.shape

    on_edge = ix in (0, w - 1) or iy in (0, h - 1)
    if on_edge and valid is None:
        return MatchResult(score=score, peak_ratio=ratio, snr=snr, flags=("border",))

    # Centre of the search window in surface coordinates.
    cx, cy = (w - 1) / 2, (h - 1) / 2
    dx, dy = 0.0, 0.0
    flags: tuple[str, ...] = ()
    if params.subpixel != "none" and not on_edge:
        dx, dy = parabola_offset(surface, iy, ix)
    # OpenCV's ECC mask semantics do not fit a template mask (measured: 0.6 px
    # off where the parabola gives 0.03), so a masked template keeps the parabola.
    if params.subpixel.startswith("ecc_") and mask is None:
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


def _chips(
    reference: np.ndarray,
    ref_uv: tuple[float, float],
    params: MatchParams,
    mask: np.ndarray | None,
    warp: np.ndarray | None,
) -> tuple[np.ndarray, np.ndarray | None] | None:
    """Template (preprocessed) and its mask, or None if it leaves the reference."""
    half = params.half_template
    pad = PREPROCESS_PAD[params.preprocess]  # context, so the borders are not biased
    got = warp_chip(reference, ref_uv, half + pad, warp, mask)
    if got is None:
        return None
    template, t_mask = got
    if params.preprocess != "none":
        template = preprocess(template, params.preprocess)
    if pad:
        template = template[pad:-pad, pad:-pad]
        t_mask = None if t_mask is None else t_mask[pad:-pad, pad:-pad]
    return template, t_mask


def _finish(
    result: MatchResult,
    uv: tuple[float, float],
    reference: np.ndarray,
    ref_uv: tuple[float, float],
    target: np.ndarray,
    params: MatchParams,
    mask: np.ndarray | None,
    warp: np.ndarray | None,
) -> MatchResult:
    """Attach `uv`, then run the optional second stage around it."""
    result = replace(result, uv=uv)
    if params.refine is None:
        return result
    second = match_point(reference, ref_uv, target, uv, params.refine, mask, warp)
    if second.uv is None:
        return replace(result, flags=(*result.flags, "refine_failed"))
    flags = (*result.flags, *(f for f in second.flags if f not in result.flags))
    return replace(result, uv=second.uv, flags=flags)


def match_point(
    reference: np.ndarray,
    ref_uv: tuple[float, float],
    target: np.ndarray,
    guess_uv: tuple[float, float],
    params: MatchParams = DEFAULT_PARAMS,
    mask: np.ndarray | None = None,
    warp: np.ndarray | None = None,
) -> MatchResult:
    """Find in `target` the point at `ref_uv` in `reference`.

    Args:
        reference: Reference image, 2D (grey).
        ref_uv: Point in the reference image (COLMAP pixel convention).
        target: Target image, 2D (grey).
        guess_uv: Expected position in the target; the search covers
            `params.search_radius` pixels around it.
        params: Matching parameters.
        mask: Boolean array like `reference`: where it is False the reference
            pixels are ignored (sky, snow, something that moves).
        warp: Homography from reference to target pixels (COLMAP convention)
            valid around the point: the template is resampled into the target
            geometry before matching (`warp.homography_dlt`).

    Returns:
        The result with `uv` set; failed (`ok` is False, flag `outside`) when
        the template or the search window leaves an image. With
        `params.refine`, the position comes from the second stage.
    """
    if reference.ndim != 2 or target.ndim != 2:
        raise ValueError("images must be 2D (grey)")
    radius = params.search_radius
    chips = _chips(reference, ref_uv, params, mask, warp)
    # Integer search centre: the search window is cut without resampling.
    cx, cy = (int(np.floor(g)) for g in guess_uv)
    reach = params.half_template + radius
    search = _crop(target, cx - reach, cy - reach, cx + reach + 1, cy + reach + 1)
    if chips is None or search is None:
        return MatchResult(flags=("outside",))
    template, t_mask = chips
    if params.preprocess != "none":
        search = preprocess(search, params.preprocess)
    result = match_chip(template, search, params, t_mask)
    if result.offset is None or FATAL_FLAGS.intersection(result.flags):
        return result
    # Search-window centre is pixel (cx, cy), i.e. COLMAP coordinate + 0.5.
    uv = (cx + 0.5 + result.offset[0], cy + 0.5 + result.offset[1])
    return _finish(result, uv, reference, ref_uv, target, params, mask, warp)


BAND_CHUNK_PX = 300  # polyline length searched with one correlation surface


def _chunks(
    curves: list[list[tuple[float, float]]], length: float
) -> list[tuple[int, np.ndarray]]:
    """`(curve index, piece)` for pieces of the polylines of about `length` px."""
    pieces: list[tuple[int, np.ndarray]] = []
    for index, curve in enumerate(curves):
        pts = np.asarray(curve, float)
        if len(pts) < 2:
            continue
        step = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        edges = np.arange(0.0, step[-1] + length, length)
        for a, b in itertools.pairwise(edges):
            inside = (step >= a) & (step <= b)
            lo = max(int(np.argmax(inside)) - 1, 0)
            hi = min(len(pts), int(len(inside) - np.argmax(inside[::-1])) + 1)
            if hi - lo >= 2 and inside.any():
                pieces.append((index, pts[lo:hi]))
    return pieces


def _odd_span(lo: int, hi: int, size: int) -> tuple[int, int]:
    """`[lo, hi)` clamped to `[0, size)`, shortened to an odd length."""
    lo, hi = max(lo, 0), min(hi, size)
    if (hi - lo) % 2 == 0:
        hi -= 1
    return lo, hi


def match_band(
    reference: np.ndarray,
    ref_uv: tuple[float, float],
    target: np.ndarray,
    curves: list[list[tuple[float, float]]],
    band_px: float = 4.0,
    params: MatchParams = DEFAULT_PARAMS,
    mask: np.ndarray | None = None,
    warps: Sequence[np.ndarray | None] | None = None,
) -> MatchResult:
    """Find in `target` the point at `ref_uv`, searching along polylines only.

    For a point measured in a single oriented image the position in the others
    is known to lie on its epipolar curve but not where along it, so the
    template is compared with every position within `band_px` of the curve
    (the correlation is computed piece by piece over windows around the curve)
    and the best peak wins. Its peak ratio compares it with the best peak
    elsewhere in the band, outside the neighbourhood of the winner.

    Args:
        reference: Reference image, 2D (grey).
        ref_uv: Point in the reference image (COLMAP pixel convention).
        target: Target image, 2D (grey).
        curves: Epipolar curve as polylines in target pixels (`predict_point`).
        band_px: Half width of the band around the curve [px]; it should cover
            the error of the orientation. `params.search_radius` is not used.
        params: Matching parameters.
        mask: As for `match_point`.
        warps: One homography (or None) per curve, as `warp` of `match_point`:
            the warp depends on the depth, which varies along the epipolar
            curve, so the curve is given in parts of a depth interval each with
            the warp of its mean depth.

    Returns:
        The result with `uv`; `outside` if the template leaves the reference or
        the curve does not enter the target, `border`-less (see `match_chip`).
    """
    pieces = _chunks(curves, BAND_CHUNK_PX)
    all_chips = {
        i: _chips(reference, ref_uv, params, mask, None if warps is None else warps[i])
        for i in {i for i, _ in pieces}
    }
    chips = {i: c for i, c in all_chips.items() if c is not None}
    pieces = [(i, p) for i, p in pieces if i in chips]
    if not pieces:
        return MatchResult(flags=("outside",))
    half = params.half_template
    margin = int(np.ceil(band_px)) + 2 + half
    cv2 = require_cv2()
    h, w = target.shape
    found: list[tuple[MatchResult, tuple[int, int], int]] = []
    for index, piece in pieces:
        template, t_mask = chips[index]
        lo = np.floor(piece.min(axis=0)).astype(int) - margin
        hi = np.ceil(piece.max(axis=0)).astype(int) + margin + 1
        x0, x1 = _odd_span(lo[0], hi[0], w)
        y0, y1 = _odd_span(lo[1], hi[1], h)
        if x1 - x0 <= 2 * half + 1 or y1 - y0 <= 2 * half + 1:
            continue
        search = _crop(target, x0, y0, x1, y1)
        assert search is not None
        if params.preprocess != "none":
            search = preprocess(search, params.preprocess)
        band = np.zeros(search.shape, np.uint8)
        shift = 4  # sub-pixel vertices
        line = np.round((piece - 0.5 - [x0, y0]) * (1 << shift)).astype(np.int32)
        cv2.polylines(
            band, [line], False, 1, int(2 * round(band_px) + 1), cv2.LINE_8, shift
        )
        valid = band[half : search.shape[0] - half, half : search.shape[1] - half] > 0
        if not valid.any():
            continue
        result = match_chip(template, search, params, t_mask, valid)
        if result.offset is None:
            continue
        centre = ((x0 + x1 - 1) // 2, (y0 + y1 - 1) // 2)
        found.append((result, centre, index))
    if not found:
        return MatchResult(flags=("outside",))
    positions = [
        (c[0] + 0.5 + r.offset[0], c[1] + 0.5 + r.offset[1])  # type: ignore[index]
        for r, c, _ in found
    ]
    best = max(range(len(found)), key=lambda i: found[i][0].score)
    result, uv = found[best][0], positions[best]
    warp = None if warps is None else warps[found[best][2]]
    # Peak ratio against the best peak of the other pieces that is not the same lobe.
    rivals = [
        r.score
        for i, (r, _, _) in enumerate(found)
        if i != best and math.dist(positions[i], uv) > _LOBE_RADIUS
    ]
    if rivals and max(rivals) > 0:
        result = replace(
            result, peak_ratio=min(result.peak_ratio, result.score / max(rivals))
        )
    return _finish(result, uv, reference, ref_uv, target, params, mask, warp)
