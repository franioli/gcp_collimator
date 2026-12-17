"""Matching in an oriented block: template warp, epipolar search, back check.

Where `refine.match_points` decides what to match and what to accept, this
module matches one point of one reference image in one target image using the
orientation (see `plans/PLAN_MATCHING.md`, section 4). The pure image code is in
`gcp_collimator.matching`.
"""

from __future__ import annotations

import itertools
import math
from dataclasses import dataclass, replace

import numpy as np

from .matching import (
    MatchParams,
    MatchResult,
    apply_homography,
    homography_dlt,
    match_band,
    match_point,
)
from .orientation import Orientation
from .predict import ImageStatus, epipolar_samples, polylines, triangulate_rays

WARPS = ("none", "facing", "bisector", "vertical")
_GRID = 5  # points per side of the plane footprint
_MAX_DISTORTION = 8.0  # warps squeezing or stretching the template more are dropped
_LOCAL_RADIUS = 6  # px, second pass and back check
_DEPTH_BAND_RATIO = 1.3  # depth ratio within which one template warp is used
_MIN_ANGLE_DEG = 1.0  # rays closer than this do not fix a depth


@dataclass
class BlockMatch:
    """Result of `match_block_point`.

    Attributes:
        result: The match in the target image.
        back_px: Distance [px] between the reference point and where the match
            of the target template in the reference image falls (forward-backward
            check); `None` if not computed or the back match failed.
        warped: A template warp was used.
    """

    result: MatchResult
    back_px: float | None = None
    warped: bool = False


def plane_normal(
    kind: str,
    xyz: np.ndarray,
    centre_ref: np.ndarray,
    centre_tgt: np.ndarray,
    up: np.ndarray | None,
) -> np.ndarray | None:
    """Unit normal of the local plane at `xyz`, facing the cameras.

    `facing`: towards the reference camera; `bisector`: halfway between the
    directions to the two cameras; `vertical`: along `up` (None: not available,
    e.g. the orientation is not in a world frame).
    """
    to_ref = centre_ref - xyz
    to_tgt = centre_tgt - xyz
    if kind == "facing":
        n = to_ref
    elif kind == "bisector":
        n = to_ref / np.linalg.norm(to_ref) + to_tgt / np.linalg.norm(to_tgt)
    elif kind == "vertical":
        if up is None:
            return None
        n = np.asarray(up, float) * (1.0 if np.dot(up, to_ref) >= 0 else -1.0)
    else:
        raise ValueError(f"warp must be one of {WARPS}")
    norm = np.linalg.norm(n)
    return n / norm if norm > 1e-9 else None


def plane_homography(
    orientation: Orientation,
    reference: str,
    target: str,
    ref_uv: tuple[float, float],
    xyz: np.ndarray,
    kind: str,
    half_px: float,
    up: np.ndarray | None = None,
) -> np.ndarray | None:
    """Homography reference -> target pixels induced by a plane through `xyz`.

    A `_GRID` x `_GRID` grid of points of the plane, covering about the template
    (`half_px` pixels around the point in the reference), is projected into both
    images through the orientation (so lens distortion is included) and the
    homography is fitted by DLT. Without distortion this is the plane-induced
    `H = K' (R - t n^T / d) K^-1` (Hartley & Zisserman 2nd ed., sec. 13.1).

    Returns:
        `H`, or `None` if the grid is not visible in both images, the cameras'
        centres or the focal are unknown, or the warp would squeeze or stretch
        the template by more than a factor of 8 (a plane seen almost edge-on).
    """
    ray = orientation.ray(reference, np.asarray(ref_uv, float))
    other = orientation.ray(target, np.asarray(ref_uv, float))
    focal = orientation.focal(reference)
    if ray is None or other is None or not focal:
        return None
    centre_ref, centre_tgt = ray[0], other[0]
    n = plane_normal(kind, xyz, centre_ref, centre_tgt, up)
    if n is None:
        return None
    helper = np.array([1.0, 0, 0]) if abs(n[0]) < 0.9 else np.array([0, 1.0, 0])
    e1 = np.cross(n, helper)
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(n, e1)
    extent = half_px * np.linalg.norm(xyz - centre_ref) / focal
    steps = np.linspace(-1.0, 1.0, _GRID) * extent
    src, dst = [], []
    for a in steps:
        for b in steps:
            x = xyz + a * e1 + b * e2
            p, q = orientation.project(reference, x), orientation.project(target, x)
            if p is None or q is None:
                return None
            src.append(p)
            dst.append(q)
    h = homography_dlt(np.array(src), np.array(dst))
    if h is None:
        return None
    sv = np.linalg.svd(_jacobian(h, ref_uv), compute_uv=False)
    if (
        sv[1] < 1e-9
        or sv[0] / sv[1] > _MAX_DISTORTION
        or not (1 / _MAX_DISTORTION < math.sqrt(sv[0] * sv[1]) < _MAX_DISTORTION)
    ):
        return None
    return h


def _jacobian(h: np.ndarray, uv: tuple[float, float]) -> np.ndarray:
    """Local 2x2 linearisation of the homography at `uv` (finite differences)."""
    p0 = np.array(apply_homography(h, uv))
    cols = [
        np.array(apply_homography(h, (uv[0] + dx, uv[1] + dy))) - p0
        for dx, dy in ((1.0, 0.0), (0.0, 1.0))
    ]
    return np.stack(cols, axis=1)


def _triangulate(
    orientation: Orientation,
    reference: str,
    ref_uv: tuple[float, float],
    target: str,
    uv: tuple[float, float],
) -> np.ndarray | None:
    """Point seen at `ref_uv` and `uv`; None if the two rays are almost parallel."""
    a = orientation.ray(reference, np.asarray(ref_uv, float))
    b = orientation.ray(target, np.asarray(uv, float))
    if a is None or b is None:
        return None
    angle = math.degrees(math.acos(np.clip(np.dot(a[1], b[1]), -1.0, 1.0)))
    if angle < _MIN_ANGLE_DEG:
        return None
    return triangulate_rays(np.array([a[0], b[0]]), np.array([a[1], b[1]]))


def depth_curves(
    orientation: Orientation,
    reference: str,
    target: str,
    ref_uv: tuple[float, float],
    max_ratio: float = _DEPTH_BAND_RATIO,
) -> list[tuple[list[list[tuple[float, float]]], np.ndarray]]:
    """Epipolar curve of `ref_uv` in `target` in parts of one depth interval each.

    Returns `(polylines, xyz)` per interval: the image of the ray between two
    depths whose ratio is at most `max_ratio`, and the point of the ray at their
    geometric mean (where the template warp is evaluated). Empty if the ray or
    the depth range is unknown.
    """
    ray = orientation.ray(reference, np.asarray(ref_uv, float))
    span = orientation.depth_range(reference)
    if ray is None or span is None:
        return []
    count = min(
        max(math.ceil(math.log(span[1] / span[0]) / math.log(max_ratio)), 1), 24
    )
    edges = np.geomspace(span[0], span[1], count + 1)
    samples = epipolar_samples(orientation, target, ray[0], ray[1], span, edges)
    out = []
    for lo, hi in itertools.pairwise(edges):
        inside = [x for x in samples if lo * (1 - 1e-9) <= x[0] <= hi * (1 + 1e-9)]
        lines = polylines(inside)
        if lines:
            out.append((lines, ray[0] + math.sqrt(lo * hi) * ray[1]))
    return out


def _match_depth_bands(
    orientation: Orientation,
    ref_img: np.ndarray,
    tgt_img: np.ndarray,
    reference: str,
    target: str,
    ref_uv: tuple[float, float],
    params: MatchParams,
    warp: str,
    band_px: float,
    mask: np.ndarray | None,
    half: int,
    up: np.ndarray | None,
) -> MatchResult:
    """Band search with a template warp per depth interval (`depth_curves`)."""
    bands = depth_curves(orientation, reference, target, ref_uv)
    curves, warps = [], []
    for lines, xyz in bands:
        h = plane_homography(
            orientation, reference, target, ref_uv, xyz, warp, half, up
        )
        for line in lines:
            curves.append(line)
            warps.append(h)
    if not curves:
        return MatchResult(flags=("outside",))
    return match_band(ref_img, ref_uv, tgt_img, curves, band_px, params, mask, warps)


def match_block_point(
    orientation: Orientation,
    ref_img: np.ndarray,
    tgt_img: np.ndarray,
    reference: str,
    target: str,
    ref_uv: tuple[float, float],
    status: ImageStatus,
    xyz: np.ndarray | None,
    params: MatchParams,
    warp: str = "none",
    band_px: float = 4.0,
    mask: np.ndarray | None = None,
    up: np.ndarray | None = None,
    back_check: bool = False,
) -> BlockMatch:
    """Find the point of `ref_img` at `ref_uv` in `tgt_img`.

    With a single measurement (`status.epipolar` is set) the search runs along
    the curve (`match_band`); otherwise in a window of
    `params.search_radius` around `status.predicted`. With `warp` other than
    `none` and a 3D point `xyz`, the template is resampled with the homography of
    the local plane (`plane_homography`); after a band search the depth is only
    a guess, so the match is repeated around the result with the plane through
    the point the two rays now intersect in. `back_check` matches the target
    template back into the reference image.

    Returns:
        The match; the result has no `uv` if nothing was found.
    """
    half = params.half_template + 1
    if warp == "vertical" and up is None:
        warp = "bisector"  # no world frame
    banded = bool(status.epipolar)  # only set for a single measurement
    h = None  # warp of the match; with a band search known only after pass 2
    if warp != "none" and xyz is not None and not banded:
        h = plane_homography(
            orientation, reference, target, ref_uv, xyz, warp, half, up
        )
    if banded:
        assert status.epipolar is not None
        if warp == "none":
            result = match_band(
                ref_img, ref_uv, tgt_img, status.epipolar, band_px, params, mask
            )
        else:
            result = _match_depth_bands(
                orientation, ref_img, tgt_img, reference, target, ref_uv,
                params, warp, band_px, mask, half, up,
            )  # fmt: skip
    elif status.predicted is not None:
        result = match_point(
            ref_img, ref_uv, tgt_img, status.predicted, params, mask, h
        )
    else:
        return BlockMatch(MatchResult(flags=("outside",)))
    if result.uv is None:
        return BlockMatch(result)
    if banded and warp != "none":
        # Now the depth is known: warp with the plane through the triangulated
        # point and match again around the result.
        better = _triangulate(orientation, reference, ref_uv, target, result.uv)
        if better is not None:
            h2 = plane_homography(
                orientation, reference, target, ref_uv, better, warp, half, up
            )
            local = replace(
                params, search_radius=min(params.search_radius, _LOCAL_RADIUS)
            )
            second = match_point(ref_img, ref_uv, tgt_img, result.uv, local, mask, h2)
            if second.uv is not None and h2 is not None:
                result, h = second, h2
            elif h2 is None:
                h = None
    back_px = None
    if back_check and result.uv is not None:
        back_px = _back_distance(ref_img, tgt_img, ref_uv, result.uv, params, h)
    return BlockMatch(result, back_px, h is not None)


def _back_distance(
    ref_img: np.ndarray,
    tgt_img: np.ndarray,
    ref_uv: tuple[float, float],
    uv: tuple[float, float],
    params: MatchParams,
    h: np.ndarray | None,
) -> float | None:
    """Distance [px] of the target template's match in the reference from `ref_uv`."""
    inverse = None if h is None else np.linalg.inv(h)
    back_params = replace(params, search_radius=_LOCAL_RADIUS)
    # Start from where the warp (or nothing) says the reference point should be.
    start = ref_uv if inverse is None else apply_homography(inverse, uv)
    back = match_point(tgt_img, uv, ref_img, start, back_params, None, inverse)
    return None if back.uv is None else math.dist(back.uv, ref_uv)
