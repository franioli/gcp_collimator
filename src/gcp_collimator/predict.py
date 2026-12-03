"""Predict where a point should appear in each image, and check measurements.

Sources, in order of preference:

1. `triangulated` - >= 2 oriented measurements: least-squares ray
   intersection, projected into every image. Also gives per-measurement
   reprojection residuals, which expose bad clicks.
2. `world` - known world coordinates, when the orientation is in the same
   frame (georeferenced reconstruction).
3. `depth` - a single measurement: the ray at the median distance of the
   nearby tie points (a guess), plus the full epipolar curve.
4. `series` - images of a fixed camera without orientation: the measurement in
   another epoch moved by the drift between the two images (`Project.drift`,
   estimated by the series matching).
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from .orientation import Orientation
from .project import Drift, Point

_EPIPOLAR_SAMPLES = 256


@dataclass
class ImageStatus:
    """What is known about one point in one image."""

    measured: tuple[float, float] | None = None
    residual_px: float | None = None
    predicted: tuple[float, float] | None = None
    source: str | None = None
    epipolar: list[list[tuple[float, float]]] | None = None


def triangulate_rays(centres: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """Point minimising the summed squared distance to N >= 2 rays.

    Solves `sum_i (I - d_i d_i^T) X = sum_i (I - d_i d_i^T) c_i` with unit
    directions `d_i` (normal equations of the multi-ray midpoint method). It
    minimises 3D distances, not reprojection error, so it is not the optimal
    estimate under image noise - adequate here, since it only drives
    predictions and residual checks.
    """
    a, b = np.zeros((3, 3)), np.zeros(3)
    for c, d in zip(centres, directions, strict=True):
        d = d / np.linalg.norm(d)
        proj = np.eye(3) - np.outer(d, d)
        a += proj
        b += proj @ c
    return np.linalg.lstsq(a, b, rcond=None)[0]


def _epipolar(
    orientation: Orientation,
    target: str,
    centre: np.ndarray,
    direction: np.ndarray,
    depth_range: tuple[float, float],
) -> list[list[tuple[float, float]]]:
    """Image of a 3D ray segment in `target`, split where it leaves the frame."""
    lines: list[list[tuple[float, float]]] = []
    current: list[tuple[float, float]] = []
    for d in np.geomspace(*depth_range, _EPIPOLAR_SAMPLES):
        uv = orientation.project(target, centre + d * direction)
        if uv is None:
            if len(current) > 1:
                lines.append(current)
            current = []
        else:
            current.append((float(uv[0]), float(uv[1])))
    if len(current) > 1:
        lines.append(current)
    return lines


def _collect_rays(
    orientation: Orientation, point: Point
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Rays of the point's measurements in the oriented images."""
    rays = {}
    for name, uv in point.observations.items():
        ray = orientation.ray(name, np.asarray(uv, float))
        if ray is not None:
            rays[name] = ray
    return rays


# Points whose largest intersection angle is below this are poorly constrained in depth.
MIN_INTERSECTION_DEG = 10.0


@dataclass
class PointStats:
    """Quality of a point, `None` when it cannot be computed.

    Attributes:
        n_images: Number of measurements.
        reproj_px: Mean reprojection error (pixels) of the measurements against
            the point triangulated from them; needs >= 2 oriented measurements.
        world_m: Distance (metres) between the triangulated point and its
            world coordinates; needs the orientation to be in the world frame.
        rms_px: Root mean square of the reprojection errors [px].
        max_px: Largest reprojection error [px].
        angle_deg: Largest intersection angle [deg]: the angle at the point
            between the directions to two of the cameras (triangulation angle).
        low_angle: `angle_deg` is below `MIN_INTERSECTION_DEG`.
    """

    n_images: int = 0
    reproj_px: float | None = None
    world_m: float | None = None
    rms_px: float | None = None
    max_px: float | None = None
    angle_deg: float | None = None
    low_angle: bool = False


def intersection_angle(centres: np.ndarray, xyz: np.ndarray) -> float:
    """Largest angle (degrees), at `xyz`, between the directions to two centres.

    Needs at least two centres; a centre at `xyz` gives NaN.
    """
    v = np.asarray(centres, float) - np.asarray(xyz, float)
    v = v / np.linalg.norm(v, axis=1, keepdims=True)
    # the smallest cosine over all pairs is the largest angle
    cos = np.clip(v @ v.T, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos.min())))


def point_stats(
    orientation: Orientation, point: Point, use_world: bool = False
) -> PointStats:
    """Mean reprojection error and world error of a point.

    Args:
        orientation: Orientation backend.
        point: The point.
        use_world: The orientation is in the frame of `point.world`; without
            it the world error is not meaningful and is left out.
    """
    stats = PointStats(n_images=len(point.observations))
    rays = _collect_rays(orientation, point)
    if len(rays) < 2:
        return stats
    centres, dirs = zip(*rays.values(), strict=True)
    xyz = triangulate_rays(np.array(centres), np.array(dirs))
    errors = []
    for name in rays:
        uv = orientation.project(name, xyz)
        if uv is not None:
            errors.append(np.linalg.norm(uv - np.asarray(point.observations[name])))
    if errors:
        e = np.array(errors)
        stats.reproj_px = float(e.mean())
        stats.rms_px = float(np.sqrt(np.mean(e**2)))
        stats.max_px = float(e.max())
    stats.angle_deg = intersection_angle(np.array(centres), xyz)
    stats.low_angle = bool(stats.angle_deg < MIN_INTERSECTION_DEG)
    if use_world and point.world is not None:
        stats.world_m = float(np.linalg.norm(xyz - np.asarray(point.world)))
    return stats


@dataclass
class GroupStats:
    """Quality summary of a group of points (all control or all check points).

    Attributes:
        n_points: Number of points in the group.
        n_reproj: Points with a reprojection error (>= 2 oriented images).
        reproj_px: Mean of the per-point mean reprojection errors [px].
        n_world: Points with a world error (georeferenced orientation).
        world_rms_m: Root mean square of the world errors [m]; for check
            points this is the independent accuracy of the reconstruction.
        world_max_m: Largest world error [m].
        n_low_angle: Points with an intersection angle below the minimum.
    """

    n_points: int = 0
    n_reproj: int = 0
    reproj_px: float | None = None
    n_world: int = 0
    world_rms_m: float | None = None
    world_max_m: float | None = None
    n_low_angle: int = 0


def summarize(stats: Iterable[PointStats]) -> GroupStats:
    """Aggregate the statistics of a group of points."""
    stats = list(stats)
    reproj = [s.reproj_px for s in stats if s.reproj_px is not None]
    world = np.array([s.world_m for s in stats if s.world_m is not None])
    return GroupStats(
        n_points=len(stats),
        n_reproj=len(reproj),
        reproj_px=float(np.mean(reproj)) if reproj else None,
        n_world=len(world),
        world_rms_m=float(np.sqrt(np.mean(world**2))) if len(world) else None,
        world_max_m=float(world.max()) if len(world) else None,
        n_low_angle=sum(s.low_angle for s in stats),
    )


def predict_point(
    orientation: Orientation,
    point: Point,
    image_names: Iterable[str],
    use_world: bool = False,
    drift: dict[str, dict[str, Drift]] | None = None,
) -> dict[str, ImageStatus]:
    """Status of one point in every image.

    Args:
        orientation: Orientation backend.
        point: The point with its measurements and optional world coordinates.
        image_names: Images to report on.
        use_world: Trust `point.world` to be in the orientation's frame.
        drift: Image motion of a fixed camera, by target then reference image
            (`Project.drift`): where the orientation gives no prediction, the
            point is predicted from a measurement in the reference image
            (`source == "series"`).

    Returns:
        `ImageStatus` per image name.
    """
    rays = _collect_rays(orientation, point)

    xyz, source = None, None
    if len(rays) >= 2:
        centres, dirs = zip(*rays.values(), strict=True)
        xyz, source = (
            triangulate_rays(np.array(centres), np.array(dirs)),
            "triangulated",
        )
    elif use_world and point.world is not None:
        xyz, source = np.asarray(point.world, float), "world"
    elif len(rays) == 1:
        ((name, (c, d)),) = rays.items()
        hint = orientation.depth_hint(name, np.asarray(point.observations[name]))
        if hint is not None:
            xyz, source = c + hint * d, "depth"

    single = next(iter(rays.items())) if len(rays) == 1 else None
    depth_range = orientation.depth_range(single[0]) if single else None

    out = {}
    for name in image_names:
        status = ImageStatus()
        measured = point.observations.get(name)
        if measured is not None:
            status.measured = (float(measured[0]), float(measured[1]))
        uv = orientation.project(name, xyz) if xyz is not None else None
        if uv is not None:
            if measured is None:
                status.predicted, status.source = (float(uv[0]), float(uv[1])), source
            elif source != "depth":
                status.residual_px = float(np.linalg.norm(uv - np.asarray(measured)))
        if measured is None and status.predicted is None and drift and name in drift:
            known = [(d, r) for r, d in drift[name].items() if r in point.observations]
            if known:
                best, ref = max(known, key=lambda t: t[0].n_inliers)
                pred = best.apply(point.observations[ref])
                status.predicted, status.source = (pred[0], pred[1]), "series"
        if single and depth_range and measured is None and orientation.has_image(name):
            status.epipolar = _epipolar(orientation, name, *single[1], depth_range)
        out[name] = status
    return out
