"""Coregistration transforms of the images of a series, as JSON, for programs.

For every image of every series: the markers with their displacement from the
master, and the transform that maps a pixel of the image to the master image
(`[u_m, v_m, 1] ~ matrix @ [u, v, 1]`). Points and images are transformed or warped
afterwards by the reader; nothing here changes a stored measurement
(plans/PLAN_COREGISTRATION.md sections 3 and 8).
"""

from __future__ import annotations

import math
from dataclasses import asdict, replace
from datetime import datetime
from typing import Any

import numpy as np

from ..project import Drift, Project, app_version, dump_json, series_key
from ..series import (
    coregister,
    group_series,
    marker_displacements,
    to_opencv,
    transform_params,
)
from .base import Exported, ImageSizes

DESCRIPTION = (
    "matrix maps a pixel of the image to the master image of its series: "
    "[u_master, v_master, 1] ~ matrix @ [u, v, 1]. Warp the image with matrix_opencv "
    "(cv2.warpPerspective(image, matrix_opencv, master_size)) to coregister it onto "
    "the master. Images outside a series have no master and are not listed."
)
PIXEL_CONVENTION = (
    "matrix: colmap (pixel centres at +0.5, as the measurements); "
    "matrix_opencv: pixel centres at integers"
)
_IDENTITY = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]]


def _rows(m: Any) -> list[list[float]]:
    return [[float(v) for v in row] for row in np.array(m, float).reshape(3, 3)]


def _num(v: float | None) -> float | None:
    return None if v is None or not math.isfinite(v) else float(v)


def _transform(drift: Drift) -> dict[str, Any]:
    return {
        "model": drift.kind,
        "matrix": _rows(drift.matrix),
        "matrix_opencv": _rows(to_opencv(drift.matrix)),
        "params": transform_params(drift),
        "source": drift.source or "markers",
        "method": drift.method or None,
        "coverage": _num(drift.coverage),
        "robust": drift.robust,
        "n_points": drift.n,
        "n_inliers": drift.n_inliers,
        "rms_px": _num(drift.rms_px),
        "loo_rms_px": _num(drift.loo_rms_px),
        "warnings": list(drift.warnings),
    }


def _image(
    project: Project, name: str, reference: str | None, size: tuple[int, int] | None
) -> dict[str, Any]:
    """Markers, statistics and transform of one image."""
    drift = project.transforms.get(name)
    h = np.array(drift.matrix).reshape(3, 3) if drift else None
    markers: dict[str, Any] = {}
    for p in project.points.values():
        if name not in p.observations:
            continue
        u, v = p.observations[name]
        um = vm = dx = dy = res = inlier = None
        if reference is not None and reference in p.observations:
            um, vm = p.observations[reference]
            dx, dy = u - um, v - vm
            if h is not None:
                x = h @ [u, v, 1.0]
                res = float(math.hypot(x[0] / x[2] - um, x[1] / x[2] - vm))
                inlier = res <= project.drift_tolerance_px
        markers[p.label] = {
            "u": u, "v": v, "u_master": um, "v_master": vm, "dx": dx, "dy": dy,
            "residual_px": res, "inlier": inlier,
        }  # fmt: skip
    shifts = (
        np.array(list(marker_displacements(project, name, reference).values()))
        if reference
        else np.empty((0, 2))
    )
    stats = None
    if len(shifts):
        mean = shifts.mean(axis=0)
        spread = float(np.sqrt(np.mean(np.sum((shifts - mean) ** 2, axis=1))))
        stats = {
            "n_markers": len(shifts),
            "mean_dx": float(mean[0]),
            "mean_dy": float(mean[1]),
            "spread_px": spread,
        }
    out: dict[str, Any] = {
        "size": list(size) if size else None,
        "markers": markers,
        "stats": stats,
        "transform": None,
    }
    if name == reference:
        out["transform"] = {
            "model": "identity",
            "matrix": _IDENTITY,
            "matrix_opencv": _IDENTITY,
        }
    elif drift is not None:
        out["transform"] = _transform(drift)
    else:
        if project.transform_source == "off":
            out["reason"] = "the transformation source is off"
        elif project.transform_source == "features":
            out["reason"] = (
                "no master image in the series"
                if reference is None
                else "no image-feature transform (too few inliers, or not estimated)"
            )
        else:
            out["reason"] = (
                "no master or measured image in the series"
                if reference is None
                else "no marker measured in both this image and the master"
            )
    return out


def build(project: Project, image_sizes: ImageSizes) -> dict[str, Any]:
    """Coregistration of every image of `image_sizes`, by the project's source.

    Markers: fitted from the markers now. Image features: the stored transforms (the
    estimation is a separate job). Off: none, every image is listed with a null.
    """
    names = sorted(image_sizes)
    if project.transform_source == "features":
        fresh = replace(
            project,
            transforms={
                n: d for n, d in project.transforms.items() if n in image_sizes
            },
            transform_reference=dict(project.transform_reference),
        )
    else:
        fresh = replace(project, transforms={}, transform_reference={})
        coregister(fresh, names)
    references = fresh.reference_images()
    series: dict[str, Any] = {}
    for key, members in sorted(group_series(names).items()):
        reference = references.get(key)
        series[key] = {
            "master": reference,
            "master_is_chosen": key in project.series_masters,
            "master_size": list(image_sizes[reference]) if reference else None,
            "images": {
                n: _image(fresh, n, reference, image_sizes.get(n)) for n in members
            },
        }
    return {
        "format": "gcp-collimator coregistration",
        "version": 1,
        "app_version": app_version(),
        "created": datetime.now().astimezone().isoformat(timespec="seconds"),
        "direction": "image_to_master",
        "description": DESCRIPTION,
        "pixel_convention": PIXEL_CONVENTION,
        "transformation_source": project.transform_source,
        "model": project.drift_model,
        "robust": project.drift_robust,
        "tolerance_px": project.drift_tolerance_px,
        "features": asdict(project.features)
        if project.transform_source == "features"
        else None,
        "series": series,
    }


def write_json(project: Project, image_sizes: ImageSizes) -> Exported:
    """The coregistration of the series as JSON; the file lists every image."""
    data = build(project, image_sizes)
    warnings = []
    if not any(series_key(n) for n in image_sizes):
        warnings.append("no image belongs to a series: nothing to coregister")
    return Exported(dump_json(data) + "\n", warnings)
