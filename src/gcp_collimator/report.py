"""Quality report of a project: one row per point, then the control / check summary.

Written as CSV. The statistics are the ones the app shows (`predict.point_stats`); they
need a reconstruction to be meaningful, and are left empty without one.
"""

from __future__ import annotations

import csv
import io

from .orientation import Orientation
from .predict import PointStats, point_stats, summarize
from .project import Project

# Same threshold as the app's highlight of residuals [px].
RESIDUAL_WARN_PX = 3.0

POINT_FIELDS = [
    "label",
    "role",
    "n_images",
    "reproj_mean_px",
    "reproj_rms_px",
    "reproj_max_px",
    "intersection_angle_deg",
    "world_error_m",
    "flags",
]
GROUP_FIELDS = [
    "group",
    "n_points",
    "n_reproj",
    "reproj_mean_px",
    "n_world",
    "world_rms_m",
    "world_max_m",
    "n_low_angle",
]


def _num(value: float | None, digits: int) -> str:
    return "" if value is None else f"{value:.{digits}f}"


def _flags(stats: PointStats) -> str:
    out = []
    if stats.low_angle:
        out.append("low intersection angle")
    if stats.max_px is not None and stats.max_px > RESIDUAL_WARN_PX:
        out.append(f"max residual above {RESIDUAL_WARN_PX:g} px")
    return "; ".join(out)


def report_csv(project: Project, orientation: Orientation, use_world: bool) -> str:
    """The report of `project` as CSV text (points, blank line, group summary)."""
    stats = {
        p.label: point_stats(orientation, p, use_world) for p in project.points.values()
    }
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(POINT_FIELDS)
    for p in project.points.values():
        s = stats[p.label]
        writer.writerow(
            [
                p.label,
                "check" if p.check else "control",
                s.n_images,
                _num(s.reproj_px, 3),
                _num(s.rms_px, 3),
                _num(s.max_px, 3),
                _num(s.angle_deg, 1),
                _num(s.world_m, 4),
                _flags(s),
            ]
        )
    writer.writerow([])
    writer.writerow(GROUP_FIELDS)
    for role in ("control", "check"):
        group = [
            stats[p.label]
            for p in project.points.values()
            if p.check == (role == "check")
        ]
        g = summarize(group)
        writer.writerow(
            [
                role,
                g.n_points,
                g.n_reproj,
                _num(g.reproj_px, 3),
                g.n_world,
                _num(g.world_rms_m, 4),
                _num(g.world_max_m, 4),
                g.n_low_angle,
            ]
        )
    return buf.getvalue()
