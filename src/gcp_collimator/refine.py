"""Find measured points in the other images by template matching.

Glue between the project (points, measurements, orientation) and the matching
engine (`gcp_collimator.matching`, which needs the `match` extra). A point
measured by hand in one or more images is searched in the other images starting
from the predicted position; every match is stored in `Point.matches` and is
either accepted into the measurements automatically or left pending for review,
as the `AcceptPolicy` says. See `PLAN_MATCHING.md`.
"""

from __future__ import annotations

import functools
import logging
import math
import time
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .api import list_images, load_orientation
from .matching import (
    DEFAULT_PARAMS,
    ROBUST_PARAMS,
    MatchParams,
    MatchResult,
    match_point,
)
from .orientation import Orientation
from .predict import ImageStatus, predict_point
from .project import Drift, Match, Point, Project
from .series import Pair, fit_drift, group_series

logger = logging.getLogger(__name__)

PRESETS: dict[str, MatchParams] = {
    "zncc": DEFAULT_PARAMS,
    "oc": MatchParams(similarity="oc"),
    "robust": ROBUST_PARAMS,
}
_PRESET_HELP = ", ".join(PRESETS)
_MODES = ("manual", "auto")
_ON_FAIL = ("pending", "rejected")


@dataclass
class AcceptPolicy:
    """What happens to a match.

    Attributes:
        mode: `manual`: every match stays `pending` until reviewed (the
            criteria below are still evaluated and reported as hints);
            `auto`: a match passing every criterion is `accepted`.
        min_peak_ratio: Smallest accepted peak ratio (uniqueness of the match).
            On the synthetic dataset of `docs/matching_methods.md` 1.3 flags
            95 % of the complete errors, with 1.6 % of them among the accepted
            matches, and sends 24 % of the good matches to review; 1.2 sends
            14 % and leaves 4.9 %. Uncalibrated on real images.
        min_score: Smallest accepted correlation score; 0 disables it (the
            score falls with noise even for good matches and is inverted under
            shadows, so it is not used by default).
        max_pred_px: Largest distance [px] from the position predicted by
            triangulation or by the world coordinates.
        max_epipolar_px: Largest distance [px] from the epipolar curve when
            the point has a single measurement (the position along the curve is
            not known). Initial value, not calibrated.
        max_consensus_px: Series: largest distance [px] of the match from the
            position the drift of the other points predicts; also the tolerance
            of the drift fit. Initial value, not calibrated.
        min_drift_points: Series: fewest points the drift must agree with; 1
            accepts a drift estimated from the point itself (no consensus), 2
            or more require the points to agree.
        on_fail: Auto mode, match failing a criterion: leave it `pending` for
            review or mark it `rejected`.
    """

    mode: str = "manual"
    min_peak_ratio: float = 1.3
    min_score: float = 0.0
    max_pred_px: float = 5.0
    max_epipolar_px: float = 5.0
    max_consensus_px: float = 3.0
    min_drift_points: int = 1
    on_fail: str = "pending"

    def __post_init__(self) -> None:
        """Validate the choices."""
        if self.mode not in _MODES or self.on_fail not in _ON_FAIL:
            raise ValueError(f"mode must be one of {_MODES}, on_fail one of {_ON_FAIL}")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> AcceptPolicy:
        """Policy from a JSON object; unknown keys are an error."""
        names = {f.name for f in fields(cls)}
        unknown = set(data) - names
        if unknown:
            raise ValueError(f"unknown policy keys {sorted(unknown)}")
        return cls(**data)


@dataclass
class MatchOutcome:
    """What happened to one point in one image.

    `status` is `accepted`, `pending`, `rejected` (stored in the project) or
    `failed` (no position found: not stored).
    """

    label: str
    image: str
    reference: str
    guess: tuple[float, float]
    result: MatchResult
    status: str
    reason: str = ""
    source: str = ""  # prediction the guess came from

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe summary."""

        def num(v: float) -> float | None:
            return v if math.isfinite(v) else None

        return {
            "label": self.label,
            "image": self.image,
            "reference": self.reference,
            "status": self.status,
            "reason": self.reason,
            "source": self.source,
            "uv": list(self.result.uv) if self.result.uv else None,
            "score": num(self.result.score),
            "peak_ratio": num(self.result.peak_ratio),
            "flags": list(self.result.flags),
        }


@dataclass
class MatchReport:
    """Outcome of a `match_points` call."""

    outcomes: list[MatchOutcome] = field(default_factory=list)
    skipped: list[tuple[str, str, str]] = field(
        default_factory=list
    )  # label, image, why
    drifts: list[tuple[str, str, Drift]] = field(
        default_factory=list
    )  # target image, reference image, drift (series mode)

    def count(self, status: str) -> int:
        """Number of outcomes with this status."""
        return sum(o.status == status for o in self.outcomes)

    def summary(self) -> list[str]:
        """Plain sentences."""
        lines = [
            f"{len(self.outcomes)} matches: {self.count('accepted')} accepted, "
            f"{self.count('pending')} pending, {self.count('rejected')} rejected, "
            f"{self.count('failed')} not found"
        ]
        if self.skipped:
            why: dict[str, int] = {}
            for _, _, reason in self.skipped:
                why[reason] = why.get(reason, 0) + 1
            lines.append("skipped: " + ", ".join(f"{n} {r}" for r, n in why.items()))
        for target, reference, d in self.drifts:
            lines.append(
                f"drift {reference} -> {target}: {d.kind} from {d.n_inliers} of "
                f"{d.n} points, rms {d.rms_px:.2f} px"
            )
        return lines

    def to_dict(self) -> dict[str, Any]:
        """JSON-safe form for the server."""
        return {
            "outcomes": [o.to_dict() for o in self.outcomes],
            "skipped": [list(s) for s in self.skipped],
            "drifts": [
                {
                    "target": t,
                    "reference": r,
                    "kind": d.kind,
                    "n": d.n,
                    "n_inliers": d.n_inliers,
                    "rms_px": d.rms_px,
                }
                for t, r, d in self.drifts
            ],
            "summary": self.summary(),
        }


@functools.lru_cache(maxsize=8)
def _load_gray(path: str) -> np.ndarray:
    """Image as a 2D uint8 array (a few images are kept, large blocks do not fit)."""
    with Image.open(path) as im:
        return np.asarray(im.convert("L"))


def _polyline_distance(
    uv: tuple[float, float], lines: list[list[tuple[float, float]]]
) -> float:
    """Distance from `uv` to a set of polylines (inf if there are none)."""
    best = math.inf
    p = np.asarray(uv, float)
    for line in lines:
        pts = np.asarray(line, float)
        if len(pts) < 2:
            continue
        a, b = pts[:-1], pts[1:]
        ab = b - a
        t = np.clip(((p - a) * ab).sum(1) / np.maximum((ab * ab).sum(1), 1e-12), 0, 1)
        best = min(best, float(np.linalg.norm(a + t[:, None] * ab - p, axis=1).min()))
    return best


def _decide(
    result: MatchResult,
    policy: AcceptPolicy,
    status: ImageStatus,
    n_drift: int | None = None,
) -> tuple[str, str]:
    """Status and reasons (hints) of a successful match.

    `n_drift` is the number of points the drift agreed with (series mode).
    """
    reasons = []
    if not result.peak_ratio >= policy.min_peak_ratio:
        reasons.append(
            f"peak ratio {result.peak_ratio:.2f} below {policy.min_peak_ratio:g}"
        )
    if policy.min_score > 0 and not result.score >= policy.min_score:
        reasons.append(f"score {result.score:.2f} below {policy.min_score:g}")
    assert result.uv is not None
    if status.source in ("triangulated", "world") and status.predicted is not None:
        d = math.dist(result.uv, status.predicted)
        if d > policy.max_pred_px:
            reasons.append(
                f"{d:.1f} px from the prediction (limit {policy.max_pred_px:g})"
            )
    elif status.source == "depth" and status.epipolar:
        d = _polyline_distance(result.uv, status.epipolar)
        if d > policy.max_epipolar_px:
            reasons.append(
                f"{d:.1f} px from the epipolar curve (limit {policy.max_epipolar_px:g})"
            )
    elif status.source == "series" and status.predicted is not None:
        d = math.dist(result.uv, status.predicted)
        if d > policy.max_consensus_px:
            reasons.append(
                f"{d:.1f} px from the drift of the other points "
                f"(limit {policy.max_consensus_px:g})"
            )
    if n_drift is not None and n_drift < policy.min_drift_points:
        reasons.append(
            f"drift agrees with {n_drift} points, {policy.min_drift_points} required"
        )
    reasons += [
        f"flag {f}" for f in result.flags if f in ("ecc_failed", "refine_failed")
    ]
    if policy.mode == "manual":
        return "pending", "; ".join(reasons)
    if not reasons:
        return "accepted", ""
    return policy.on_fail, "; ".join(reasons)


def _record(
    report: MatchReport,
    point: Point,
    label: str,
    image: str,
    reference: str,
    guess: tuple[float, float],
    result: MatchResult,
    decision: str,
    reason: str,
    source: str,
    method: str,
) -> None:
    """Store a match in the point (if found) and add it to the report."""
    if result.uv is None:
        decision, reason = "failed", ", ".join(result.flags)
        logger.debug("%s in %s: not found (%s)", label, image, reason)
    else:
        logger.debug(
            "%s in %s: %s, peak ratio %.2f, score %.2f, from %s%s",
            label, image, decision, result.peak_ratio, result.score, reference,
            f" ({reason})" if reason else "",
        )  # fmt: skip
        point.matches[image] = Match(
            result.uv,
            decision,
            result.score,
            result.peak_ratio,
            result.snr,
            reference,
            method,
            list(result.flags),
            reason,
        )
        if decision == "accepted":
            point.observations[image] = result.uv
    report.outcomes.append(
        MatchOutcome(label, image, reference, guess, result, decision, reason, source)
    )


def _reference(
    point: Point, status: dict[str, ImageStatus], names: set[str]
) -> str | None:
    """Image of the template: the manual measurement with the lowest residual."""
    manual = [
        n
        for n in point.observations
        if n in names
        and not (n in point.matches and point.matches[n].status == "accepted")
    ]
    pool = manual or [n for n in point.observations if n in names]
    if not pool:
        return None

    def residual(name: str) -> float:
        r = status[name].residual_px if name in status else None
        return math.inf if r is None else r

    return min(pool, key=residual)


def match_points(
    project: Project,
    labels: Iterable[str] | None = None,
    images: Iterable[str] | None = None,
    mode: str = "block",
    params: MatchParams = ROBUST_PARAMS,
    policy: AcceptPolicy | None = None,
    orientation: Orientation | None = None,
    retry_rejected: bool = False,
    series_radius: int = 60,
    local_radius: int = 8,
    references: Mapping[str, str] | None = None,
    masters: Iterable[str] | None = None,
) -> MatchReport:
    """Find the measured points of `project` in the images that lack them.

    Two modes. **block**: oriented images; the template is cut from the manual
    measurement with the lowest residual and searched in each other image around
    the predicted position (triangulation of the measurements, world coordinates
    or, with a single measurement, the median depth of the nearby tie points;
    `predict_point`). **series**: images of a fixed camera at different times
    (one folder per camera, `series.group_series`), no orientation needed; per
    target image, the points of each reference image are matched with a wide
    search (`series_radius`), the drift between the two images is fitted
    robustly from those matches and from the points measured by hand in both
    (`series.fit_drift`), and every point is matched again in a small window
    (`local_radius`) around the position the drift predicts, which must agree
    with the match (`AcceptPolicy.max_consensus_px`). The drift is kept in
    `project.drift`. The project is changed in place: each match is stored in
    `Point.matches`, and accepted ones are also added to the observations.
    Nothing is saved.

    Args:
        project: Project with `sources.image_dir` and, in block mode, a
            reconstruction (`sources.reconstruction`) or the `orientation`.
        labels: Points to process (default all).
        images: Images to search in (default all that lack a measurement).
        mode: `block` or `series`.
        params: Matching parameters; `PRESETS` has some. `search_radius` is the
            window of the block mode.
        policy: Accept policy (default: automatic acceptance, for headless
            use; the app passes a manual one).
        orientation: Block mode: orientation backend (default: the project's).
        retry_rejected: Match again the images where a match was rejected.
        series_radius: Series: search radius of the first, wide matching [px].
        local_radius: Series: search radius around the drift prediction [px].
        references: Series: reference image to use for given points.
        masters: Series: master images, i.e. the images to cut the templates
            from, for the points measured in them; for a point measured in
            several epochs of a series this replaces the default, the earliest
            manual measurement. Several masters can be given (one per camera).

    Returns:
        The report (per point and image: result, status, reason; the drifts).

    Raises:
        ImportError: OpenCV is missing (extra `match`).
    """
    if mode not in ("block", "series"):
        raise ValueError("mode must be 'block' or 'series'")
    folder = project.sources.image_dir
    if folder is None or not folder.is_dir():
        raise ValueError("the project has no image folder")
    policy = policy or AcceptPolicy(mode="auto")
    masters = set(masters or ()) | set(project.series_masters.values())
    names = [im.name for im in list_images(project)]
    wanted = list(images) if images is not None else names
    selected = list(labels) if labels is not None else list(project.points)
    report = MatchReport()
    started = time.perf_counter()
    logger.info(
        "matching, %s mode: %d point(s), %d image(s) searched, method %s, policy %s",
        mode, len(selected), len(wanted), _method_name(params), policy.mode,
    )  # fmt: skip
    logger.debug("parameters: %s", params)
    logger.debug("policy: %s", policy)
    if mode == "series":
        _match_series(
            project, folder, selected, wanted, params, policy, retry_rejected,
            series_radius, local_radius, references, masters, report,
        )  # fmt: skip
        _log_report(report, started)
        return report
    if orientation is None:
        orientation = load_orientation(project)[0]
    for label in selected:
        point = project.points[label]
        status = predict_point(
            orientation, point, names, project.sources.georeferenced, project.drift
        )
        reference = _reference(point, status, set(names))
        if reference is None:
            report.skipped.append((label, "", "no measurement"))
            logger.info("%s: no measurement, skipped", label)
            continue
        logger.debug("%s: template from %s", label, reference)
        ref_img = _load_gray(str(folder / reference))
        ref_uv = point.observations[reference]
        for name in wanted:
            if name in point.observations:
                continue  # measured by hand or already accepted
            old = point.matches.get(name)
            if old is not None and old.status == "rejected" and not retry_rejected:
                report.skipped.append((label, name, "rejected before"))
                continue
            st = status.get(name)
            if st is None or st.predicted is None:
                report.skipped.append((label, name, "no prediction"))
                continue
            guess = (float(st.predicted[0]), float(st.predicted[1]))
            result = match_point(
                ref_img, ref_uv, _load_gray(str(folder / name)), guess, params
            )
            decision, reason = (
                _decide(result, policy, st) if result.uv is not None else ("failed", "")
            )
            _record(
                report, point, label, name, reference, guess, result,
                decision, reason, st.source or "", _method_name(params),
            )  # fmt: skip
    _log_report(report, started)
    return report


def _log_report(report: MatchReport, started: float) -> None:
    """Log the result of a run: counts, skipped, a warning for the points not found."""
    logger.info("done in %.1f s", time.perf_counter() - started)
    for line in report.summary():
        if line.startswith("drift"):
            logger.debug(line)
        else:
            logger.info(line)
    lost = [o for o in report.outcomes if o.status == "failed"]
    if lost:
        first = lost[0]
        logger.warning(
            "%d match(es) not found, e.g. %s in %s (%s)",
            len(lost), first.label, first.image, first.reason,
        )  # fmt: skip
    pending = report.count("pending")
    if pending:
        logger.info(
            "%d match(es) wait for review (accept with Y, reject with X)", pending
        )


def _series_reference(
    point: Point, members: list[str], pinned: str | None, masters: set[str]
) -> str | None:
    """Reference image of a point in a series: pinned, a master, else the earliest."""
    if pinned is not None and pinned in members and pinned in point.observations:
        return pinned
    for name in members:
        if name in masters and name in point.observations:
            return name
    manual = [
        n
        for n in members
        if n in point.observations
        and not (n in point.matches and point.matches[n].status == "accepted")
    ]
    anywhere = [n for n in members if n in point.observations]
    pool = manual or anywhere
    return pool[0] if pool else None


def _match_series(
    project: Project,
    folder: Path,
    labels: list[str],
    wanted: list[str],
    params: MatchParams,
    policy: AcceptPolicy,
    retry_rejected: bool,
    series_radius: int,
    local_radius: int,
    references: Mapping[str, str] | None,
    masters: set[str],
    report: MatchReport,
) -> None:
    """Series mode of `match_points`."""
    names = [im.name for im in list_images(project)]
    wide = replace(params, search_radius=series_radius)
    local = replace(params, search_radius=local_radius)
    method = "series/" + _method_name(params)
    no_reference: set[tuple[str, str]] = set()
    wanted_set = set(wanted)
    for key, members in group_series(names).items():
        targets = [m for m in members if m in wanted_set]
        logger.info(
            "series %s: %d image(s) to search (%d in the series)",
            key,
            len(targets),
            len(members),
        )
        for index, target in enumerate(targets):
            if index and index % 25 == 0:
                logger.info("series %s: %d of %d images", key, index, len(targets))
            by_ref: dict[str, list[str]] = {}
            pairs: dict[str, list[Pair]] = {}
            for label in labels:
                point = project.points[label]
                ref = _series_reference(
                    point, members, (references or {}).get(label), masters
                )
                if ref is None:
                    if (label, key) not in no_reference:
                        no_reference.add((label, key))
                        logger.info(
                            "%s: not measured in series %s, skipped", label, key
                        )
                        report.skipped.append(
                            (label, "", f"no measurement in series {key}")
                        )
                    continue
                if ref == target:
                    continue
                if target in point.observations:  # a known pair: exact drift sample
                    pairs.setdefault(ref, []).append(
                        (point.observations[ref], point.observations[target])
                    )
                    continue
                old = point.matches.get(target)
                if old is not None and old.status == "rejected" and not retry_rejected:
                    report.skipped.append((label, target, "rejected before"))
                    continue
                by_ref.setdefault(ref, []).append(label)
            for ref, group in by_ref.items():
                ref_img = _load_gray(str(folder / ref))
                tgt_img = _load_gray(str(folder / target))
                first = {}
                for label in group:
                    uv = project.points[label].observations[ref]
                    first[label] = match_point(ref_img, uv, tgt_img, uv, wide)
                    got = first[label]
                    if got.uv is not None and got.peak_ratio >= policy.min_peak_ratio:
                        pairs.setdefault(ref, []).append((uv, got.uv))
                drift = fit_drift(pairs.get(ref, []), policy.max_consensus_px)
                if drift is not None:
                    project.drift.setdefault(target, {})[ref] = drift
                    report.drifts.append((target, ref, drift))
                    logger.debug(
                        "drift %s -> %s: %s from %d of %d points, rms %.2f px",
                        ref, target, drift.kind, drift.n_inliers, drift.n, drift.rms_px,
                    )  # fmt: skip
                else:
                    logger.debug(
                        "%s: no drift, no point matched with peak ratio >= %.2f",
                        target, policy.min_peak_ratio,
                    )  # fmt: skip
                for label in group:
                    point = project.points[label]
                    uv = point.observations[ref]
                    predicted = drift.apply(uv) if drift is not None else None
                    guess = predicted or first[label].uv or uv
                    result = match_point(ref_img, uv, tgt_img, guess, local)
                    status = ImageStatus(
                        predicted=predicted, source="series" if predicted else None
                    )
                    n_drift = drift.n_inliers if drift is not None else 0
                    decision, reason = (
                        _decide(result, policy, status, n_drift)
                        if result.uv is not None
                        else ("failed", "")
                    )
                    _record(
                        report, point, label, target, ref, guess, result,
                        decision, reason, "series" if predicted else "", method,
                    )  # fmt: skip


def _method_name(params: MatchParams) -> str:
    """Preset name of `params`, or its main choices."""
    for name, preset in PRESETS.items():
        if replace(params, search_radius=preset.search_radius) == preset:
            return name
    stage = "+refine" if params.refine else ""
    return f"{params.similarity}/{params.preprocess}/{params.subpixel}{stage}"


def params_from_preset(name: str, search_radius: int | None = None) -> MatchParams:
    """Matching parameters of a preset, optionally with another search radius."""
    if name not in PRESETS:
        raise ValueError(f"unknown preset {name!r}; choose from {_PRESET_HELP}")
    preset = PRESETS[name]
    return (
        preset
        if search_radius is None
        else replace(preset, search_radius=search_radius)
    )


__all__ = [
    "PRESETS",
    "AcceptPolicy",
    "Match",
    "MatchOutcome",
    "MatchReport",
    "match_points",
    "params_from_preset",
]
