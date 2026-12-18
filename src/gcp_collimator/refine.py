"""Find measured points in the other images by template matching.

Glue between the project (points, measurements, orientation) and the matching
engine (`gcp_collimator.matching`, which needs the `match` extra). A point
measured by hand in one or more images is searched in the other images starting
from the predicted position; every match is stored in `Point.matches` and is
either accepted into the measurements automatically or left pending for review,
as the `AcceptPolicy` says. See `plans/PLAN_MATCHING.md`.
"""

from __future__ import annotations

import functools
import logging
import math
import statistics
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, fields, replace
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from .api import list_images, load_orientation
from .block import WARPS, match_block_point
from .matching import (
    DEFAULT_PARAMS,
    ROBUST_PARAMS,
    MatchParams,
    MatchResult,
    match_point,
)
from .orientation import Orientation
from .predict import ImageStatus, locate_point, predict_point
from .project import Drift, Match, Point, Project
from .series import (
    Pair,
    coregister,
    feature_drift,
    fit_drift,
    group_series,
    leave_one_out,
    offset_from_others,
    offset_from_transform,
)

logger = logging.getLogger(__name__)

PRESETS: dict[str, MatchParams] = {
    "zncc": DEFAULT_PARAMS,
    "oc": MatchParams(similarity="oc"),
    "robust": ROBUST_PARAMS,
}
_PRESET_HELP = ", ".join(PRESETS)
_MODES = ("manual", "auto", "advanced")
_CHECKS = ("quality", "geometry", "temporal")
_COMBINE = ("all", "rescue")
_ON_FAIL = ("pending", "rejected")


@dataclass
class AcceptPolicy:
    """What happens to a match.

    Three modes. **manual**: every match stays `pending` until reviewed (the
    criteria are still evaluated and shown as hints). **auto**: simple and fixed:
    the quality criteria (peak ratio, score) and, where something can check the
    position, the geometric ones: in a series, the agreement with the transformation
    of the other points, if the image has at least `geo_min_markers` of them;
    in block mode, the distance from the orientation's prediction. A match passing
    every criterion is `accepted`. **advanced**: choose the checks and how they
    combine, below.

    The checks of an advanced policy (`checks`):
      * `quality`: peak ratio and score reach `min_peak_ratio` / `min_score`.
      * `geometry` (series): the match agrees with the transformation fitted
        without it from the other points of the image (needs `geo_min_markers`
        points in the image, two of the others agreeing with each other).
      * `temporal` (series): the match agrees with the same point in its nearest
        images in time: the offset of the point from where the other points predict
        it (their common motion removed) is compared with the median offset in up to
        `temporal_neighbours` images each side already measured or accepted. A
        point that moves steadily differently from the others agrees; a jump does
        not. Where it is available it takes precedence over `geometry`.
    A geometric check *agrees* within `geo_accept_px` (`temporal_px`), *disagrees*
    beyond `max_consensus_px`, and is neutral in between. A check that cannot be
    made (too few markers, no neighbours) is left out; with none left, quality decides.

    `combine`:
      * `all`: every check must pass: quality reaches its thresholds, and no
        geometric check disagrees. Otherwise the match is `pending` (or `rejected`
        with `on_fail`).
      * `rescue`: as `all`, and a match that fails the quality thresholds is
        still accepted when a geometric check *agrees*, if its peak ratio reaches
        `geo_min_peak_ratio`; and a match that fails quality **and** disagrees
        geometrically is `rejected` instead of left for review. A match that
        passes quality but disagrees geometrically stays for review.

    Attributes:
        mode: `manual`, `auto` or `advanced`.
        checks: Advanced: the checks to apply, some of `quality`, `geometry`,
            `temporal`.
        combine: Advanced: `all` or `rescue`.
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
        max_back_px: Block mode: largest distance [px] between the reference
            point and where the match of the target template falls in the
            reference image (forward-backward check, a strong test for a single
            measurement); 0 disables it and skips the extra matching.
        max_consensus_px: Series: a match farther than this [px] from the position
            the transformation of the other points predicts disagrees with them;
            also the tolerance of the transformation fit. Initial value, not
            calibrated.
        min_drift_points: Series: fewest points the drift must agree with; 1
            accepts a drift estimated from the point itself (no consensus), 2
            or more require the points to agree.
        geo_accept_px: A match this close [px] to the position the other points
            predict agrees with them.
        geo_min_peak_ratio: `rescue`: the lowest peak ratio accepted on the
            strength of the geometry alone.
        geo_min_markers: The fewest points in the image (this one included, two
            of the others agreeing) for the geometry to be used, in `auto` and in
            the `geometry` check. With fewer, the check is skipped. Uncalibrated.
        temporal_neighbours: Neighbours taken on each side.
        temporal_px: Agrees within this distance [px] of its neighbours.
        temporal_min_neighbours: Fewest neighbours for the check to count.
        on_fail: A match failing a criterion: leave it `pending` for review or
            mark it `rejected`.
    """

    mode: str = "manual"
    checks: tuple[str, ...] = ("quality", "geometry")
    combine: str = "all"
    min_peak_ratio: float = 1.3
    min_score: float = 0.0
    max_pred_px: float = 5.0
    max_epipolar_px: float = 5.0
    max_back_px: float = 0.0
    max_consensus_px: float = 3.0
    min_drift_points: int = 1
    geo_accept_px: float = 1.0
    geo_min_peak_ratio: float = 1.1
    geo_min_markers: int = 4
    temporal_neighbours: int = 3
    temporal_px: float = 1.0
    temporal_min_neighbours: int = 2
    on_fail: str = "pending"

    def __post_init__(self) -> None:
        """Validate the choices."""
        if self.mode not in _MODES or self.on_fail not in _ON_FAIL:
            raise ValueError(f"mode must be one of {_MODES}, on_fail one of {_ON_FAIL}")
        if isinstance(self.checks, str):
            self.checks = tuple(c for c in self.checks.replace(",", " ").split() if c)
        self.checks = tuple(self.checks)
        if not self.checks or any(c not in _CHECKS for c in self.checks):
            raise ValueError(f"checks must be some of {_CHECKS}, got {self.checks!r}")
        if self.combine not in _COMBINE:
            raise ValueError(f"combine must be one of {_COMBINE}")

    def plan(self) -> tuple[frozenset[str], str]:
        """The checks that apply and how they combine, whatever the mode.

        `manual` and `auto` use the fixed set of `auto` (quality and geometry, all
        must pass); `advanced` uses `checks` and `combine`.
        """
        if self.mode == "advanced":
            return frozenset(self.checks), self.combine
        return frozenset(("quality", "geometry")), "all"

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
    cancelled: bool = False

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
        if self.cancelled:
            lines.append("cancelled before the end")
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
            "cancelled": self.cancelled,
            "summary": self.summary(),
        }


@functools.lru_cache(maxsize=8)
def _load_gray(path: str) -> np.ndarray:
    """Image as a 2D uint8 array (a few images are kept, large blocks do not fit)."""
    with Image.open(path) as im:
        return np.asarray(im.convert("L"))


@functools.lru_cache(maxsize=8)
def _load_mask(path: str) -> np.ndarray:
    """Mask image as a boolean array: True where it is not black."""
    with Image.open(path) as im:
        return np.asarray(im.convert("L")) > 0


def _mask_for(masks_dir: Path | None, name: str, shape: tuple[int, ...]) -> Any:
    """Mask of image `name` (`masks_dir/<name without extension>.png`), if any."""
    if masks_dir is None:
        return None
    path = (masks_dir / name).with_suffix(".png")
    if not path.is_file():
        return None
    mask = _load_mask(str(path))
    if mask.shape != shape:
        logger.warning("mask %s is %s, the image %s: ignored", path, mask.shape, shape)
        return None
    return mask


class _Run:
    """Progress logging and cancellation of one `match_points` call."""

    def __init__(
        self,
        total: int,
        progress: Callable[[int, int], None] | None,
        cancel: Callable[[], bool] | None,
        report: MatchReport,
    ) -> None:
        self.total, self.done = max(total, 1), 0
        self.progress, self.cancel, self.report = progress, cancel, report
        self._logged = 0

    def stopped(self) -> bool:
        """Whether the caller asked to stop; recorded in the report."""
        if self.cancel is not None and self.cancel():
            self.report.cancelled = True
        return self.report.cancelled

    def step(self, n: int = 1) -> None:
        """Count `n` finished units of work."""
        self.done += n
        if self.progress is not None:
            self.progress(self.done, self.total)
        tenth = 10 * self.done // self.total
        if tenth > self._logged and self.total >= 20:
            self._logged = tenth
            logger.info("matching: %d of %d (%d %%)", self.done, self.total, 10 * tenth)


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
    back_px: float | None = None,
    geo: tuple[float | None, int, int] | None = None,
    temporal: tuple[float | None, int] | None = None,
    guide: str = "the transform of the other points",
) -> tuple[str, str]:
    """Status and reasons (hints) of a successful match, by the policy's checks.

    `n_drift` is the number of points the drift agreed with (series mode),
    `back_px` the distance of the back match from the reference point (block
    mode, if computed). `geo` (series mode) is the check against the transform of
    the other points: the distance [px] from the position it predicts (None if it
    could not be fitted), how many other points agree with it, and how many others
    there are (`series.leave_one_out`). `temporal` is the deviation [px] of the
    match from the same point's offset in its neighbours in time and how many
    neighbours there are. See `AcceptPolicy` for how the checks combine.
    """
    checks, combine = policy.plan()
    quality: list[str] = []  # peak ratio and score: how good the match looks
    hard: list[str] = []  # criteria that always keep a match from being accepted
    if not result.peak_ratio >= policy.min_peak_ratio:
        quality.append(
            f"peak ratio {result.peak_ratio:.2f} below {policy.min_peak_ratio:g}"
        )
    if policy.min_score > 0 and not result.score >= policy.min_score:
        quality.append(f"score {result.score:.2f} below {policy.min_score:g}")
    assert result.uv is not None
    if policy.mode != "advanced":  # block mode: the orientation checks the position
        if status.source in ("triangulated", "world") and status.predicted is not None:
            d = math.dist(result.uv, status.predicted)
            if d > policy.max_pred_px:
                hard.append(
                    f"{d:.1f} px from the prediction (limit {policy.max_pred_px:g})"
                )
        elif status.source == "depth" and status.epipolar:
            d = _polyline_distance(result.uv, status.epipolar)
            if d > policy.max_epipolar_px:
                hard.append(
                    f"{d:.1f} px from the epipolar curve "
                    f"(limit {policy.max_epipolar_px:g})"
                )
        if policy.max_back_px > 0:
            if back_px is None:
                hard.append("back match failed")
            elif back_px > policy.max_back_px:
                hard.append(
                    f"back match {back_px:.1f} px from the reference point "
                    f"(limit {policy.max_back_px:g})"
                )
    hard += [f"flag {f}" for f in result.flags if f in ("ecc_failed", "refine_failed")]

    # the geometric checks (series): the verdict is agree / neutral / disagree, or None
    verdict: str | None = None
    what = ""
    geo_reasons: list[str] = []
    notes: list[str] = []
    n_markers = geo[2] + 1 if geo is not None else 1
    verified = geo is not None and geo[0] is not None and geo[1] >= 2
    if "temporal" in checks or "geometry" in checks:
        dev: float | None = None
        agree_px = policy.geo_accept_px
        if (
            "temporal" in checks
            and temporal is not None
            and temporal[0] is not None
            and temporal[1] >= policy.temporal_min_neighbours
        ):
            dev, agree_px = temporal[0], policy.temporal_px
            what = f"{dev:.1f} px from the same point in its neighbours in time"
        elif "temporal" in checks:
            notes.append(
                "temporal check not available (needs one other marker and "
                f"{policy.temporal_min_neighbours} neighbours in time)"
            )
        if dev is None and "geometry" in checks:
            if n_markers < policy.geo_min_markers:
                notes.append(
                    f"geometry not checked: {n_markers} markers in the image, "
                    f"{policy.geo_min_markers} needed"
                )
            elif verified and geo is not None and geo[0] is not None:
                dev = geo[0]
                what = f"{dev:.1f} px from {guide}"
            elif status.source == "series" and status.predicted is not None:
                # the other points disagree among themselves: the drift of all the
                # points, the point itself included, is the only guide
                d = math.dist(result.uv, status.predicted)
                what = f"{d:.1f} px from the drift of the other points"
                verdict = "disagree" if d > policy.max_consensus_px else "neutral"
                if verdict == "disagree":
                    geo_reasons.append(f"{what} (limit {policy.max_consensus_px:g})")
                if n_drift is not None and n_drift < policy.min_drift_points:
                    verdict = "disagree"
                    geo_reasons.append(
                        f"drift agrees with {n_drift} points, "
                        f"{policy.min_drift_points} required"
                    )
            else:
                notes.append(
                    "geometry not checked: fewer than two of the other points "
                    "agree with each other"
                )
        if dev is not None:
            verdict = (
                "disagree"
                if dev > policy.max_consensus_px
                else "agree"
                if dev <= agree_px
                else "neutral"
            )
            if verdict == "disagree":
                geo_reasons.append(f"{what} (limit {policy.max_consensus_px:g})")

    q: bool | None = (not quality) if "quality" in checks else None
    hints = quality + geo_reasons + hard
    if policy.mode == "manual":
        return "pending", "; ".join(hints)
    if q is None and verdict is None:
        q = not quality  # nothing else can decide: the quality thresholds do
    plain = q is not False and verdict != "disagree" and not hard
    if plain:
        return "accepted", ""
    if combine == "rescue":
        score_ok = policy.min_score <= 0 or result.score >= policy.min_score
        if (
            verdict == "agree"
            and result.peak_ratio >= policy.geo_min_peak_ratio
            and score_ok
            and not hard
        ):
            return "accepted", f"by geometry: {what}"
        if verdict == "disagree" and q is not True:
            return "rejected", "; ".join(hints)
    return policy.on_fail, "; ".join([*hints, *notes])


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
        old = point.matches.get(image)
        if old is not None and old.status == "accepted" and decision != "accepted":
            point.observations.pop(image, None)  # its measurement was that old match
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


def _searched_again(existing: str, measurements: bool, old: Match | None) -> bool:
    """Whether an image that has a measurement is matched again.

    One that comes from an accepted match is, with `existing="all"`; a plain
    measurement (by hand or imported, no accepted match behind it) is, with
    `measurements`.
    """
    if old is not None and old.status == "accepted":
        return existing == "all"
    return measurements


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
    existing: str = "keep",
    measurements: bool = False,
    series_radius: int = 60,
    local_radius: int = 8,
    references: Mapping[str, str] | None = None,
    masters: Iterable[str] | None = None,
    warp: str = "none",
    band_px: float = 4.0,
    masks_dir: Path | str | None = None,
    bank: int = 0,
    transform: str | None = None,
    progress: Callable[[int, int], None] | None = None,
    cancel: Callable[[], bool] | None = None,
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
        retry_rejected: Match again the images where a match was rejected (the
            same as `existing="rejected"`).
        existing: What to do with the matches already in the project. `keep`:
            leave the images that have one (accepted or rejected) alone;
            `rejected`: match the rejected ones again, keep the accepted ones;
            `all`: match again every image that has a match (accepted, pending or
            rejected) and replace it.
        measurements: Also match again where a point has a measurement with no
            accepted match behind it (made by hand or imported). It is replaced
            only when the new match is accepted: otherwise the new match waits
            for review, with its score, and the measurement stays. The reference
            image is never matched.
        series_radius: Series: search radius of the first, wide matching [px].
        local_radius: Series: search radius around the drift prediction [px].
        references: Series: reference image to use for given points.
        masters: Series: master images, i.e. the images to cut the templates
            from, for the points measured in them; for a point measured in
            several epochs of a series this replaces the default, the earliest
            manual measurement. Several masters can be given (one per camera).
        warp: Block mode: resample the template with the homography of a local
            plane before matching: `none`, `facing` (towards the reference
            camera), `bisector` (halfway between the two cameras) or `vertical`
            (needs a georeferenced orientation, else `bisector`). Needs the
            oriented block; recommended for oblique or wide-baseline views.
        band_px: Block mode, a single measurement: the point is searched along
            the epipolar curve, within this many pixels of it.
        masks_dir: Folder of mask images, one per image with the same relative
            path and a `.png` extension (`a/b.jpg` -> `a/b.png`): black pixels
            of a reference image are left out of the template (sky, snow,
            vegetation, things that move).
        transform: Series: where the transformation between the two images comes
            from, to place the small search window and to check the match:
            `features` (the stored image-feature transforms, `estimate_transforms`),
            `markers` (fitted from the points seen in both images) or `off` (none:
            each point is searched alone, in the wide window around its old
            position and then refined around the result, and accepted on its quality
            only, as the policy `quality`; slower to trust, but no wrong point can
            bend the others). None: the project's `transform_source`. An image
            without a feature transform is tracked as `off`.
        bank: Series: template bank. Besides the reference, the templates of
            up to this many other epochs with the point (the nearest in the
            series order) are tried around the same position and the one with the
            highest correlation score is kept (snow / no snow, shadows at another
            time of day). 0: reference only.
        progress: Called as `progress(done, total)` after each point-image pair
            (block) or target image (series).
        cancel: Polled between pairs; when it returns True the run stops and the
            report is flagged `cancelled` (what was matched is kept).

    Returns:
        The report (per point and image: result, status, reason; the drifts).

    Raises:
        ImportError: OpenCV is missing (extra `match`).
    """
    if mode not in ("block", "series"):
        raise ValueError("mode must be 'block' or 'series'")
    if warp not in WARPS:
        raise ValueError(f"warp must be one of {WARPS}")
    folder = project.sources.image_dir
    if folder is None or not folder.is_dir():
        raise ValueError("the project has no image folder")
    policy = policy or AcceptPolicy(mode="auto")
    if existing not in ("keep", "rejected", "all"):
        raise ValueError("existing must be keep, rejected or all")
    if retry_rejected and existing == "keep":
        existing = "rejected"
    masters = set(masters or ()) | set(project.series_masters.values())
    names = [im.name for im in list_images(project)]
    wanted = list(images) if images is not None else names
    selected = list(labels) if labels is not None else list(project.points)
    report = MatchReport()
    masks_path = Path(masks_dir) if masks_dir is not None else None
    started = time.perf_counter()
    logger.info(
        "matching, %s mode: %d point(s), %d image(s) searched, method %s, policy %s",
        mode, len(selected), len(wanted), _method_name(params), policy.mode,
    )  # fmt: skip
    logger.debug("parameters: %s", params)
    logger.debug("policy: %s", policy)
    if (
        mode == "block"
        and policy.mode == "advanced"
        and ({"geometry", "temporal"} & set(policy.checks))
    ):
        raise ValueError(
            "the geometry and temporal checks compare matches with the transformation "
            "and the history of the points, so they are for series mode; in block "
            "mode use auto, manual, or an advanced policy with the quality check only"
        )
    if mode == "series":
        _match_series(
            project, folder, selected, wanted, params, policy, existing, measurements,
            series_radius, local_radius, references, masters, report,
            masks_path, bank, transform or project.transform_source, progress, cancel,
        )  # fmt: skip
        coregister(project, [im.name for im in list_images(project)])
        _log_report(report, started)
        return report
    if orientation is None:
        orientation = load_orientation(project)[0]
    run = _Run(len(selected) * len(wanted), progress, cancel, report)
    up = np.array([0.0, 0.0, 1.0]) if project.sources.georeferenced else None
    for label in selected:
        if run.stopped():
            break
        point = project.points[label]
        status = predict_point(
            orientation,
            point,
            names,
            project.sources.georeferenced,
            project.drift,
            project.transforms,
            project.reference_images(),
        )
        reference = _reference(point, status, set(names))
        if reference is None:
            report.skipped.append((label, "", "no measurement"))
            logger.info("%s: no measurement, skipped", label)
            run.step(len(wanted))
            continue
        logger.debug("%s: template from %s", label, reference)
        ref_img = _load_gray(str(folder / reference))
        ref_uv = point.observations[reference]
        ref_mask = _mask_for(masks_path, reference, ref_img.shape)
        xyz = locate_point(orientation, point, project.sources.georeferenced)[0]
        for name in wanted:
            if run.stopped():
                break
            run.step()
            old = point.matches.get(name)
            redo = name != reference and _searched_again(existing, measurements, old)
            if name in point.observations and not redo:
                continue  # measured by hand, or an accepted match that is kept
            if old is not None and old.status == "rejected" and existing == "keep":
                report.skipped.append((label, name, "rejected before"))
                continue
            st = status.get(name)
            if name in point.observations:  # searched again: predict without its own
                rest = {k: v for k, v in point.observations.items() if k != name}
                st = predict_point(
                    orientation,
                    replace(point, observations=rest),
                    [name],
                    project.sources.georeferenced,
                    project.drift,
                    project.transforms,
                    project.reference_images(),
                ).get(name)
            if st is None or (st.predicted is None and not st.epipolar):
                report.skipped.append((label, name, "no prediction"))
                continue
            guess = st.predicted or (math.nan, math.nan)
            found = match_block_point(
                orientation, ref_img, _load_gray(str(folder / name)),
                reference, name, ref_uv, st, xyz, params, warp, band_px,
                ref_mask, up, back_check=policy.max_back_px > 0,
            )  # fmt: skip
            result = found.result
            decision, reason = (
                _decide(result, policy, st, back_px=found.back_px)
                if result.uv is not None
                else ("failed", "")
            )
            method = _method_name(params) + ("+warp" if found.warped else "")
            _record(
                report, point, label, name, reference, guess, result,
                decision, reason, st.source or "", method,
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


def series_reference(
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


def _bank_members(
    point: Point, members: list[str], target: str, ref: str, size: int
) -> list[str]:
    """Other images of the series with the point, nearest to `target` in the order."""
    if size <= 0:
        return []
    at = members.index(target)
    have = [
        (abs(i - at), m)
        for i, m in enumerate(members)
        if m in point.observations and m not in (ref, target)
    ]
    return [m for _, m in sorted(have)[:size]]


def _match_series(
    project: Project,
    folder: Path,
    labels: list[str],
    wanted: list[str],
    params: MatchParams,
    policy: AcceptPolicy,
    existing: str,
    measurements: bool,
    series_radius: int,
    local_radius: int,
    references: Mapping[str, str] | None,
    masters: set[str],
    report: MatchReport,
    masks_dir: Path | None = None,
    bank: int = 0,
    transform: str = "markers",
    progress: Callable[[int, int], None] | None = None,
    cancel: Callable[[], bool] | None = None,
) -> None:
    """Series mode of `match_points`."""
    # no transformation: nothing to check the geometry with, quality decides
    quality_only = (
        policy
        if policy.mode == "manual"
        else replace(policy, mode="advanced", checks=("quality",), combine="all")
    )
    names = [im.name for im in list_images(project)]
    wide = replace(params, search_radius=series_radius)
    local = replace(params, search_radius=local_radius)
    method = "series/" + _method_name(params)
    no_reference: set[tuple[str, str]] = set()
    wanted_set = set(wanted)
    groups = group_series(names)
    run = _Run(
        sum(m in wanted_set for ms in groups.values() for m in ms),
        progress,
        cancel,
        report,
    )
    for key, members in groups.items():
        targets = [m for m in members if m in wanted_set]
        logger.info(
            "series %s: %d image(s), %d selected",
            key,
            len(targets),
            len(members),
        )
        for index, target in enumerate(targets):
            if run.stopped():
                return
            run.step()
            if index and index % 25 == 0:
                logger.info("series %s: %d of %d images", key, index, len(targets))
            by_ref: dict[str, list[str]] = {}
            pairs: dict[str, list[Pair]] = {}
            known: dict[str, list[Pair]] = {}  # measured in both images
            for label in labels:
                point = project.points[label]
                ref = series_reference(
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
                old = point.matches.get(target)
                redo = _searched_again(existing, measurements, old)
                if target in point.observations and not redo:
                    # a known pair: an exact drift sample (measured, or a kept match)
                    pair = (point.observations[ref], point.observations[target])
                    pairs.setdefault(ref, []).append(pair)
                    known.setdefault(ref, []).append(pair)
                    report.skipped.append((label, target, "already measured"))
                    continue
                if old is not None and old.status == "rejected" and existing == "keep":
                    report.skipped.append((label, target, "rejected before"))
                    continue
                by_ref.setdefault(ref, []).append(label)
            # the other points of the project, already measured in both images (not
            # tracked in this run), take part in the transform and in the checks too:
            # a point tracked alone is judged against the markers that are there
            selected = set(labels)
            for other, point in project.points.items():
                if other in selected or target not in point.observations:
                    continue
                oref = series_reference(
                    point, members, (references or {}).get(other), masters
                )
                if oref is None or oref == target or oref not in point.observations:
                    continue
                pair = (point.observations[oref], point.observations[target])
                pairs.setdefault(oref, []).append(pair)
                known.setdefault(oref, []).append(pair)
            for ref, group in by_ref.items():
                ref_img = _load_gray(str(folder / ref))
                tgt_img = _load_gray(str(folder / target))
                ref_mask = _mask_for(masks_dir, ref, ref_img.shape)
                # where the transformation comes from for this image: the stored
                # feature transforms (no wide pass needed), the markers, or none
                feat = (
                    feature_drift(project, ref, target)
                    if transform == "features"
                    else None
                )
                how = (
                    "features"
                    if feat
                    else ("markers" if transform == "markers" else "off")
                )
                pol = quality_only if how == "off" else policy
                first: dict[str, MatchResult] = {}
                drift: Drift | None = feat
                if how != "features":
                    for label in group:
                        uv = project.points[label].observations[ref]
                        first[label] = match_point(
                            ref_img, uv, tgt_img, uv, wide, ref_mask
                        )
                        got = first[label]
                        if got.uv is not None and got.peak_ratio >= pol.min_peak_ratio:
                            pairs.setdefault(ref, []).append((uv, got.uv))
                if how == "markers":
                    drift = fit_drift(
                        pairs.get(ref, []),
                        pol.max_consensus_px,
                        project.drift_model,
                        project.drift_robust,
                    )
                if drift is not None:
                    project.drift.setdefault(target, {})[ref] = drift
                    report.drifts.append((target, ref, drift))
                    logger.debug(
                        "drift %s -> %s: %s from %d of %d points, rms %.2f px",
                        ref, target, drift.kind, drift.n_inliers, drift.n, drift.rms_px,
                    )  # fmt: skip
                elif how == "markers":
                    logger.debug(
                        "%s: no drift, no point matched with peak ratio >= %.2f",
                        target, pol.min_peak_ratio,
                    )  # fmt: skip
                found = {}
                for label in group:
                    point = project.points[label]
                    uv = point.observations[ref]
                    predicted = drift.apply(uv) if drift is not None else None
                    guess = (
                        predicted or (first[label].uv if label in first else None) or uv
                    )
                    result = match_point(ref_img, uv, tgt_img, guess, local, ref_mask)
                    used = ref
                    for other in _bank_members(point, members, target, ref, bank):
                        other_img = _load_gray(str(folder / other))
                        alt = match_point(
                            other_img, point.observations[other], tgt_img, guess,
                            local, _mask_for(masks_dir, other, other_img.shape),
                        )  # fmt: skip
                        if alt.uv is not None and (
                            result.uv is None or alt.score > result.score
                        ):
                            result, used = alt, other
                    found[label] = (result, used, guess, predicted)
                # every point is checked against the transform of the others, fitted
                # (robustly) from the pairs measured and the matches found in this image
                support_ratio = (
                    pol.geo_min_peak_ratio
                    if pol.mode == "advanced" and pol.combine == "rescue"
                    else pol.min_peak_ratio
                )
                samples = list(known.get(ref, []))
                owners: list[str | None] = [None] * len(samples)
                for label in group:
                    got = found[label][0]
                    if got.uv is None or got.peak_ratio < support_ratio:
                        got = first.get(label, MatchResult())
                        if got.uv is None or got.peak_ratio < support_ratio:
                            continue
                    samples.append((project.points[label].observations[ref], got.uv))
                    owners.append(label)
                checks = (
                    leave_one_out(
                        samples,
                        policy.max_consensus_px,
                        project.drift_model,
                        project.drift_robust,
                    )
                    if how == "markers" and {"geometry", "temporal"} & pol.plan()[0]
                    else [None] * len(samples)
                )
                geo_of = {o: c for o, c in zip(owners, checks, strict=True) if o and c}
                for label in group:
                    point = project.points[label]
                    result, used, guess, predicted = found[label]
                    status = ImageStatus(
                        predicted=predicted, source="series" if predicted else None
                    )
                    n_drift = drift.n_inliers if drift is not None else 0
                    if how == "features" and predicted is not None and result.uv:
                        # the transform comes from hundreds of features, not from the
                        # markers: the marker-count rule does not apply
                        d = math.dist(result.uv, predicted)
                        geo = (d, n_drift, max(len(samples) - 1, pol.geo_min_markers))
                        offset = (
                            result.uv[0] - predicted[0],
                            result.uv[1] - predicted[1],
                        )
                        neighbour = functools.partial(
                            offset_from_transform, project, label, ref
                        )
                    else:
                        check = geo_of.get(label)
                        geo = (
                            None
                            if check is None
                            else (check.distance, check.support, len(samples) - 1)
                        )
                        offset = check.offset if check is not None else None
                        neighbour = functools.partial(
                            offset_from_others, project, label, ref
                        )
                    temporal = (
                        _temporal_deviation(members, target, offset, neighbour, pol)
                        if geo is not None and "temporal" in pol.plan()[0]
                        else None
                    )
                    decision, reason = (
                        _decide(
                            result,
                            pol,
                            status,
                            n_drift,
                            geo=geo,
                            temporal=temporal,
                            guide="the image-feature transform"
                            if how == "features"
                            else "the transform of the other points",
                        )
                        if result.uv is not None
                        else ("failed", "")
                    )
                    _record(
                        report, point, label, target, used, guess, result,
                        decision, reason, "series" if predicted else "", method,
                    )  # fmt: skip


def _temporal_deviation(
    members: list[str],
    target: str,
    offset: tuple[float, float] | None,
    neighbour_offset: Callable[[str], tuple[float, float] | None],
    policy: AcceptPolicy,
) -> tuple[float | None, int]:
    """Deviation [px] of a match from the point's own offset in nearby images in time.

    `offset` is the match minus the position the transformation predicts (the common
    motion removed); `neighbour_offset(image)` gives the same figure for the point in
    another image. It is compared with the median of the same offset in up to
    `policy.temporal_neighbours` images before and after `target` (in the order of
    the series, which is the time order) where the point and another one are
    measured. Returns the deviation (None with too few neighbours) and the number of
    neighbours.
    """
    if offset is None:
        return None, 0
    t = members.index(target)
    found: list[tuple[float, float]] = []
    for step in (-1, 1):
        k, taken = t + step, 0
        while 0 <= k < len(members) and taken < policy.temporal_neighbours:
            o = neighbour_offset(members[k])
            if o is not None:
                found.append(o)
                taken += 1
            k += step
    if len(found) < policy.temporal_min_neighbours:
        return None, len(found)
    mx = statistics.median(o[0] for o in found)
    my = statistics.median(o[1] for o in found)
    return math.hypot(offset[0] - mx, offset[1] - my), len(found)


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
