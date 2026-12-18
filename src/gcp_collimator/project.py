"""Project data model, JSON persistence and CSV import/export."""

from __future__ import annotations

import csv
import io
import json
import math
import os
import re
import shutil
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field, fields, replace
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

FORMAT_VERSION = 2
FORMAT_NAME = "gcp-collimator project"
# Positions and scores are stored to this many decimals (0.0001 px).
_DECIMALS = 4

# The model of the motion between two images of a series (`series.fit_drift`):
# `auto` picks one from the number of markers.
DRIFT_MODELS = ("auto", "translation", "similarity", "homography")
# Where the transformation of each image comes from (`Project.transform_source`).
TRANSFORM_SOURCES = ("off", "features", "markers")
# Image features: detectors, models and robust estimators (`features.py`).
FEATURE_METHODS = ("sift", "orb")  # OpenCV 5 has no AKAZE in the standard build
FEATURE_MODELS = ("homography", "similarity", "translation")
FEATURE_ROBUST = ("magsac", "ransac", "lmeds")
# How the model is made robust to wrong markers (`series.fit_drift`).
DRIFT_ROBUST = ("exhaustive", "ransac", "lmeds", "magsac", "least_squares")


def series_key(name: str) -> str | None:
    """First folder of an image name (`p2/x.jpg` -> `p2`); None at the top level."""
    head, sep, _ = name.partition("/")
    return head if sep else None


class ProjectVersionError(ValueError):
    """The project was written by a newer gcp-collimator than the one running."""


def app_version() -> str:
    """Version of the installed gcp-collimator ("0" when it is not installed)."""
    try:
        return version("gcp-collimator")
    except PackageNotFoundError:
        return "0"


def _release(text: str) -> tuple[int, ...]:
    """The first three numbers of a version ("0.2.0.dev1" -> (0, 2, 0))."""
    return tuple(int(n) for n in re.findall(r"\d+", text.split("+")[0])[:3])


def check_app_version(data: dict[str, Any], source: str = "this project") -> None:
    """Refuse a project written by a newer gcp-collimator than the running one.

    An older version does not know the newer fields (masters, matches, ...) and
    would drop them when it saves the project. Projects without `app_version`
    (older files) are accepted.

    Raises:
        ProjectVersionError: The project is from a newer version.
    """
    written = data.get("app_version")
    if written and _release(str(written)) > _release(app_version()):
        raise ProjectVersionError(
            f"{source} was written by gcp-collimator {written}, newer than the "
            f"{app_version()} you are running. Opening it here could lose the "
            "newer settings when it is saved: update gcp-collimator to open it."
        )


PIXEL_CONVENTION = (
    "colmap: origin at the top-left corner of the top-left pixel, pixel centres at +0.5"
)

_LABEL_KEYS = ("label", "marker_label", "marker_name", "marker", "name", "id")
_IMAGE_KEYS = ("image_name", "image_label", "image", "photo", "camera")


MATCH_STATUSES = ("pending", "accepted", "rejected")


@dataclass
class Match:
    """A point found in an image by template matching, with its provenance.

    `observations` holds the manual and the *accepted* measurements only, so
    triangulation, statistics and exports never see a pending or rejected match.
    An accepted match is in both places; a pending one only here, awaiting review.
    """

    uv: tuple[float, float]
    status: str = "pending"
    score: float = float("nan")
    peak_ratio: float = float("nan")
    snr: float = float("nan")
    reference: str = ""  # image the template was cut from
    method: str = ""
    flags: list[str] = field(default_factory=list)
    reason: str = ""  # why it was not accepted automatically ("" if it was)


@dataclass
class FeatureSettings:
    """Estimating the transformation from image features (`features.py`).

    Attributes:
        method: Detector and descriptor: `sift` (robust to light and haze, slower),
            or `orb` (faster, binary descriptors, weaker).
        work_width: Width [px] the images are reduced to for detection; the result
            is in full-resolution pixels.
        max_features: Most keypoints kept per image.
        ratio: Lowe's ratio test of the descriptor matching.
        max_shift_px: Farthest [px, full resolution] a feature may be from its place in
            the master to be matched: the camera is fixed, so a true match is near and
            all the farther candidates are wrong. 0: no limit.
        clahe: Local contrast equalisation before detection (haze).
        model: `homography`, `similarity` or `translation`.
        robust: `magsac`, `ransac` or `lmeds` (OpenCV).
        tolerance_px: Largest distance [px, full resolution] of an inlier.
        min_inliers: Fewest inliers for a transform to be kept.
        min_coverage: Smallest share of the image covered by the inliers (convex
            hull) before the transform is flagged as concentrated.
        debug_every: Write a figure of the matches for every N-th image; 0: none.
    """

    method: str = "sift"
    work_width: int = 2400
    max_features: int = 6000
    ratio: float = 0.9
    max_shift_px: float = 150.0
    clahe: bool = True
    model: str = "homography"
    robust: str = "magsac"
    tolerance_px: float = 3.0
    min_inliers: int = 15
    min_coverage: float = 0.25
    debug_every: int = 0

    def __post_init__(self) -> None:
        """Validate the choices."""
        if self.method not in FEATURE_METHODS:
            raise ValueError(f"method must be one of {FEATURE_METHODS}")
        if self.model not in FEATURE_MODELS:
            raise ValueError(f"model must be one of {FEATURE_MODELS}")
        if self.robust not in FEATURE_ROBUST:
            raise ValueError(f"robust must be one of {FEATURE_ROBUST}")
        if self.max_shift_px < 0:
            raise ValueError("max_shift_px must be 0 or more")


@dataclass
class Drift:
    """Image motion between two images of a fixed camera (series mode).

    A 3x3 matrix in COLMAP pixel coordinates, estimated from the points seen in
    both images (`series.fit_drift`). It maps the first image of the pairs to the
    second: reference -> target for the tracking drift, image -> master for a
    coregistration transform (`Project.transforms`).

    Attributes:
        kind: `translation`, `similarity` or `homography`.
        matrix: The 3x3 matrix, row-major.
        n: Number of point pairs the fit used.
        n_inliers: Pairs agreeing with the model.
        rms_px: Root mean square residual of the inliers [px].
        robust: The robust method used (`DRIFT_ROBUST`); empty if not known.
        loo_rms_px: Leave-one-out RMS of the inliers [px]: each is predicted by the
            model fitted without it. None when the inliers are no more than the
            model needs.
        warnings: `minimal` (no spare marker to check the fit) or
            `outlier_by_prior` (the fixed-camera prior chose between equal fits);
            from image features: `concentrated` (the inliers cover little of the
            image).
        source: `markers` or `features`; empty if not known.
        method: Feature method (`sift`, ...); empty for markers.
        coverage: Share of the image covered by the inliers; None for markers.
    """

    kind: str
    matrix: list[float]
    n: int = 0
    n_inliers: int = 0
    rms_px: float = 0.0
    robust: str = ""
    loo_rms_px: float | None = None
    warnings: list[str] = field(default_factory=list)
    source: str = ""
    method: str = ""
    coverage: float | None = None

    def apply(self, uv: tuple[float, float]) -> tuple[float, float]:
        """Position in the target image of the pixel `uv` of the reference."""
        m = self.matrix
        w = m[6] * uv[0] + m[7] * uv[1] + m[8]
        return (
            (m[0] * uv[0] + m[1] * uv[1] + m[2]) / w,
            (m[3] * uv[0] + m[4] * uv[1] + m[5]) / w,
        )


@dataclass
class Point:
    """A measured point: optional world coordinates and image observations.

    `check` marks a check point: held out of any adjustment and only used to
    measure accuracy. The default, a control point, constrains the adjustment.
    """

    label: str
    world: list[float] | None = None
    observations: dict[str, tuple[float, float]] = field(default_factory=dict)
    check: bool = False
    matches: dict[str, Match] = field(default_factory=dict)
    # images where the measurement is a hand correction of a match (`source:
    # "corrected"` in the file): it has no score, and tracking does not redo it
    corrected: set[str] = field(default_factory=set)


@dataclass
class Sources:
    """Where the session's inputs live, so a project can be resumed alone.

    Paths are absolute in memory. On disk they are relative to the project
    file when the data is within two folders up (so project + data can be
    moved together), absolute otherwise.
    """

    image_dir: Path | None = None
    reconstruction: Path | None = None
    georeferenced: bool = False


@dataclass
class Project:
    """All points of a collimation session."""

    points: dict[str, Point] = field(default_factory=dict)
    sources: Sources = field(default_factory=Sources)
    crs: str | None = None  # WKT, "EPSG:xxxx" or PROJ string of the world coordinates
    # series mode: image motion by target image, then reference image
    drift: dict[str, dict[str, Drift]] = field(default_factory=dict)
    # series mode: master image of each series (its first folder), the image the
    # templates are cut from; default: the earliest measured image of the point
    series_masters: dict[str, str] = field(default_factory=dict)
    # Whether this is a series project (shows the series panel). None: decided
    # from the folders (a series exists) until set explicitly.
    series_mode: bool | None = None
    # series mode: the model fitted to the motion between the images (`DRIFT_MODELS`)
    drift_model: str = "auto"
    # series mode: how the fit resists wrong markers (`DRIFT_ROBUST`)
    drift_robust: str = "exhaustive"
    # series mode: residual [px] up to which a marker agrees with the transform
    drift_tolerance_px: float = 3.0
    # where the transformation of each image comes from (`TRANSFORM_SOURCES`): the
    # markers (refitted on every save), image features (an explicit job), or nowhere
    transform_source: str = "off"
    features: FeatureSettings = field(default_factory=FeatureSettings)
    # series mode: stable-area mask (white = stable) of the master of each series
    series_masks: dict[str, Path] = field(default_factory=dict)
    # series mode: what the image-feature transforms of a series were estimated with
    # (`features.estimation_signature`); a different one now means they are stale
    feature_signature: dict[str, str] = field(default_factory=dict)
    # image quality (`quality.py`): the statistics of each measured image; the score
    # is computed from them against the other images of the series, so it is not stored
    quality: dict[str, dict[str, float]] = field(default_factory=dict)
    quality_reject_below: float = -1.5  # a score below it makes a reject candidate
    # series mode: coregistration transform of each image, image -> master of its
    # series (`series.coregister`), fitted from the manual and accepted measurements
    transforms: dict[str, Drift] = field(default_factory=dict)
    # series mode: the image the transforms of a series map to, for the series
    # without a chosen master (the first image with a marker)
    transform_reference: dict[str, str] = field(default_factory=dict)
    # images taken out of the project (their files stay in the folder)
    excluded_images: set[str] = field(default_factory=set)

    def reference_images(self) -> dict[str, str]:
        """Image each series' transforms map to: the master, else the first measured."""
        return {**self.transform_reference, **self.series_masters}

    def point(self, label: str) -> Point:
        """Get a point, creating it if missing."""
        return self.points.setdefault(label, Point(label))


_MAX_UP_LEVELS = 2


def _rel(path: Path | None, base: Path) -> str | None:
    """Relative to `base` if the data sits near the project, else absolute."""
    if path is None:
        return None
    rel = Path(os.path.relpath(path, base))
    if rel.parts[: _MAX_UP_LEVELS + 1].count("..") > _MAX_UP_LEVELS:
        return Path(path).as_posix()
    return rel.as_posix()


def _abs(path: str | None, base: Path) -> Path | None:
    return None if path is None else (base / path).resolve()


def _num(value: float) -> float | None:
    """JSON-safe number: NaN and infinity become null."""
    return value if value == value and abs(value) != float("inf") else None


def _match_to_dict(m: Match) -> dict[str, Any]:
    return {
        "x": m.uv[0],
        "y": m.uv[1],
        "status": m.status,
        "score": _num(m.score),
        "peak_ratio": _num(m.peak_ratio),
        "snr": _num(m.snr),
        "reference": m.reference,
        "method": m.method,
        "flags": m.flags,
        "reason": m.reason,
    }


def _match_from_dict(d: dict[str, Any]) -> Match:
    def num(key: str) -> float:
        return float("nan") if d.get(key) is None else float(d[key])

    return Match(
        (d["x"], d["y"]),
        d.get("status", "pending"),
        num("score"),
        num("peak_ratio"),
        num("snr"),
        d.get("reference", ""),
        d.get("method", ""),
        list(d.get("flags", [])),
        d.get("reason", ""),
    )


def exclude_images(project: Project, names: Iterable[str]) -> int:
    """Take images out of the project; their files stay.

    Their measurements, matches, drift samples and series masters go too.
    Returns the number of measurements dropped.
    """
    names = set(names)
    dropped = 0
    for point in project.points.values():
        for name in names:
            if point.observations.pop(name, None) is not None:
                dropped += 1
            point.matches.pop(name, None)
            point.corrected.discard(name)
    for name in names:
        project.drift.pop(name, None)
        project.transforms.pop(name, None)
    for refs in project.drift.values():
        for name in names:
            refs.pop(name, None)
    project.drift = {t: refs for t, refs in project.drift.items() if refs}
    project.series_masters = {
        key: name for key, name in project.series_masters.items() if name not in names
    }
    project.excluded_images |= names  # their image statistics stay: see `scores_for`
    return dropped


def project_subset(project: Project, names: Iterable[str], image_dir: Path) -> Project:
    """A copy of `project` for the images `names` (in `image_dir`), with their markers.

    Points stay, with their world coordinates; the measurements, matches, drift
    samples and series masters of the other images are left out.
    """
    keep = set(names)
    points = {
        label: replace(
            p,
            observations={n: uv for n, uv in p.observations.items() if n in keep},
            matches={n: m for n, m in p.matches.items() if n in keep},
            corrected={n for n in p.corrected if n in keep},
        )
        for label, p in project.points.items()
    }
    masters = {k: v for k, v in project.series_masters.items() if v in keep}
    reference = {k: v for k, v in project.transform_reference.items() if v in keep}
    transforms = {
        n: d
        for n, d in project.transforms.items()
        if n in keep
        and (masters.get(series_key(n)) or reference.get(series_key(n))) is not None
    }
    drift = {
        target: {ref: d for ref, d in refs.items() if ref in keep}
        for target, refs in project.drift.items()
        if target in keep
    }
    return replace(
        project,
        points=points,
        sources=replace(project.sources, image_dir=image_dir),
        drift={t: r for t, r in drift.items() if r},
        series_masters=masters,
        transforms=transforms,
        transform_reference=reference,
        excluded_images=set(),
    )


def set_match_status(point: Point, image: str, status: str) -> None:
    """Accept, reject or put back to pending the match of `point` in `image`.

    Accepting adds the matched position to the observations; rejecting or
    pending removes it again, if it was the accepted match that put it there (a
    measurement that was there before the match stays; a rejected match is kept
    so that it is not proposed again).
    """
    if status not in MATCH_STATUSES:
        raise ValueError(f"status must be one of {MATCH_STATUSES}")
    match = point.matches.get(image)
    if match is None:
        raise KeyError(f"no match of {point.label} in {image}")
    was = match.status
    match.status = status
    if status == "accepted":
        point.observations[image] = match.uv
    elif was == "accepted":
        point.observations.pop(image, None)


def _r(value: float) -> float | None:
    """A stored coordinate or score: rounded, and null for NaN."""
    v = _num(value)
    return None if v is None else round(v, _DECIMALS)


def _match_fields(m: Match) -> dict[str, Any]:
    """Quality and provenance of a match; what is empty or unknown is left out."""
    out: dict[str, Any] = {}
    for key, value in (
        ("score", m.score),
        ("peak_ratio", m.peak_ratio),
        ("snr", m.snr),
    ):
        if _num(value) is not None:
            out[key] = _r(value)
    if m.reference:
        out["reference"] = m.reference
    if m.method:
        out["method"] = m.method
    if m.flags:
        out["flags"] = list(m.flags)
    if m.reason:
        out["reason"] = m.reason
    return out


def _measurement_to_dict(p: Point, name: str) -> dict[str, Any]:
    x, y = p.observations[name]
    out: dict[str, Any] = {"x": _r(x), "y": _r(y)}
    m = p.matches.get(name)
    if name in p.corrected:
        out["source"] = "corrected"
    elif m is not None and m.status == "accepted" and m.uv == (x, y):
        out["source"] = "match"
        out.update(_match_fields(m))
    else:
        out["source"] = "manual"
    return out


def _point_to_dict(p: Point) -> dict[str, Any]:
    measurements = {n: _measurement_to_dict(p, n) for n in p.observations}
    # an accepted match is a measurement already; every other match is a candidate
    candidates = {
        n: {"x": _r(m.uv[0]), "y": _r(m.uv[1]), "status": m.status, **_match_fields(m)}
        for n, m in p.matches.items()
        if measurements.get(n, {}).get("source") != "match"
    }
    return {
        "world": None if p.world is None else list(p.world),
        "type": "check" if p.check else "control",
        "measurements": measurements,
        "candidates": candidates,
    }


def _transform_to_dict(d: Drift) -> dict[str, Any]:
    m = d.matrix
    return {
        "model": d.kind,
        "matrix": [m[0:3], m[3:6], m[6:9]],
        "robust": d.robust,
        "n": d.n,
        "n_inliers": d.n_inliers,
        "rms_px": _num(d.rms_px),
        "loo_rms_px": None if d.loo_rms_px is None else _num(d.loo_rms_px),
        "warnings": list(d.warnings),
        "source": d.source,
        "method": d.method,
        "coverage": None if d.coverage is None else round(d.coverage, 4),
    }


def _transform_from_dict(d: dict[str, Any]) -> Drift:
    rms = d.get("rms_px")
    return Drift(
        d["model"],
        [float(v) for row in d["matrix"] for v in row],
        int(d.get("n", 0)),
        int(d.get("n_inliers", 0)),
        math.nan if rms is None else float(rms),
        d.get("robust", ""),
        d.get("loo_rms_px"),
        list(d.get("warnings", [])),
        d.get("source", ""),
        d.get("method", ""),
        d.get("coverage"),
    )


def project_to_dict(project: Project, base: Path | str = ".") -> dict[str, Any]:
    """Serialise a project (format 2); source paths are written relative to `base`.

    The tracking drifts (`Project.drift`) are not written: they only guide a
    matching run. See plans/PLAN_COREGISTRATION.md section 7.
    """
    base = Path(base).resolve()
    src = project.sources
    keys = sorted(
        set(project.series_masters)
        | set(project.series_masks)
        | set(project.transform_reference)
        | {k for n in project.transforms if (k := series_key(n)) is not None}
        | {k for n in project.quality if (k := series_key(n)) is not None}
    )
    series: dict[str, Any] = {}
    for key in keys:
        entry: dict[str, Any] = {
            "master": project.series_masters.get(key),
            # the image the transforms map to when no master is chosen
            "reference": project.transform_reference.get(key),
            "mask": _rel(project.series_masks.get(key), base),
            # what the image-feature transforms were estimated with (null: none)
            "estimated_with": project.feature_signature.get(key),
        }
        entry["transforms"] = {
            n: _transform_to_dict(d)
            for n, d in sorted(project.transforms.items())
            if series_key(n) == key
        }
        entry["quality"] = {
            n: {k: round(v, 4) for k, v in m.items()}
            for n, m in sorted(project.quality.items())
            if series_key(n) == key
        }
        series[key] = entry
    return {
        "format": FORMAT_NAME,
        "version": FORMAT_VERSION,
        "app_version": app_version(),
        "pixel_convention": PIXEL_CONVENTION,
        "sources": {
            "image_dir": _rel(src.image_dir, base),
            "reconstruction": _rel(src.reconstruction, base),
            "georeferenced": src.georeferenced,
        },
        "crs": project.crs or None,
        "settings": {
            "series_mode": project.series_mode,  # null: decided from the folders
            "quality": {"reject_below": project.quality_reject_below},
            "transformation": {
                "source": project.transform_source,
                "features": asdict(project.features),
                "markers": {
                    "model": project.drift_model,
                    "robust": project.drift_robust,
                    "tolerance_px": project.drift_tolerance_px,
                },
            },
        },
        "excluded_images": sorted(project.excluded_images),
        "points": {p.label: _point_to_dict(p) for p in project.points.values()},
        "series": series,
    }


def _load_points_v1(project: Project, data: dict[str, Any]) -> None:
    for label, p in data.get("points", {}).items():
        project.points[label] = Point(
            label,
            p.get("world"),
            {n: (o["x"], o["y"]) for n, o in p.get("observations", {}).items()},
            bool(p.get("check", False)),
            {n: _match_from_dict(m) for n, m in p.get("matches", {}).items()},
        )


def _load_points_v2(project: Project, data: dict[str, Any], base: Path) -> None:
    for label, p in data.get("points", {}).items():
        point = Point(label, p.get("world"), check=p.get("type") == "check")
        for name, m in p.get("measurements", {}).items():
            point.observations[name] = (m["x"], m["y"])
            if m.get("source") == "corrected":
                point.corrected.add(name)
            elif m.get("source") == "match":
                point.matches[name] = _match_from_dict({**m, "status": "accepted"})
        for name, m in p.get("candidates", {}).items():
            point.matches[name] = _match_from_dict(m)
        project.points[label] = point
    settings = data.get("settings", {})
    mode = settings.get("series_mode")
    project.series_mode = None if mode is None else bool(mode)
    project.quality_reject_below = float(
        (settings.get("quality") or {}).get("reject_below", -1.5)
    )
    t = settings.get("transformation")
    if t is None:
        # a file from before the transformation settings: what it did, from the markers
        t = {
            "source": "markers",
            "markers": {
                "model": settings.get("coregistration_model", "auto"),
                "robust": settings.get("coregistration_robust", "exhaustive"),
                "tolerance_px": settings.get("coregistration_tolerance_px", 3.0),
            },
        }
    source = t.get("source", "off")
    project.transform_source = source if source in TRANSFORM_SOURCES else "off"
    known = {f.name for f in fields(FeatureSettings)}
    try:
        project.features = FeatureSettings(
            **{k: v for k, v in t.get("features", {}).items() if k in known}
        )
    except ValueError:
        project.features = FeatureSettings()
    markers = t.get("markers", {})
    model = markers.get("model", "auto")
    project.drift_model = model if model in DRIFT_MODELS else "auto"
    robust = markers.get("robust", "exhaustive")
    project.drift_robust = robust if robust in DRIFT_ROBUST else "exhaustive"
    project.drift_tolerance_px = float(markers.get("tolerance_px", 3.0))
    for key, entry in data.get("series", {}).items():
        if entry.get("mask"):
            project.series_masks[key] = _abs(entry["mask"], base)  # type: ignore[assignment]
        if entry.get("estimated_with"):
            project.feature_signature[key] = entry["estimated_with"]
        if entry.get("master"):
            project.series_masters[key] = entry["master"]
        if entry.get("reference"):
            project.transform_reference[key] = entry["reference"]
        for name, t in entry.get("transforms", {}).items():
            project.transforms[name] = _transform_from_dict(t)
        for name, m in (entry.get("quality") or {}).items():
            project.quality[name] = {k: float(v) for k, v in m.items()}


def project_from_dict(data: dict[str, Any], base: Path | str = ".") -> Project:
    """Inverse of `project_to_dict`; reads format 1 as well as 2."""
    version = data.get("version", 1)
    if version > FORMAT_VERSION:
        raise ValueError(f"unsupported project version {version}")
    base = Path(base).resolve()
    src = data.get("sources", {})
    project = Project(
        crs=data.get("crs"),
        sources=Sources(
            _abs(src.get("image_dir"), base),
            _abs(src.get("reconstruction"), base),
            bool(src.get("georeferenced", False)),
        ),
    )
    project.excluded_images = set(data.get("excluded_images", []))
    if version >= 2:
        _load_points_v2(project, data, base)
        return project
    # format 1: the settings were at the top level; the tracking drifts are dropped
    project.series_masters = dict(data.get("series_masters", {}))
    mode = data.get("series_mode")
    project.series_mode = None if mode is None else bool(mode)
    model = data.get("drift_model", "auto")
    project.drift_model = model if model in DRIFT_MODELS else "auto"
    project.transform_source = "markers"  # what files of this format did
    _load_points_v1(project, data)
    return project


def _inline(v: Any) -> bool:
    """Whether a value is written on one line: no non-empty dict below a record."""
    if isinstance(v, dict):
        return all(not isinstance(x, dict) or not x for x in v.values())
    return True


def dump_json(v: Any, level: int = 0) -> str:
    """JSON with one line per record: a dict that holds no dict is not split."""
    pad = "  " * level
    if isinstance(v, dict) and v and not _inline(v):
        rows = [
            f"{pad}  {json.dumps(k)}: {dump_json(x, level + 1)}" for k, x in v.items()
        ]
        return "{\n" + ",\n".join(rows) + f"\n{pad}}}"
    if isinstance(v, list) and v and all(isinstance(x, str) for x in v):
        rows = [f"{pad}  {json.dumps(x)}" for x in v]
        return "[\n" + ",\n".join(rows) + f"\n{pad}]"
    return json.dumps(v)


def save_project(project: Project, path: Path | str) -> None:
    """Write the project as JSON, atomically (temp file + rename)."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(dump_json(project_to_dict(project, path.parent)) + "\n")
    os.replace(tmp, path)


def backup_project(path: Path | str) -> Path:
    """Copy the project to `<name>.json.bak` before a session starts editing it.

    Autosave rewrites the file on every edit; the backup keeps the state at
    the start of the session.
    """
    path = Path(path)
    backup = path.with_suffix(path.suffix + ".bak")
    shutil.copy2(path, backup)
    return backup


def load_project(path: Path | str) -> Project:
    """Read a project JSON file."""
    path = Path(path)
    data = json.loads(path.read_text())
    check_app_version(data, str(path))
    return project_from_dict(data, path.parent)


def _parse_table(text: str) -> list[dict[str, str]]:
    """Parse CSV text with `,`, `;` or tab delimiter; keys lower-cased."""
    text = text.lstrip("\ufeff")
    if not text.strip():
        return []
    try:
        dialect = csv.Sniffer().sniff(text.splitlines()[0], delimiters=",;\t")
    except csv.Error:
        raise ValueError("not a CSV table (no , ; or tab separated header)") from None
    rows = csv.DictReader(io.StringIO(text), dialect=dialect)
    return [
        {k.strip().lower(): (v or "").strip() for k, v in r.items() if k} for r in rows
    ]


def _pick(row: dict[str, str], keys: Iterable[str], source: str) -> str:
    """Value of the first key of `keys` present in the row."""
    for key in keys:
        if key in row:
            return row[key]
    raise KeyError(f"{source}: none of the columns {list(keys)} found")


def parse_world_csv(text: str, source: str = "world CSV") -> dict[str, list[float]]:
    """Parse world coordinates: a label column plus `X`, `Y`, `Z`.

    Column names are case-insensitive; extra columns are ignored.
    """
    return {
        _pick(r, _LABEL_KEYS, source): [float(r["x"]), float(r["y"]), float(r["z"])]
        for r in _parse_table(text)
    }


def read_world_csv(path: Path | str) -> dict[str, list[float]]:
    """`parse_world_csv` on a file."""
    return parse_world_csv(Path(path).read_text(encoding="utf-8-sig"), str(path))


def parse_observation_rows(
    text: str, source: str = "observations CSV"
) -> list[tuple[str, str, float, float]]:
    """Parse image observations as `(image, label, x, y)`, without matching.

    Accepted columns: image (`image_name`/`image_label`/...), label
    (`marker_name`/`marker_label`/...), and `x`, `y` or `u`, `v`.
    """
    return [
        (
            _pick(r, _IMAGE_KEYS, source),
            _pick(r, _LABEL_KEYS, source),
            float(r["x"] if "x" in r else r["u"]),
            float(r["y"] if "y" in r else r["v"]),
        )
        for r in _parse_table(text)
    ]


def match_images(
    rows: Iterable[tuple[str, str, float, float]],
    image_names: Iterable[str],
    match_regex: str | None = None,
) -> tuple[list[tuple[str, str, float, float]], list[str]]:
    """Match the image labels of observations to the session's images.

    Matching: exact name, then file stem; with `match_regex`, the first
    capture group of the regex applied to both sides (e.g. `^([^_]+)_` to
    match by camera station when the observations come from another epoch).

    Returns:
        `(observations, unmatched)`: (image_name, label, x, y) tuples and the
        image labels that matched no image.
    """
    names = list(image_names)
    by_name = {n: n for n in names}
    by_stem = {Path(n).stem: n for n in names}
    regex = re.compile(match_regex) if match_regex else None

    def key(s: str) -> str | None:
        m = regex.search(s) if regex else None
        return m.group(1) if m else None

    by_key = {key(n): n for n in names} if regex else {}
    out, unmatched = [], []
    for image, label, x, y in rows:
        name = (
            by_key.get(key(image))
            if regex
            else by_name.get(image) or by_stem.get(Path(image).stem)
        )
        if name is None:
            unmatched.append(image)
        else:
            out.append((name, label, x, y))
    return out, sorted(set(unmatched))


def parse_observations_csv(
    text: str,
    image_names: Iterable[str],
    match_regex: str | None = None,
    source: str = "observations CSV",
) -> tuple[list[tuple[str, str, float, float]], list[str]]:
    """Parse image observations and match them to the session's images.

    See `parse_observation_rows` for the columns and `match_images` for the
    matching rules.
    """
    return match_images(parse_observation_rows(text, source), image_names, match_regex)


def read_observation_rows(path: Path | str) -> list[tuple[str, str, float, float]]:
    """`parse_observation_rows` on a file."""
    text = Path(path).read_text(encoding="utf-8-sig")
    return parse_observation_rows(text, str(path))


def read_observations_csv(
    path: Path | str,
    image_names: Iterable[str],
    match_regex: str | None = None,
) -> tuple[list[tuple[str, str, float, float]], list[str]]:
    """`parse_observations_csv` on a file."""
    text = Path(path).read_text(encoding="utf-8-sig")
    return parse_observations_csv(text, image_names, match_regex, str(path))


def series_markers(project: Project, names: Iterable[str]) -> Project:
    """The project with the measurements of the images `names` only."""
    keep = set(names)
    points = {}
    for p in project.points.values():
        observations = {n: xy for n, xy in p.observations.items() if n in keep}
        if observations or p.world is not None:
            points[p.label] = Point(p.label, p.world, observations, p.check)
    return replace(
        project,
        points=points,
        series_masters={k: v for k, v in project.series_masters.items() if v in keep},
        transforms={n: d for n, d in project.transforms.items() if n in keep},
        transform_reference={
            k: v for k, v in project.transform_reference.items() if v in keep
        },
        drift={},
        excluded_images=set(),
    )


def merge_world(project: Project, world: dict[str, list[float]]) -> int:
    """Set world coordinates (surveyed values always win); returns the count."""
    for label, xyz in world.items():
        project.point(label).world = [float(v) for v in xyz]
    return len(world)


def merge_observations(
    project: Project,
    observations: Iterable[tuple[str, str, float, float]],
    overwrite: bool = False,
) -> tuple[int, int]:
    """Add observations; existing ones are kept unless `overwrite`.

    Returns:
        `(imported, kept)` counts.
    """
    imported = kept = 0
    for name, label, x, y in observations:
        current = project.point(label).observations
        if name in current and not overwrite:
            kept += 1  # never clobber edits saved in the project
            continue
        current[name] = (float(x), float(y))
        imported += 1
    return imported, kept


CSV_STYLES = ("markers", "world")


# Columns of the image coordinate CSV: the first four are the pycolmap_ba layout.
MARKER_COLUMNS = (
    "image_name",
    "marker_name",
    "u",
    "v",
    "X",
    "Y",
    "Z",
    "type",
    "series",
    "source",
    "score",
)
DEFAULT_MARKER_COLUMNS = "image_name,marker_name,u,v"
MARKER_COLUMN_HELP = {
    "image_name": "image file name (with the series folder)",
    "marker_name": "marker label",
    "u": "image x coordinate [px]",
    "v": "image y coordinate [px]",
    "X": "world X coordinate of the marker (empty without)",
    "Y": "world Y coordinate of the marker (empty without)",
    "Z": "world Z coordinate of the marker (empty without)",
    "type": "control or check point",
    "series": "series of the image (first folder of its name)",
    "source": "manual measurement, accepted match, or a match corrected by hand",
    "score": "score of the accepted match (empty if manual)",
}


def parse_marker_columns(text: str | Iterable[str]) -> tuple[str, ...]:
    """Column names of the image coordinate CSV, in order; case does not matter.

    Raises:
        ValueError: No column, or a name that is not in `MARKER_COLUMNS`.
    """
    names = re.split(r"[,;\s]+", text.strip()) if isinstance(text, str) else list(text)
    names = [n for n in names if n]
    known = {c.lower(): c for c in MARKER_COLUMNS}
    unknown = [n for n in names if n.lower() not in known]
    if not names or unknown:
        what = f"unknown column {unknown[0]!r}" if unknown else "no column"
        raise ValueError(f"{what}; use some of: {', '.join(MARKER_COLUMNS)}")
    return tuple(known[n.lower()] for n in names)


def _marker_cell(column: str, name: str, point: Point, uv: tuple[float, float]) -> str:
    """One cell of the image coordinate CSV."""
    match = point.matches.get(name)
    accepted = match is not None and match.status == "accepted"
    if column == "image_name":
        return name
    if column == "marker_name":
        return point.label
    if column in ("u", "v"):
        return f"{uv[0 if column == 'u' else 1]:.3f}"
    if column in ("X", "Y", "Z"):
        # repr: lossless, see the world CSV
        return (
            "" if point.world is None else repr(float(point.world["XYZ".index(column)]))
        )
    if column == "type":
        return "check" if point.check else "control"
    if column == "series":
        return name.partition("/")[0] if "/" in name else ""
    if column == "source":
        return (
            "corrected"
            if name in point.corrected
            else "match"
            if accepted
            else "manual"
        )
    # score: of an accepted match, empty for a manual measurement
    score = match.score if accepted else float("nan")
    return "" if score != score else f"{score:.3f}"


def export_csv(
    project: Project,
    style: str = "markers",
    sort: str = "image",
    columns: str | Iterable[str] = DEFAULT_MARKER_COLUMNS,
) -> str:
    """Export the project as CSV text.

    Args:
        project: The project.
        style: `markers` -> one row per measurement, `image_name,marker_name,u,v`
            (pycolmap_ba `MarkerConstraints.observations`); `world` -> one row
            per point with world coordinates, `marker_name,X,Y,Z` (the
            matching `MarkerConstraints.xyz`; points without them are skipped).
        sort: For `markers`: `image` (rows by image, then marker) or `marker`
            (rows by marker, then image).
        columns: For `markers`: the columns, in order, from `MARKER_COLUMNS`
            (a list or a comma separated text); independent of the sort. The
            default is the pycolmap_ba layout; without `image_name`,
            `marker_name`, `u` and `v` the file cannot be read back.
    """
    if style not in CSV_STYLES:
        raise ValueError(f"unknown CSV style {style!r}, use one of {CSV_STYLES}")
    if sort not in ("image", "marker"):
        raise ValueError("sort must be image or marker")
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    if style == "world":
        writer.writerow(("marker_name", "X", "Y", "Z"))
        for point in project.points.values():
            if point.world is not None:
                # repr: lossless; a fixed number of decimals would lose precision
                # for geographic coordinates (1e-4 deg is ~11 m)
                writer.writerow((point.label, *(repr(float(v)) for v in point.world)))
    else:
        names = parse_marker_columns(columns)
        rows = [
            (name, point, uv)
            for point in project.points.values()
            for name, uv in point.observations.items()
        ]
        # the sort keys are the image and the marker, whatever the columns
        rows.sort(
            key=(lambda r: (r[0], r[1].label))
            if sort == "image"
            else (lambda r: (r[1].label, r[0]))
        )
        writer.writerow(names)
        for name, point, uv in rows:
            writer.writerow([_marker_cell(c, name, point, uv) for c in names])
    return buf.getvalue()
