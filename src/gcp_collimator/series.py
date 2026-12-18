"""Series of a fixed camera: grouping of the images and drift between epochs.

A series is the set of images of one camera taken at different times; they are
told apart by the first folder of the image name (`p2/...`, `p3/...`); images at
the top level belong to no series. The camera does not move much, so a point is
found in another epoch near its old position, shifted by a drift common to the
points: estimated here from the point pairs (`fit_drift`). See plans/PLAN_MATCHING.md.
"""

from __future__ import annotations

import itertools
import logging
import math
from collections.abc import Iterable, Sequence
from dataclasses import replace
from functools import lru_cache
from typing import NamedTuple

import numpy as np

from .matching._cv import require_cv2
from .project import DRIFT_MODELS, DRIFT_ROBUST, Drift, Project, series_key

# A drift larger than this change of scale or rotation is not a fixed camera
# drifting: the model is rejected for a simpler one.
_MAX_SCALE_CHANGE = 0.1
_MAX_ROTATION_DEG = 10.0
Pair = tuple[tuple[float, float], tuple[float, float]]  # reference uv, target uv
logger = logging.getLogger(__name__)


def group_series(names: Iterable[str]) -> dict[str, list[str]]:
    """Images by series, each sorted by name (the timestamp, normally).

    Series with a single image are left out: there is nothing to compare.
    """
    groups: dict[str, list[str]] = {}
    for name in sorted(names):
        key = series_key(name)
        if key is not None:
            groups.setdefault(key, []).append(name)
    return {k: v for k, v in groups.items() if len(v) > 1}


# Points needed by each model to be fitted exactly (the minimal sample).
_MIN_POINTS = {"translation": 1, "similarity": 2, "homography": 4}
_MAX_HYPOTHESES = 500
# Hypotheses whose cost differs by less than this are told apart by the prior.
_TIE = 0.01
# A richer model must lower the rms by this much [px], not by rounding noise.
_MIN_RMS_GAIN = 0.01
# Only the ranking of `_motion_beyond_shift` is used, so a nominal size is enough.
_NOMINAL_SIZE = (4000.0, 3000.0)


def _project(matrix: np.ndarray, pts: np.ndarray) -> np.ndarray:
    homog = np.c_[pts, np.ones(len(pts))] @ matrix.T
    return homog[:, :2] / homog[:, 2:3]


def _residuals(matrix: np.ndarray, src: np.ndarray, dst: np.ndarray) -> np.ndarray:
    return np.linalg.norm(_project(matrix, src) - dst, axis=1)


def _normalizer(pts: np.ndarray) -> np.ndarray:
    """Similarity moving `pts` to a zero centroid and mean distance sqrt(2)."""
    c = pts.mean(axis=0)
    d = np.linalg.norm(pts - c, axis=1).mean()
    s = math.sqrt(2.0) / d if d > 0 else 1.0
    return np.array([[s, 0.0, -s * c[0]], [0.0, s, -s * c[1]], [0.0, 0.0, 1.0]])


def _ls_fit(kind: str, src: np.ndarray, dst: np.ndarray) -> np.ndarray | None:
    """Least-squares model `kind` taking `src` to `dst`; None if degenerate.

    The similarity is the complex linear fit `w = a z + b`; the homography is the
    normalised DLT (Hartley & Zisserman, *Multiple View Geometry*, 2nd ed., alg.
    4.2; section number from memory).
    """
    n = len(src)
    if kind == "translation":
        t = (dst - src).mean(axis=0)
        return np.array([[1.0, 0.0, t[0]], [0.0, 1.0, t[1]], [0.0, 0.0, 1.0]])
    if kind == "similarity":
        if n < 2:
            return None
        z = src[:, 0] + 1j * src[:, 1]
        w = dst[:, 0] + 1j * dst[:, 1]
        zc, wc = z - z.mean(), w - w.mean()
        den = float(np.sum(np.abs(zc) ** 2))
        if den < 1e-12:
            return None
        a = np.sum(np.conj(zc) * wc) / den
        b = w.mean() - a * z.mean()
        return np.array(
            [[a.real, -a.imag, b.real], [a.imag, a.real, b.imag], [0.0, 0.0, 1.0]]
        )
    if n < 4:
        return None
    t1, t2 = _normalizer(src), _normalizer(dst)
    x, u = _project(t1, src), _project(t2, dst)
    rows = []
    for (px, py), (qx, qy) in zip(x, u, strict=True):
        rows.append([-px, -py, -1, 0, 0, 0, qx * px, qx * py, qx])
        rows.append([0, 0, 0, -px, -py, -1, qy * px, qy * py, qy])
    h = np.linalg.svd(np.array(rows))[2][-1].reshape(3, 3)
    h = np.linalg.inv(t2) @ h @ t1
    if not np.all(np.isfinite(h)) or abs(h[2, 2]) < 1e-12:
        return None
    return h / h[2, 2]


def _motion_beyond_shift(matrix: np.ndarray) -> float:
    """Largest motion [px] of an image corner relative to the centre's motion.

    Zero for a translation. A fixed camera moves little beyond a shift, so among
    models that fit equally well the smaller value is the likelier one.
    """
    w, h = _NOMINAL_SIZE
    pts = np.array([[0, 0], [w, 0], [w, h], [0, h], [w / 2, h / 2]], float)
    move = _project(matrix, pts) - pts
    return float(np.linalg.norm(move[:4] - move[4], axis=1).max())


def _subsets(n: int, k: int) -> list[tuple[int, ...]]:
    """All k-subsets of range(n), or `_MAX_HYPOTHESES` drawn with a fixed seed."""
    if math.comb(n, k) <= _MAX_HYPOTHESES:
        return list(itertools.combinations(range(n), k))
    rng = np.random.default_rng(0)
    return [
        tuple(sorted(rng.choice(n, k, replace=False))) for _ in range(_MAX_HYPOTHESES)
    ]


def _exhaustive(
    kind: str, src: np.ndarray, dst: np.ndarray, tol: float
) -> tuple[np.ndarray, list[str]] | None:
    """Best model of `kind` by trying every minimal subset (deterministic).

    Hypotheses are scored with the MSAC cost, the sum of min(r^2, tol^2) (Torr &
    Zisserman 2000; reference from memory). Among hypotheses of equal cost the one
    that moves the image least beyond a shift wins (`outlier_by_prior` if that
    changes the inliers). The winner is refitted by least squares on its inliers.
    """
    k = _MIN_POINTS[kind]
    if len(src) < k:
        return None
    hyps: list[tuple[float, np.ndarray, np.ndarray]] = []
    for idx in _subsets(len(src), k):
        m = _ls_fit(kind, src[list(idx)], dst[list(idx)])
        if m is None:
            continue
        res = _residuals(m, src, dst)
        hyps.append((float(np.sum(np.minimum(res, tol) ** 2)), m, res))
    if not hyps:
        return None
    best = min(hyps, key=lambda h: h[0])
    band = [h for h in hyps if h[0] <= best[0] * (1 + _TIE) + 1e-9]
    chosen = min(band, key=lambda h: (round(_motion_beyond_shift(h[1]), 3), h[0]))
    warnings = []
    if np.any((chosen[2] <= tol) != (best[2] <= tol)):
        warnings.append("outlier_by_prior")
    cost, matrix, res = chosen
    inl = res <= tol
    if inl.sum() >= k:  # one local-optimisation step (Chum, Matas & Kittler 2003)
        refit = _ls_fit(kind, src[inl], dst[inl])
        if refit is not None:
            res2 = _residuals(refit, src, dst)
            if np.sum(np.minimum(res2, tol) ** 2) <= cost:
                matrix = refit
    return matrix, warnings


def _loo_rms(kind: str, src: np.ndarray, dst: np.ndarray) -> float | None:
    """RMS of predicting each point by the model fitted without it."""
    if len(src) <= _MIN_POINTS[kind]:
        return None
    err = []
    for i in range(len(src)):
        keep = np.arange(len(src)) != i
        m = _ls_fit(kind, src[keep], dst[keep])
        if m is None:
            return None
        err.append(float(np.linalg.norm(_project(m, src[i : i + 1])[0] - dst[i])))
    return float(np.sqrt(np.mean(np.square(err))))


def _as_drift(
    kind: str,
    matrix: np.ndarray,
    pairs: Sequence[Pair],
    tol: float,
    robust: str = "",
    warnings: Sequence[str] = (),
) -> Drift:
    """`Drift` with the inlier statistics and quality figures of `matrix`."""
    src = np.array([p[0] for p in pairs], float)
    dst = np.array([p[1] for p in pairs], float)
    res = _residuals(matrix, src, dst)
    inliers = res <= tol
    rms = float(np.sqrt(np.mean(res[inliers] ** 2))) if inliers.any() else math.nan
    warns = list(warnings)
    if 0 < inliers.sum() <= _MIN_POINTS[kind]:
        warns.append("minimal")
    return Drift(
        kind,
        [float(v) for v in matrix.ravel()],
        len(pairs),
        int(inliers.sum()),
        rms,
        robust,
        _loo_rms(kind, src[inliers], dst[inliers]),
        warns,
    )


def _plausible(matrix: np.ndarray) -> bool:
    scale = math.hypot(matrix[0, 0], matrix[1, 0])
    angle = math.degrees(math.atan2(matrix[1, 0], matrix[0, 0]))
    return abs(scale - 1) <= _MAX_SCALE_CHANGE and abs(angle) <= _MAX_ROTATION_DEG


def _opencv_fit(
    kind: str, src: np.ndarray, dst: np.ndarray, tol: float, robust: str
) -> np.ndarray | None:
    """Similarity or homography by OpenCV `ransac`, `lmeds` or (homography) `magsac`."""
    cv2 = require_cv2()
    if kind == "similarity":
        method = {"ransac": cv2.RANSAC, "lmeds": cv2.LMEDS}[robust]
        m, _ = cv2.estimateAffinePartial2D(
            src.astype(np.float32),
            dst.astype(np.float32),
            method=method,
            ransacReprojThreshold=tol,
        )
        return None if m is None else np.vstack([m, [0.0, 0.0, 1.0]])
    method = {"ransac": cv2.RANSAC, "lmeds": cv2.LMEDS, "magsac": cv2.USAC_MAGSAC}[
        robust
    ]
    h, _ = cv2.findHomography(
        src.astype(np.float32), dst.astype(np.float32), method, tol
    )
    return None if h is None else h / h[2, 2]


def _fit_kind(
    kind: str,
    pairs: Sequence[Pair],
    tol: float,
    robust: str,
    plausible_only: bool = False,
) -> Drift | None:
    """Fit one model `kind` with the robust method; None if not found or absurd.

    With `plausible_only` a similarity with a scale change over 10 % or a rotation
    over 10 degrees, not what a fixed camera does, is refused.
    """
    src = np.array([p[0] for p in pairs], float)
    dst = np.array([p[1] for p in pairs], float)
    warnings: list[str] = []
    matrix: np.ndarray | None
    if robust == "least_squares":
        matrix = _ls_fit(kind, src, dst)
    elif kind == "translation" and robust == "lmeds":
        t = np.median(dst - src, axis=0)
        matrix = np.array([[1.0, 0.0, t[0]], [0.0, 1.0, t[1]], [0.0, 0.0, 1.0]])
    elif kind != "translation" and (
        robust in ("ransac", "lmeds") or (robust == "magsac" and kind == "homography")
    ):
        matrix = _opencv_fit(kind, src, dst, tol, robust)
    else:  # exhaustive, and the methods that have no better choice for this model
        found = _exhaustive(kind, src, dst, tol)
        matrix, warnings = found if found else (None, [])
    if matrix is None or (
        kind == "similarity" and plausible_only and not _plausible(matrix)
    ):
        return None
    drift = _as_drift(kind, matrix, pairs, tol, robust, warnings)
    return drift if kind != "homography" or drift.n_inliers >= 4 else None


def fit_drift(
    pairs: Sequence[Pair],
    tol: float = 3.0,
    model: str = "auto",
    robust: str = "exhaustive",
) -> Drift | None:
    """Robust motion of a fixed camera between two images from point pairs.

    With `model="auto"` the model grows with the number of pairs so that there is
    always redundancy to check it: translation for one or two pairs, similarity
    (rotation, scale, shift) from three, homography from six. A more complex model
    replaces the simpler one only if it agrees with more pairs, or with as many and
    a clearly smaller residual (rms below 0.8 of it and 0.01 px less), and only if
    it is plausible for a fixed camera (scale change under 10 %, rotation under 10
    degrees for the similarity). A pure rotation of the camera maps the image by a
    homography whatever the depth (Hartley & Zisserman, *Multiple View Geometry*,
    2nd ed., ch. 8; section not checked); a small shift of the camera adds a
    parallax that the points absorb as noise, so the drift is a guess and every
    point keeps a local search.

    With another `model` that one is fitted, without the plausibility limits of the
    automatic choice: `translation` (from 1 pair), `similarity` (from 2 pairs) or
    `homography` (from 4 pairs). With fewer pairs than the model needs, the next
    simpler one is used, and `Drift.kind` says which.

    `robust` says how wrong pairs are resisted (`project.DRIFT_ROBUST`):
    `exhaustive` tries every minimal subset and is meant for the few markers of a
    series (with n = k points a model of k points cannot tell which one is wrong,
    but with k + 1 it can); `ransac`, `lmeds` and `magsac` (homography only) are
    the OpenCV estimators; `least_squares` uses every pair, with no rejection.

    Args:
        pairs: `(reference uv, target uv)` of each point seen in both images.
        tol: Residual [px] up to which a pair agrees with the model.
        model: One of `DRIFT_MODELS`.
        robust: One of `DRIFT_ROBUST`.

    Returns:
        The drift, or None without pairs.
    """
    if model not in DRIFT_MODELS:
        raise ValueError(f"unknown drift model {model!r}, use one of {DRIFT_MODELS}")
    if robust not in DRIFT_ROBUST:
        raise ValueError(f"unknown robust fit {robust!r}, use one of {DRIFT_ROBUST}")
    if not pairs:
        return None
    if model != "auto":
        if model == "homography" and len(pairs) >= 4:
            drift = _fit_kind("homography", pairs, tol, robust)
            if drift is not None:
                return drift
        if model != "translation" and len(pairs) >= 2:
            drift = _fit_kind("similarity", pairs, tol, robust)
            if drift is not None:
                return drift
        return _fit_kind("translation", pairs, tol, robust)
    best = _fit_kind("translation", pairs, tol, robust)
    assert best is not None
    kinds = []
    if len(pairs) >= 3:
        kinds.append("similarity")
    if len(pairs) >= 6:
        kinds.append("homography")
    for kind in kinds:
        drift = _fit_kind(kind, pairs, tol, robust, plausible_only=True)
        if drift is None:
            continue
        better = drift.n_inliers > best.n_inliers or (
            drift.n_inliers == best.n_inliers
            and drift.rms_px <= 0.8 * best.rms_px
            and best.rms_px - drift.rms_px > _MIN_RMS_GAIN
        )
        logger.debug(
            "drift candidate %s: %d of %d pairs, rms %.2f px%s",
            drift.kind, drift.n_inliers, drift.n, drift.rms_px,
            "" if better else " (not better than the simpler model)",
        )  # fmt: skip
        if better:
            best = drift
    return best


def safe_fit_drift(
    pairs: Sequence[Pair],
    model: str = "auto",
    robust: str = "exhaustive",
    tol: float = 3.0,
) -> Drift | None:
    """`fit_drift`, or an exhaustive translation when OpenCV is not installed."""
    try:
        return fit_drift(pairs, tol, model, robust)
    except ImportError:
        return fit_drift(pairs, tol, "translation")


def coregistration_reference(
    project: Project, key: str, members: Sequence[str]
) -> str | None:
    """Image the transforms of a series map to: its master, else the first measured."""
    master = project.series_masters.get(key)
    if master in members:
        return master
    return next(
        (
            n
            for n in members
            if any(n in p.observations for p in project.points.values())
        ),
        None,
    )


def image_pairs(project: Project, name: str, reference: str) -> list[Pair]:
    """`(uv in the image, uv in the reference)` of the markers measured in both."""
    return [
        (p.observations[name], p.observations[reference])
        for p in project.points.values()
        if name in p.observations and reference in p.observations
    ]


@lru_cache(maxsize=16384)
def _cached_fit(
    pairs: tuple[Pair, ...], model: str, robust: str, tol: float
) -> Drift | None:
    """`safe_fit_drift`, remembered: an edit changes the pairs of a few images only."""
    return safe_fit_drift(pairs, model, robust, tol)


def coregister(project: Project, names: Iterable[str]) -> None:
    """Fit again the transform of every image of the series, image -> master.

    The transforms map a pixel of the image to the master image of its series
    (`[u_m, v_m, 1] ~ H [u, v, 1]`); warping the image with H registers it on the
    master. They are fitted directly in that direction from the manual and accepted
    measurements (pending matches are not measurements), with the project's model,
    robust method and tolerance, so the residuals are in master pixels. An image
    with no marker in common with the master has no transform. Without OpenCV a
    translation is fitted. Only when the transformation source is `markers`: the
    feature-based transforms come from `features.estimate_transforms`, and with the
    source `off` there are none.
    """
    if project.transform_source != "markers":
        return
    names = list(names)
    keys = {series_key(n) for n in names} - {None}
    for name in [n for n in project.transforms if series_key(n) in keys]:
        del project.transforms[name]
    for key in keys:
        project.transform_reference.pop(key, None)
    for key, members in group_series(names).items():
        reference = coregistration_reference(project, key, members)
        if reference is None:
            continue
        if key not in project.series_masters:
            project.transform_reference[key] = reference
        for name in members:
            if name == reference:
                continue
            drift = _cached_fit(
                tuple(image_pairs(project, name, reference)),
                project.drift_model,
                project.drift_robust,
                project.drift_tolerance_px,
            )
            if drift is not None:
                project.transforms[name] = replace(drift, warnings=list(drift.warnings))


def transform_params(drift: Drift) -> dict[str, float] | None:
    """Shift, rotation [deg] and scale of a translation or similarity transform.

    Image axes, y down, so a positive angle turns clockwise on screen. A
    homography has no such parameters: None.
    """
    m = drift.matrix
    if drift.kind == "homography":
        return None
    return {
        "tx": m[2],
        "ty": m[5],
        "rotation_deg": math.degrees(math.atan2(m[3], m[0])),
        "scale": math.hypot(m[0], m[3]),
    }


def to_opencv(matrix: Sequence[float]) -> np.ndarray:
    """The 3x3 `matrix` (COLMAP pixels, centres at +0.5) for OpenCV (centres at 0).

    `cv2.warpPerspective` wants this one: `S^-1 H S` with S the shift by half a
    pixel. A translation is unchanged.
    """
    s = np.array([[1.0, 0.0, 0.5], [0.0, 1.0, 0.5], [0.0, 0.0, 1.0]])
    return np.linalg.inv(s) @ np.array(matrix, float).reshape(3, 3) @ s


def marker_displacements(
    project: Project, name: str, reference: str
) -> dict[str, tuple[float, float]]:
    """dx, dy [px] (image - reference) of each marker measured in both images."""
    return {
        p.label: (
            p.observations[name][0] - p.observations[reference][0],
            p.observations[name][1] - p.observations[reference][1],
        )
        for p in project.points.values()
        if name in p.observations and reference in p.observations
    }


_EXACT_LOO_MAX = 8  # up to this many pairs every leave-one-out refits from scratch


class Check(NamedTuple):
    """A pair judged by the transform of all the others (`leave_one_out`).

    Attributes:
        distance: Distance [px] between its target position and the one the others
            predict; None when no transform can be fitted from the others.
        support: How many of the others agree with that transform.
        offset: Target position minus the predicted one (dx, dy) [px]; None as above.
    """

    distance: float | None
    support: int
    offset: tuple[float, float] | None


_NO_CHECK = Check(None, 0, None)


def leave_one_out(
    pairs: Sequence[Pair],
    tol: float = 3.0,
    model: str = "auto",
    robust: str = "exhaustive",
) -> list[Check]:
    """Check each pair against the transform of all the *others*.

    For every pair: the distance [px] between its target position and the one that
    the transform fitted without it predicts (and the offset vector), and how many of
    the other pairs agree with that transform. The distance is None when no
    transform can be fitted from the others (fewer than two pairs in all). An
    independent check: a pair never takes part in the fit that is used to judge it.

    Up to 8 pairs every transform is fitted again from the others with the chosen
    robust method. With more, one robust fit of all the pairs is made and each pair
    that agrees with it is judged by a least-squares fit of the agreeing pairs without
    it (cheap; a pair that disagrees keeps its distance to the full fit).

    Args:
        pairs: `(reference uv, target uv)` of each point.
        tol: Residual [px] up to which a pair agrees with the transform.
        model: One of `DRIFT_MODELS`.
        robust: One of `DRIFT_ROBUST`.
    """
    n = len(pairs)
    if n < 2:
        return [_NO_CHECK] * n

    def judged(pair: Pair, predicted: tuple[float, float], support: int) -> Check:
        dx, dy = pair[1][0] - predicted[0], pair[1][1] - predicted[1]
        return Check(math.hypot(dx, dy), support, (dx, dy))

    if n <= _EXACT_LOO_MAX:
        out: list[Check] = []
        for i in range(n):
            rest = [p for j, p in enumerate(pairs) if j != i]
            drift = safe_fit_drift(rest, model, robust, tol)
            if drift is None:
                out.append(_NO_CHECK)
            else:
                out.append(judged(pairs[i], drift.apply(pairs[i][0]), drift.n_inliers))
        return out
    full = safe_fit_drift(pairs, model, robust, tol)
    if full is None:
        return [_NO_CHECK] * n
    src = np.array([p[0] for p in pairs], float)
    dst = np.array([p[1] for p in pairs], float)
    full_m = np.array(full.matrix).reshape(3, 3)
    res = _residuals(full_m, src, dst)
    inl = res <= tol
    out = []
    for i in range(n):
        if not inl[i]:  # it did not take part in the fit: judged by the full one
            x = _project(full_m, src[i : i + 1])[0]
            out.append(judged(pairs[i], (float(x[0]), float(x[1])), int(inl.sum())))
            continue
        keep = inl.copy()
        keep[i] = False
        m = (
            _ls_fit(full.kind, src[keep], dst[keep])
            if keep.sum() >= _MIN_POINTS[full.kind]
            else None
        )
        if m is None:
            out.append(Check(None, int(keep.sum()), None))
        else:
            x = _project(m, src[i : i + 1])[0]
            out.append(judged(pairs[i], (float(x[0]), float(x[1])), int(keep.sum())))
    return out


def offset_from_others(
    project: Project, label: str, reference: str, image: str
) -> tuple[float, float] | None:
    """Where a point is in `image` against what the transform of the other points says.

    The offset (dx, dy) [px] of the point's measurement from the position that the
    transform of the *other* points, measured in both `image` and `reference`,
    predicts for it. The camera's common motion is gone, what is left is how the
    point moves differently from the others (steady for a point on its own surface).
    None if the point is not measured in both images, or no other point is.
    """
    point = project.points.get(label)
    if (
        point is None
        or reference not in point.observations
        or image not in point.observations
    ):
        return None
    others = tuple(
        (p.observations[reference], p.observations[image])
        for k, p in project.points.items()
        if k != label and reference in p.observations and image in p.observations
    )
    if not others:
        return None
    drift = _cached_fit(
        others, project.drift_model, project.drift_robust, project.drift_tolerance_px
    )
    if drift is None:
        return None
    x, y = drift.apply(point.observations[reference])
    u, v = point.observations[image]
    return (u - x, v - y)


def _to_master(project: Project, name: str) -> np.ndarray | None:
    """Stored image-feature transform `name` -> master (identity for the master)."""
    key = series_key(name)
    if key is not None and project.reference_images().get(key) == name:
        return np.eye(3)
    drift = project.transforms.get(name)
    if drift is None or drift.source != "features":
        return None
    return np.array(drift.matrix).reshape(3, 3)


def feature_drift(project: Project, reference: str, image: str) -> Drift | None:
    """Transform `reference` -> `image` from their image-feature transforms.

    Both go through the master: `H_image^-1 H_reference`. None if either image has
    no feature transform (the master itself needs none).
    """
    a = _to_master(project, reference)
    b = _to_master(project, image)
    if a is None or b is None:
        return None
    own = [project.transforms[n] for n in (reference, image) if n in project.transforms]
    m = np.linalg.inv(b) @ a
    return Drift(
        "homography",
        [float(v) for v in (m / m[2, 2]).ravel()],
        min(d.n for d in own),
        min(d.n_inliers for d in own),
        math.sqrt(sum(d.rms_px**2 for d in own)),
        own[0].robust,
        None,
        sorted({w for d in own for w in d.warnings}),
        "features",
        own[0].method,
        min(d.coverage for d in own if d.coverage is not None)
        if any(d.coverage is not None for d in own)
        else None,
    )


def offset_from_transform(
    project: Project, label: str, reference: str, image: str
) -> tuple[float, float] | None:
    """Where a point is in `image` against what the feature transform predicts.

    The offset (dx, dy) [px] of the measurement from the position the image-feature
    transform maps the point's `reference` measurement to. None if the point is not
    measured in both images or a transform is missing.
    """
    point = project.points.get(label)
    if (
        point is None
        or reference not in point.observations
        or image not in point.observations
    ):
        return None
    drift = feature_drift(project, reference, image)
    if drift is None:
        return None
    px, py = drift.apply(point.observations[reference])
    ox, oy = point.observations[image]
    return (ox - px, oy - py)
