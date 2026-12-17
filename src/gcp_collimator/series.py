"""Series of a fixed camera: grouping of the images and drift between epochs.

A series is the set of images of one camera taken at different times; they are
told apart by the first folder of the image name (`p2/...`, `p3/...`); images at
the top level belong to no series. The camera does not move much, so a point is
found in another epoch near its old position, shifted by a drift common to the
points: estimated here from the point pairs (`fit_drift`). See PLAN_MATCHING.md.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Sequence

import numpy as np

from .matching._cv import require_cv2
from .project import DRIFT_MODELS, Drift, Project

# A drift larger than this change of scale or rotation is not a fixed camera
# drifting: the model is rejected for a simpler one.
_MAX_SCALE_CHANGE = 0.1
_MAX_ROTATION_DEG = 10.0
Pair = tuple[tuple[float, float], tuple[float, float]]  # reference uv, target uv
logger = logging.getLogger(__name__)


def series_key(name: str) -> str | None:
    """First folder of an image name (`p2/x.jpg` -> `p2`); None at the top level."""
    head, sep, _ = name.partition("/")
    return head if sep else None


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


def _as_drift(
    kind: str, matrix: np.ndarray, pairs: Sequence[Pair], tol: float
) -> Drift:
    """`Drift` with the inlier statistics of `matrix` on `pairs`."""
    src = np.array([p[0] for p in pairs])
    dst = np.array([p[1] for p in pairs])
    homog = np.c_[src, np.ones(len(src))] @ matrix.T
    res = np.linalg.norm(homog[:, :2] / homog[:, 2:3] - dst, axis=1)
    inliers = res <= tol
    rms = float(np.sqrt(np.mean(res[inliers] ** 2))) if inliers.any() else math.nan
    return Drift(
        kind, [float(v) for v in matrix.ravel()], len(pairs), int(inliers.sum()), rms
    )


def _translation(pairs: Sequence[Pair], tol: float) -> Drift:
    """Median displacement: a fit that needs no OpenCV and tolerates outliers."""
    d = np.array([(b[0] - a[0], b[1] - a[1]) for a, b in pairs])
    t = np.median(d, axis=0)
    matrix = np.array([[1.0, 0.0, t[0]], [0.0, 1.0, t[1]], [0.0, 0.0, 1.0]])
    return _as_drift("translation", matrix, pairs, tol)


def _similarity(
    pairs: Sequence[Pair], tol: float, plausible_only: bool = True
) -> Drift | None:
    """Rotation, uniform scale and shift (RANSAC); None if absurd or not found.

    With `plausible_only` a scale change over 10 % or a rotation over 10 degrees,
    not what a fixed camera does, is refused.
    """
    cv2 = require_cv2()
    src = np.array([p[0] for p in pairs], np.float32)
    dst = np.array([p[1] for p in pairs], np.float32)
    m, _ = cv2.estimateAffinePartial2D(
        src, dst, method=cv2.RANSAC, ransacReprojThreshold=tol
    )
    if m is None:
        return None
    scale = math.hypot(m[0, 0], m[1, 0])
    angle = math.degrees(math.atan2(m[1, 0], m[0, 0]))
    if plausible_only and (
        abs(scale - 1) > _MAX_SCALE_CHANGE or abs(angle) > _MAX_ROTATION_DEG
    ):
        return None
    return _as_drift("similarity", np.vstack([m, [0.0, 0.0, 1.0]]), pairs, tol)


def _homography(pairs: Sequence[Pair], tol: float) -> Drift | None:
    """Projective map (RANSAC): the image change of a camera that turned."""
    cv2 = require_cv2()
    src = np.array([p[0] for p in pairs], np.float32)
    dst = np.array([p[1] for p in pairs], np.float32)
    h, _ = cv2.findHomography(src, dst, cv2.RANSAC, tol)
    if h is None:
        return None
    drift = _as_drift("homography", h / h[2, 2], pairs, tol)
    return drift if drift.n_inliers >= 4 else None


def fit_drift(
    pairs: Sequence[Pair], tol: float = 3.0, model: str = "auto"
) -> Drift | None:
    """Robust motion of a fixed camera between two images from point pairs.

    With `model="auto"` the model grows with the number of pairs so that there is
    always redundancy to check it: median translation for one or two pairs,
    similarity (rotation, scale, shift) from three, homography from six. A more
    complex model replaces the simpler one only if it agrees with more pairs, or
    with as many and a clearly smaller residual (rms below 0.8 of it), and only if
    it is plausible for a fixed camera (scale change under 10 %, rotation under 10
    degrees for the similarity). A pure rotation of the camera maps the image by a
    homography whatever the depth (Hartley & Zisserman, *Multiple View Geometry*,
    2nd ed., ch. 8; section not checked); a small shift of the camera adds a
    parallax that the points absorb as noise, so the drift is a guess and every
    point keeps a local search.

    With another `model` that one is fitted, without the plausibility limits of the
    automatic choice: `translation` (median shift, from 1 pair), `similarity`
    (from 2 pairs) or `homography` (from 4 pairs). With fewer pairs than the model
    needs, the next simpler one is used, and `Drift.kind` says which.

    Args:
        pairs: `(reference uv, target uv)` of each point seen in both images.
        tol: Residual [px] up to which a pair agrees with the model.
        model: One of `DRIFT_MODELS`.

    Returns:
        The drift, or None without pairs.
    """
    if model not in DRIFT_MODELS:
        raise ValueError(f"unknown drift model {model!r}, use one of {DRIFT_MODELS}")
    if not pairs:
        return None
    if model != "auto":
        if model == "homography" and len(pairs) >= 4:
            drift = _homography(pairs, tol)
            if drift is not None:
                return drift
        if model != "translation" and len(pairs) >= 2:
            drift = _similarity(pairs, tol, plausible_only=False)
            if drift is not None:
                return drift
        return _translation(pairs, tol)
    best = _translation(pairs, tol)
    candidates = []
    if len(pairs) >= 3:
        candidates.append(_similarity)
    if len(pairs) >= 6:
        candidates.append(_homography)
    for fit in candidates:
        drift = fit(pairs, tol)
        if drift is None:
            continue
        better = drift.n_inliers > best.n_inliers or (
            drift.n_inliers == best.n_inliers and drift.rms_px <= 0.8 * best.rms_px
        )
        logger.debug(
            "drift candidate %s: %d of %d pairs, rms %.2f px%s",
            drift.kind, drift.n_inliers, drift.n, drift.rms_px,
            "" if better else " (not better than the simpler model)",
        )  # fmt: skip
        if better:
            best = drift
    return best


def safe_fit_drift(pairs: Sequence[Pair], model: str = "auto") -> Drift | None:
    """`fit_drift`, or a translation when OpenCV is not installed."""
    try:
        return fit_drift(pairs, model=model)
    except ImportError:
        return fit_drift(pairs, model="translation")


def refit_drifts(project: Project) -> None:
    """Fit again the stored drifts with `project.drift_model`, from the current markers.

    A drift that no marker supports any more is dropped.
    """
    for target, refs in list(project.drift.items()):
        for reference in list(refs):
            pairs = [
                (p.observations[reference], p.observations[target])
                for p in project.points.values()
                if reference in p.observations and target in p.observations
            ]
            drift = safe_fit_drift(pairs, project.drift_model)
            if drift is None:
                del refs[reference]
            else:
                refs[reference] = drift
        if not refs:
            del project.drift[target]
