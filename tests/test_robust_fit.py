"""Robust fit of the coregistration model (plans/PLAN_COREGISTRATION.md section 4)."""

import math

import numpy as np
import pytest

from gcp_collimator.project import DRIFT_ROBUST
from gcp_collimator.series import fit_drift

SRC = [(300.0, 400.0), (2800.0, 500.0), (1500.0, 2400.0), (3500.0, 2600.0)]


def _pairs(n: int, angle: float = 0.0, shift=(5.0, -3.0), bad: dict | None = None):
    """Markers moved by a rotation about the origin and a shift; `bad` {i: (dx, dy)}."""
    c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
    pairs = []
    for i, (x, y) in enumerate(SRC[:n]):
        u = (c * x - s * y + shift[0], s * x + c * y + shift[1])
        if bad and i in bad:
            u = (u[0] + bad[i][0], u[1] + bad[i][1])
        pairs.append(((x, y), u))
    return pairs


def test_exhaustive_similarity_finds_the_wrong_marker_among_three():
    # the case where OpenCV RANSAC keeps the outlier and drops a good marker
    pairs = _pairs(3, angle=0.3, bad={0: (40.0, 0.0)})
    drift = fit_drift(pairs, model="similarity")
    assert drift.kind == "similarity" and drift.n_inliers == 2
    good = _pairs(3, angle=0.3)
    assert drift.apply(good[1][0]) == pytest.approx(good[1][1], abs=1e-6)
    assert drift.apply(good[2][0]) == pytest.approx(good[2][1], abs=1e-6)
    assert "minimal" in drift.warnings and drift.loo_rms_px is None


def test_homography_with_two_wrong_markers_among_six():
    rng = np.random.default_rng(1)
    src = rng.uniform(0, 3000, (6, 2))
    h = np.array([[1.0, 0.002, 4.0], [-0.001, 1.0, -3.0], [1e-6, 0.0, 1.0]])
    homog = np.c_[src, np.ones(6)] @ h.T
    dst = homog[:, :2] / homog[:, 2:]
    dst[1] += (30.0, -20.0)
    dst[4] += (-25.0, 15.0)
    pairs = [(tuple(a), tuple(b)) for a, b in zip(src, dst, strict=True)]
    drift = fit_drift(pairs, model="homography")
    assert drift.kind == "homography" and drift.n_inliers == 4
    assert drift.rms_px < 1e-6


def test_same_result_every_run_and_loo_with_a_spare_marker():
    pairs = _pairs(4, angle=0.2)
    a, b = fit_drift(pairs, model="similarity"), fit_drift(pairs, model="similarity")
    assert a == b
    assert a.n_inliers == 4 and a.loo_rms_px == pytest.approx(0.0, abs=1e-6)
    noisy = _pairs(4, bad={2: (1.0, 1.0)})
    assert fit_drift(noisy, model="similarity").loo_rms_px > 0.5


def test_least_squares_is_exact_on_exact_data_and_keeps_outliers():
    pairs = _pairs(4, angle=0.2)
    exact = fit_drift(pairs, model="similarity", robust="least_squares")
    assert exact.rms_px < 1e-9 and exact.robust == "least_squares"
    bad = fit_drift(
        _pairs(4, bad={0: (40.0, 0.0)}), model="translation", robust="least_squares"
    )
    assert bad.n_inliers < 4  # nothing was rejected, the mean is pulled


@pytest.mark.parametrize("robust", DRIFT_ROBUST)
def test_every_method_recovers_a_clean_shift(robust):
    pairs = _pairs(4)
    for model in ("translation", "similarity", "homography"):
        drift = fit_drift(pairs, model=model, robust=robust)
        assert drift.n_inliers == 4 and drift.rms_px < 0.1, (model, robust)


def test_unknown_robust_method_is_refused():
    with pytest.raises(ValueError, match="unknown robust fit"):
        fit_drift(_pairs(3), robust="nope")
