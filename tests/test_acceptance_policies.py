"""Acceptance policies: quality, quality + geometry, and no transformation."""

import functools
import math

import pytest
from test_series import MOTIONS, POINTS, _moved, scene  # noqa: F401  (the synthetic series fixture)

from gcp_collimator import AcceptPolicy, match_points
from gcp_collimator.matching.params import MatchResult
from gcp_collimator.predict import ImageStatus
from gcp_collimator.project import Point, Project
from gcp_collimator.refine import _decide, _temporal_deviation
from gcp_collimator.series import leave_one_out, offset_from_others

SRC = [(300.0, 400.0), (2800.0, 500.0), (1500.0, 2400.0), (3500.0, 2600.0)]


def _pairs(n: int, bad: dict[int, float] | None = None):
    pairs = [((x, y), (x + 5.0, y - 3.0)) for x, y in SRC * 3][:n]
    for i, dx in (bad or {}).items():
        (u, v), (a, b) = pairs[i]
        pairs[i] = ((u, v), (a + dx, b))
    return pairs


@pytest.mark.parametrize("n", [5, 12])  # exact refits, and the shortcut above 8 pairs
def test_leave_one_out_flags_the_marker_that_disagrees(n):
    out = leave_one_out(_pairs(n, bad={1: 6.0}), model="translation")
    assert out[1].distance == pytest.approx(6.0, abs=1e-6)
    assert out[1].offset == pytest.approx((6.0, 0.0), abs=1e-6)  # the vector, too
    assert all(c.distance < 1e-6 for i, c in enumerate(out) if i != 1)
    assert out[0].support >= 3  # the others that agree


def test_leave_one_out_needs_two_pairs():
    assert leave_one_out(_pairs(1)) == [(None, 0, None)]


def _result(ratio: float, score: float = 0.8) -> MatchResult:
    return MatchResult(uv=(10.0, 10.0), score=score, peak_ratio=ratio)


SERIES = ImageStatus(predicted=(10.0, 10.0), source="series")


def advanced(*checks, combine="rescue", **kw):
    return AcceptPolicy(mode="advanced", checks=checks, combine=combine, **kw)


GEO = advanced("quality", "geometry")  # quality + geometry, tolerant


def test_geometry_accepts_a_weaker_match_that_agrees_with_the_others():
    geo = (0.4, 3, 4)  # 0.4 px from the others, 3 of 4 others agree, 5 markers
    assert (
        _decide(_result(1.2), AcceptPolicy(mode="auto"), SERIES, geo=geo)[0]
        == "pending"
    )
    status, why = _decide(_result(1.2), GEO, SERIES, geo=geo)
    assert status == "accepted" and why.startswith("by geometry")
    assert _decide(_result(1.05), GEO, SERIES, geo=geo)[0] == "pending"  # below 1.1
    assert _decide(_result(1.2), GEO, SERIES, geo=(1.5, 3, 4))[0] == "pending"  # > 1 px


def test_geometry_rejects_a_weak_match_that_disagrees_but_not_a_strong_one():
    far = (6.0, 3, 4)
    status, why = _decide(_result(1.0), GEO, SERIES, geo=far)
    assert status == "rejected" and "transform of the other points" in why
    assert _decide(_result(2.5), GEO, SERIES, geo=far)[0] == "pending"  # review it
    assert (
        _decide(_result(1.0), AcceptPolicy(mode="auto"), SERIES, geo=far)[0]
        == "pending"
    )


def test_with_few_markers_geometric_behaves_like_auto_and_says_so():
    status, why = _decide(_result(1.2), GEO, SERIES, geo=(0.2, 1, 2))  # 3 markers
    assert status == "pending" and "geometry not checked: 3 markers" in why
    assert _decide(_result(2.0), GEO, SERIES, geo=(0.2, 1, 2))[0] == "accepted"
    assert math.isfinite(GEO.geo_accept_px)


def test_geometric_mode_on_a_series_rescues_what_auto_leaves_for_review(scene):  # noqa: F811
    impossible = {"min_peak_ratio": 99.0}  # no match passes the quality criteria
    auto = match_points(
        scene, mode="series", images=["camA/epoch1.png"],
        policy=AcceptPolicy(mode="auto", **impossible),
    )  # fmt: skip
    assert auto.count("accepted") == 0 and auto.count("pending") == 6
    for p in scene.points.values():
        p.matches.clear()
        p.observations = {
            n: uv for n, uv in p.observations.items() if n.endswith("epoch0.png")
        }
    geo = match_points(
        scene, mode="series", images=["camA/epoch1.png"],
        policy=advanced("quality", "geometry", geo_min_markers=4, **impossible),
    )  # fmt: skip
    assert geo.count("accepted") == 6  # six points: each agrees with the other five


def test_a_check_against_others_that_disagree_is_not_trusted():
    auto = AcceptPolicy(mode="auto")
    # only one of the two others supports the transform: which one is wrong is unknown,
    # so the match is judged as before (it lies on the drift) and not flagged
    assert (
        _decide(_result(2.0), auto, SERIES, n_drift=3, geo=(6.0, 1, 2))[0] == "accepted"
    )
    # two others agree and the match is 6 px away: flagged
    status, why = _decide(_result(2.0), auto, SERIES, n_drift=3, geo=(6.0, 2, 3))
    assert status == "pending" and "transform of the other points" in why


def test_quality_mode_ignores_the_geometry():
    quality = advanced("quality", combine="all")
    far = (6.0, 3, 4)  # 6 px from the others
    assert _decide(_result(2.0), quality, SERIES, n_drift=0, geo=far)[0] == "accepted"
    assert (
        _decide(_result(2.0), AcceptPolicy(mode="auto"), SERIES, geo=far)[0]
        == "pending"
    )
    status, why = _decide(_result(1.1), quality, SERIES, geo=far)
    assert status == "pending" and "peak ratio" in why and "other points" not in why
    assert (
        _decide(
            _result(2.0, score=0.1),
            advanced("quality", combine="all", min_score=0.5),
            SERIES,
        )[0]
        == "pending"
    )


def test_tracking_without_a_transformation_searches_each_point_alone(scene):  # noqa: F811
    report = match_points(
        scene, mode="series", images=["camA/epoch1.png"], transform="off",
        policy=AcceptPolicy(mode="auto"),
    )  # fmt: skip
    assert report.count("accepted") == 6 and not report.drifts
    assert "camA/epoch1.png" not in scene.drift  # no tracking drift was estimated
    for label, p in scene.points.items():
        true = _moved(POINTS[label], MOTIONS["epoch1.png"])
        uv = p.observations["camA/epoch1.png"]
        assert math.dist(uv, true) < 0.5  # as accurate as with the transformation
    # the stored coregistration transforms come from the measurements afterwards
    assert "camA/epoch1.png" in scene.transforms


# ---------------------------------------------------------------- temporal check
REF = "p/a.jpg"
SERIES_NAMES = [REF] + [f"p/{c}.jpg" for c in "bcdefgh"]


def _history(offset: float = 6.0) -> Project:
    """Three markers in eight images, with a common motion that changes in every image
    and marker C moving `offset` px differently from A and B, steadily."""
    project = Project()
    base = {"A": (500.0, 400.0), "B": (3000.0, 600.0), "C": (1800.0, 2400.0)}
    for label, uv in base.items():
        project.points[label] = Point(label, observations={REF: uv})
    for k, name in enumerate(SERIES_NAMES[1:], 1):
        common = (
            3.0 * k,
            -2.0 * k,
        )  # the camera moves a different amount in every image
        for label, (x, y) in base.items():
            extra = offset if label == "C" else 0.0
            project.points[label].observations[name] = (
                x + common[0] + extra,
                y + common[1],
            )
    return project


def test_offset_from_others_removes_the_common_motion_and_keeps_the_steady_offset():
    project = _history(6.0)
    for name in SERIES_NAMES[1:]:
        assert offset_from_others(project, "C", REF, name) == pytest.approx((6.0, 0.0))
        assert offset_from_others(project, "A", REF, name) == pytest.approx(
            (0.0, 0.0), abs=1e-6
        )
    assert (
        offset_from_others(project, "C", REF, "p/zzz.jpg") is None
    )  # not measured there


def test_temporal_deviation_accepts_a_steady_offset_and_flags_a_jump():
    project = _history(6.0)
    target = "p/d.jpg"
    del project.points["C"].observations[target]  # the image being tracked
    policy = advanced("quality", "geometry", "temporal")
    near = functools.partial(offset_from_others, project, "C", REF)
    steady, n = _temporal_deviation(SERIES_NAMES, target, (6.2, 0.1), near, policy)
    assert n == 6 and steady == pytest.approx(0.22, abs=0.01)
    jump, _ = _temporal_deviation(SERIES_NAMES, target, (11.0, 0.0), near, policy)
    assert jump == pytest.approx(5.0, abs=0.01)
    # too few neighbours: not available
    none, n = _temporal_deviation(SERIES_NAMES[:2], "p/b.jpg", (6.0, 0.0), near, policy)
    assert none is None and n < policy.temporal_min_neighbours


def test_temporal_verdict_replaces_the_static_one_when_it_is_there():
    pol = advanced("quality", "geometry", "temporal")
    far_static = (
        6.0,
        3,
        4,
    )  # 6 px from the other points: the old check says "disagrees"
    # weak match: the static check alone rejects it; the temporal check accepts it
    assert _decide(_result(1.2), GEO, SERIES, geo=far_static)[0] == "rejected"
    status, why = _decide(_result(1.2), pol, SERIES, geo=far_static, temporal=(0.4, 6))
    assert status == "accepted" and "neighbours in time" in why
    # a strong match with a steady offset is accepted too (static disagreement dropped)
    assert (
        _decide(_result(2.0), pol, SERIES, geo=far_static, temporal=(0.4, 6))[0]
        == "accepted"
    )
    # a jump relative to its own history: weak -> rejected, strong -> review
    assert (
        _decide(_result(1.2), pol, SERIES, geo=(0.2, 3, 4), temporal=(5.0, 6))[0]
        == "rejected"
    )
    assert (
        _decide(_result(2.0), pol, SERIES, geo=(0.2, 3, 4), temporal=(5.0, 6))[0]
        == "pending"
    )
    # not enough neighbours: the static check is used as before, and the hint says why
    status, why = _decide(
        _result(1.2), pol, SERIES, geo=(0.2, 1, 2), temporal=(None, 1)
    )
    assert status == "pending" and "temporal check not available" in why
    # off by default: the temporal numbers are ignored
    assert (
        _decide(_result(1.2), GEO, SERIES, geo=far_static, temporal=(0.4, 6))[0]
        == "rejected"
    )


def test_points_not_tracked_in_this_run_still_take_part_in_the_checks(scene):  # noqa: F811
    for label in ("P1", "P2", "P3", "P4"):  # measured by hand in epoch 1
        scene.points[label].observations["camA/epoch1.png"] = _moved(
            POINTS[label], MOTIONS["epoch1.png"]
        )
    report = match_points(
        scene, mode="series", labels=["P0"], images=["camA/epoch1.png"],
        policy=AcceptPolicy(mode="auto"),
    )  # fmt: skip
    drift = scene.drift["camA/epoch1.png"]["camA/epoch0.png"]
    assert drift.n == 5  # P0's own match and the four measured points
    assert report.count("accepted") == 1


def test_geometry_checks_are_for_series_only(scene):  # noqa: F811
    with pytest.raises(ValueError, match="for series mode"):
        match_points(scene, mode="block", policy=GEO)


# ------------------------------------------------------- any combination of the checks
AGREE, NEUTRAL, FAR = (
    (0.4, 3, 4),
    (2.0, 3, 4),
    (6.0, 3, 4),
)  # px from the others, 5 markers


@pytest.mark.parametrize(
    ("policy", "ratio", "geo", "temporal", "expected"),
    [
        # all: every check must pass
        (
            advanced("quality", combine="all"),
            2.0,
            FAR,
            (9.0, 6),
            "accepted",
        ),  # geometry off
        (
            advanced("quality", "geometry", combine="all"),
            2.0,
            NEUTRAL,
            None,
            "accepted",
        ),
        (advanced("quality", "geometry", combine="all"), 2.0, FAR, None, "pending"),
        (advanced("quality", "geometry", combine="all"), 1.2, AGREE, None, "pending"),
        # rescue: agreement accepts a weak match, disagreement rejects it
        (advanced("quality", "geometry"), 1.2, AGREE, None, "accepted"),
        (advanced("quality", "geometry"), 1.2, FAR, None, "rejected"),
        (advanced("quality", "geometry"), 1.2, NEUTRAL, None, "pending"),
        (advanced("quality", "geometry"), 2.0, FAR, None, "pending"),
        # geometry and temporal alone, without the quality check
        (advanced("geometry", combine="all"), 1.0, NEUTRAL, None, "accepted"),
        (advanced("geometry", combine="all"), 3.0, FAR, None, "pending"),
        (advanced("temporal", combine="all"), 1.0, FAR, (0.3, 6), "accepted"),
        (advanced("temporal"), 1.0, AGREE, (5.0, 6), "rejected"),
        # temporal wins over the static geometry where it exists
        (advanced("quality", "geometry", "temporal"), 1.2, FAR, (0.3, 6), "accepted"),
        (advanced("quality", "geometry", "temporal"), 1.2, AGREE, (5.0, 6), "rejected"),
        # nothing available to check with: the quality thresholds decide
        (advanced("geometry", combine="all"), 2.0, None, None, "accepted"),
        (advanced("geometry", combine="all"), 1.0, None, None, "pending"),
    ],
)
def test_combinations_of_the_checks(policy, ratio, geo, temporal, expected):
    assert (
        _decide(_result(ratio), policy, SERIES, geo=geo, temporal=temporal)[0]
        == expected
    )


def test_auto_uses_the_geometry_only_with_enough_markers():
    auto = AcceptPolicy(mode="auto")
    three = (6.0, 2, 2)  # three markers in the image: too few for the geometry
    four = (6.0, 2, 3)
    assert _decide(_result(2.0), auto, SERIES, n_drift=3, geo=three)[0] == "accepted"
    status, why = _decide(_result(1.0), auto, SERIES, n_drift=3, geo=three)
    assert status == "pending" and "3 markers in the image, 4 needed" in why
    assert _decide(_result(2.0), auto, SERIES, n_drift=3, geo=four)[0] == "pending"
    # an advanced policy can lower the number
    lower = advanced("quality", "geometry", combine="all", geo_min_markers=3)
    assert _decide(_result(2.0), lower, SERIES, geo=three)[0] == "pending"


def test_the_policy_checks_are_validated_and_read_from_json():
    p = AcceptPolicy.from_dict(
        {"mode": "advanced", "checks": ["quality", "temporal"], "combine": "rescue"}
    )
    assert p.checks == ("quality", "temporal") and p.plan()[1] == "rescue"
    assert AcceptPolicy(mode="advanced", checks="quality, geometry").checks == (
        "quality",
        "geometry",
    )
    with pytest.raises(ValueError, match="checks must be"):
        AcceptPolicy(mode="advanced", checks=("quality", "colour"))
    with pytest.raises(ValueError, match="combine must be"):
        AcceptPolicy(mode="advanced", combine="some")
