import numpy as np
import pytest

from gcp_collimator.orientation import ColmapOrientation, NoOrientation
from gcp_collimator.predict import point_stats, predict_point, triangulate_rays
from gcp_collimator.project import Point

pycolmap = pytest.importorskip("pycolmap")


def test_triangulate_rays_exact():
    x = np.array([1.0, 2.0, 10.0])
    centres = np.array([[0.0, 0, 0], [5.0, 0, 0], [0.0, 5, 0]])
    assert np.allclose(triangulate_rays(centres, x - centres), x)


@pytest.fixture(scope="module")
def scene():
    rec = pycolmap.synthesize_dataset(pycolmap.SyntheticDatasetOptions(num_points3D=50))
    orientation = ColmapOrientation(rec)
    # A sparse point seen by >= 3 images: measure it in 2, predict the rest.
    point3d = next(p for p in rec.points3D.values() if p.track.length() >= 3)
    names = [rec.images[e.image_id].name for e in point3d.track.elements]
    return rec, orientation, point3d.xyz, names


def test_prediction_from_two_measurements(scene):
    _, orientation, xyz, names = scene
    point = Point(
        "P", observations={n: tuple(orientation.project(n, xyz)) for n in names[:2]}
    )
    status = predict_point(orientation, point, names)
    for name in names[2:]:
        assert status[name].source == "triangulated"
        assert np.allclose(
            status[name].predicted, orientation.project(name, xyz), atol=1e-6
        )
    for name in names[:2]:
        assert status[name].residual_px < 1e-6


def test_single_measurement_gives_epipolar_and_world_prediction(scene):
    _, orientation, xyz, names = scene
    point = Point(
        "P",
        world=list(xyz),
        observations={names[0]: tuple(orientation.project(names[0], xyz))},
    )
    status = predict_point(orientation, point, names, use_world=True)
    other = status[names[1]]
    assert other.source == "world"
    assert np.allclose(other.predicted, orientation.project(names[1], xyz), atol=1e-6)
    # The true projection lies on the epipolar curve.
    curve = np.vstack([np.array(line) for line in other.epipolar])
    assert np.min(np.linalg.norm(curve - other.predicted, axis=1)) < 5.0


def test_point_stats(scene):
    _, orientation, xyz, names = scene
    obs = {n: tuple(orientation.project(n, xyz)) for n in names[:2]}
    point = Point("P", world=[xyz[0], xyz[1], xyz[2] + 0.25], observations=obs)
    stats = point_stats(orientation, point, use_world=True)
    assert stats.n_images == 2
    assert stats.reproj_px < 1e-6
    assert abs(stats.world_m - 0.25) < 1e-6
    # world error is left out when the frames may differ
    assert point_stats(orientation, point).world_m is None
    # a perturbed click raises the reprojection error
    obs[names[0]] = (obs[names[0]][0] + 4.0, obs[names[0]][1])
    assert point_stats(orientation, Point("P", observations=obs)).reproj_px > 0.5
    # single measurement: nothing to compare against
    single = Point("P", observations={names[0]: obs[names[0]]})
    assert point_stats(orientation, single).reproj_px is None


def test_point_stats_without_orientation():
    point = Point(
        "P", world=[1, 2, 3], observations={"a.jpg": (1.0, 2.0), "b.jpg": (3.0, 4.0)}
    )
    stats = point_stats(NoOrientation(), point, use_world=True)
    assert (stats.n_images, stats.reproj_px, stats.world_m) == (2, None, None)


def test_summarize_groups():
    from gcp_collimator.predict import PointStats, summarize

    g = summarize([PointStats(2, 1.0, 0.03), PointStats(2, 3.0, 0.04), PointStats(1)])
    assert (g.n_points, g.n_reproj, g.n_world) == (3, 2, 2)
    assert g.reproj_px == 2.0 and g.world_max_m == 0.04
    assert abs(g.world_rms_m - (0.5 * (0.03**2 + 0.04**2)) ** 0.5) < 1e-12
    assert summarize([]).world_rms_m is None


def test_residual_rms_max_and_intersection_angle(scene):
    _, orientation, xyz, names = scene
    obs = {n: tuple(orientation.project(n, xyz)) for n in names[:3]}
    clean = point_stats(orientation, Point("P", observations=obs))
    assert clean.rms_px < 1e-6 and clean.max_px < 1e-6
    assert clean.angle_deg is not None and clean.angle_deg > 0
    obs[names[0]] = (obs[names[0]][0] + 4.0, obs[names[0]][1])
    bad = point_stats(orientation, Point("P", observations=obs))
    assert bad.max_px >= bad.rms_px >= bad.reproj_px > 0.5


def test_intersection_angle_closed_form():
    from gcp_collimator.predict import intersection_angle

    # two cameras 2 m apart, looking at a point 10 m away: angle = 2 atan(1/10)
    centres = np.array([[-1.0, 0, 0], [1.0, 0, 0]])
    expected = 2 * np.degrees(np.arctan(0.1))
    assert abs(intersection_angle(centres, [0, 0, 10]) - expected) < 1e-9
    # 0.2 m baseline: below the 10 degree limit, flagged as a low angle
    narrow = np.array([[-0.1, 0, 0], [0.1, 0, 0]])
    point = Point("P", observations={"a": (1.0, 1.0), "b": (2.0, 2.0)})
    assert intersection_angle(narrow, [0, 0, 10]) < 10
    assert point_stats(NoOrientation(), point).low_angle is False


def test_report_csv_has_points_and_summary(scene):
    from gcp_collimator.project import Project
    from gcp_collimator.report import report_csv

    _, orientation, xyz, names = scene
    obs = {n: tuple(orientation.project(n, xyz)) for n in names[:2]}
    project = Project(
        points={
            "P": Point("P", observations=obs),
            "C": Point("C", check=True, observations={names[0]: (1.0, 1.0)}),
        }
    )
    text = report_csv(project, orientation, use_world=False)
    lines = text.splitlines()
    assert lines[0].startswith("label,role,n_images,reproj_mean_px")
    assert lines[1].startswith("P,control,2,")
    assert lines[2].startswith("C,check,1,")
    assert lines[3] == ""
    assert lines[4].startswith("group,n_points,")
    assert lines[5].startswith("control,1,") and lines[6].startswith("check,1,")
