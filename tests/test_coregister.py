"""Coregistration transforms, image -> master (plans/PLAN_COREGISTRATION.md, 3)."""

import math

import numpy as np
import pytest

from gcp_collimator.project import Point, Project
from gcp_collimator.series import (
    coregister,
    marker_displacements,
    to_opencv,
    transform_params,
)

MASTER, IMG = "p2/a_master.jpg", "p2/b.jpg"
NAMES = [MASTER, IMG, "p2/c_empty.jpg", "top.jpg"]


def _project(shift=(14.0, 3.0), master: bool = True) -> Project:
    """Three markers; in the image each is displaced by `shift` from the master."""
    project = Project(transform_source="markers")
    if master:
        project.series_masters["p2"] = MASTER
    for label, uv in {
        "A": (500.0, 400.0),
        "B": (3000.0, 600.0),
        "C": (1800.0, 2400.0),
    }.items():
        project.points[label] = Point(
            label, observations={MASTER: uv, IMG: (uv[0] + shift[0], uv[1] + shift[1])}
        )
    return project


def test_transform_undoes_the_displacement_of_the_markers():
    project = _project()
    coregister(project, NAMES)
    drift = project.transforms[IMG]
    assert drift.kind == "translation" and drift.n_inliers == 3
    params = transform_params(drift)
    assert params["tx"] == pytest.approx(-14.0) and params["ty"] == pytest.approx(-3.0)
    for dx, dy in marker_displacements(project, IMG, MASTER).values():
        assert (dx, dy) == pytest.approx((14.0, 3.0))
    # a marker of the image lands on its master position
    assert drift.apply((514.0, 403.0)) == pytest.approx((500.0, 400.0))
    # nothing for the master, an image without markers, or an image outside a series
    assert set(project.transforms) == {IMG}


def test_reference_is_the_first_measured_image_without_a_master():
    project = _project(master=False)
    coregister(project, NAMES)
    assert project.transform_reference == {"p2": MASTER}
    assert IMG in project.transforms
    project.series_masters["p2"] = MASTER
    coregister(project, NAMES)
    assert project.transform_reference == {}


def test_parameters_matrix_and_inverse_are_consistent():
    s, theta = 1.02, math.radians(0.5)
    matrix = [
        s * math.cos(theta), -s * math.sin(theta), 7.0,
        s * math.sin(theta), s * math.cos(theta), -2.0,
        0.0, 0.0, 1.0,
    ]  # fmt: skip
    project = _project()
    src = [(100.0, 100.0), (900.0, 200.0), (400.0, 800.0)]
    h = np.array(matrix).reshape(3, 3)
    for i, uv in enumerate(src):
        x = h @ [*uv, 1.0]
        project.points[f"P{i}"] = Point(
            f"P{i}", observations={IMG: uv, MASTER: tuple(x[:2])}
        )
    project.points = {k: v for k, v in project.points.items() if k.startswith("P")}
    project.drift_model = "similarity"
    coregister(project, NAMES)
    drift = project.transforms[IMG]
    assert drift.kind == "similarity"
    p = transform_params(drift)
    assert p["scale"] == pytest.approx(s) and p["rotation_deg"] == pytest.approx(0.5)
    got = np.array(drift.matrix).reshape(3, 3)
    assert got @ np.linalg.inv(got) == pytest.approx(np.eye(3))


def test_opencv_matrix_warps_an_image_onto_the_master():
    cv2 = pytest.importorskip("cv2")
    s, theta = 1.01, math.radians(1.0)
    h = np.array(
        [[s * math.cos(theta), -s * math.sin(theta), 9.0],
         [s * math.sin(theta), s * math.cos(theta), -5.0],
         [0.0, 0.0, 1.0]]
    )  # fmt: skip
    uv = np.array([120.5, 80.5, 1.0])  # a pixel centre (COLMAP +0.5)
    image = np.zeros((200, 300), np.uint8)
    image[80, 120] = 255  # the pixel whose centre is at (120.5, 80.5)
    warped = cv2.warpPerspective(
        image, to_opencv(h.ravel()), (300, 200), flags=cv2.INTER_LINEAR
    )
    expected = h @ uv  # in the master, COLMAP pixels
    ys, xs = np.nonzero(warped)
    centre = (
        np.average(xs, weights=warped[ys, xs]) + 0.5,
        np.average(ys, weights=warped[ys, xs]) + 0.5,
    )
    assert centre == pytest.approx(tuple(expected[:2]), abs=0.05)
