"""The coregistration export (plans/PLAN_COREGISTRATION.md section 8)."""

import json

import numpy as np
import pytest
from PIL import Image

import gcp_collimator as gc
from gcp_collimator import Point, Project
from gcp_collimator.api import export_text
from gcp_collimator.server import Session, create_app

MASTER = "p2/a_master.png"
SHIFTED = "p2/b_shifted.png"
EMPTY = "p2/c_empty.png"


def _scene(tmp_path):
    """A series of three images; the second one moved by (12, -5) px, in 400 x 300."""
    (tmp_path / "p2").mkdir()
    base = np.zeros((300, 400), np.uint8)
    for name, (dx, dy) in {MASTER: (0, 0), SHIFTED: (12, -5), EMPTY: (0, 0)}.items():
        img = np.zeros_like(base)
        for x, y in ((100, 80), (300, 90), (200, 220)):
            img[y + dy - 2 : y + dy + 3, x + dx - 2 : x + dx + 3] = 255
        Image.fromarray(img).save(tmp_path / name)
    project = Project(series_masters={"p2": MASTER}, transform_source="markers")
    project.sources.image_dir = tmp_path
    for label, (x, y) in {
        "A": (100.5, 80.5),
        "B": (300.5, 90.5),
        "C": (200.5, 220.5),
    }.items():
        project.points[label] = Point(
            label, observations={MASTER: (x, y), SHIFTED: (x + 12, y - 5)}
        )
    return project


def test_export_lists_every_image_with_a_transform_or_null(tmp_path):
    data = gc.coregistration(_scene(tmp_path))
    assert (
        data["direction"] == "image_to_master"
        and data["series"]["p2"]["master"] == MASTER
    )
    assert data["series"]["p2"]["master_size"] == [400, 300]
    images = data["series"]["p2"]["images"]
    assert set(images) == {MASTER, SHIFTED, EMPTY}
    assert images[MASTER]["transform"]["model"] == "identity"
    assert images[EMPTY]["transform"] is None and "no marker" in images[EMPTY]["reason"]
    moved = images[SHIFTED]
    assert moved["transform"]["matrix"][0][2] == pytest.approx(-12.0)
    assert moved["transform"]["matrix"][1][2] == pytest.approx(5.0)
    assert (
        moved["stats"]["mean_dx"] == pytest.approx(12.0)
        and moved["stats"]["spread_px"] < 1e-9
    )
    marker = moved["markers"]["A"]
    assert (marker["dx"], marker["dy"]) == (pytest.approx(12.0), pytest.approx(-5.0))
    assert marker["residual_px"] < 1e-9 and marker["inlier"] is True


def test_the_documented_snippet_registers_an_image_on_the_master(tmp_path):
    cv2 = pytest.importorskip("cv2")
    project = _scene(tmp_path)
    data = json.loads(export_text(project, "coregistration-json").text)
    entry = data["series"]["p2"]["images"][SHIFTED]
    # a point of the image goes to the master with `matrix`
    uv = np.array([300.5 + 12, 90.5 - 5, 1.0])
    x = np.array(entry["transform"]["matrix"]) @ uv
    assert (x[0] / x[2], x[1] / x[2]) == pytest.approx((300.5, 90.5), abs=1e-6)
    # an image is warped onto the master with `matrix_opencv`
    image = np.array(Image.open(tmp_path / SHIFTED))
    master = np.array(Image.open(tmp_path / MASTER))
    width, height = data["series"]["p2"]["master_size"]
    warped = cv2.warpPerspective(
        image, np.array(entry["transform"]["matrix_opencv"]), (width, height)
    )
    assert np.abs(warped.astype(int) - master.astype(int)).max() == 0


def test_server_exports_the_file_and_one_per_series(tmp_path):
    project = _scene(tmp_path)
    client = create_app(Session(project, tmp_path / "p.json")).test_client()
    formats = {f["name"]: f for f in client.get("/api/formats").get_json()}
    assert formats["coregistration-json"]["filename"] == "{stem}_coregistration.json"
    r = client.get("/api/export?format=coregistration-json")
    assert r.status_code == 200
    assert "filename=p_coregistration.json" in r.headers["Content-Disposition"]
    got = json.loads(r.get_data(as_text=True))
    assert got["series"]["p2"]["images"][EMPTY]["transform"] is None
    one = client.get("/api/export?format=coregistration-json&series=p2")
    assert "filename=p_p2_coregistration.json" in one.headers["Content-Disposition"]
    assert set(json.loads(one.get_data(as_text=True))["series"]) == {"p2"}


def test_export_follows_the_transformation_source(tmp_path):
    from gcp_collimator.project import Drift

    project = _scene(tmp_path)
    markers = gc.coregistration(project)
    assert markers["transformation_source"] == "markers" and markers["features"] is None
    project.transform_source = "off"
    images = gc.coregistration(project)["series"]["p2"]["images"]
    assert images[SHIFTED]["transform"] is None and "off" in images[SHIFTED]["reason"]
    project.transform_source = "features"
    project.transforms[SHIFTED] = Drift(
        "homography", [1, 0, 3, 0, 1, 4, 0, 0, 1], 400, 380, 0.4, "magsac", None, [],
        "features", "sift", 0.5,
    )  # fmt: skip
    feat = gc.coregistration(project)
    t = feat["series"]["p2"]["images"][SHIFTED]["transform"]
    assert t["source"] == "features" and t["method"] == "sift" and t["coverage"] == 0.5
    assert feat["features"]["method"] == "sift"
    assert feat["series"]["p2"]["images"][EMPTY]["transform"] is None
