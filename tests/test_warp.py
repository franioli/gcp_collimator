"""Warping the images onto the master with their transforms."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

cv2 = pytest.importorskip("cv2")

from gcp_collimator.project import Drift, Project, Sources  # noqa: E402
from gcp_collimator.warp import export_warped, warp_to_master  # noqa: E402

W, H = 320, 240
SHIFT = (7.0, -4.0)  # the image sees the scene shifted by this much


def _setup(tmp_path):
    rng = np.random.default_rng(1)
    master = cv2.GaussianBlur(
        rng.integers(0, 255, (H, W, 3), dtype=np.uint8), (0, 0), 3
    )
    m = np.float32([[1, 0, SHIFT[0]], [0, 1, SHIFT[1]]])
    image = cv2.warpAffine(master, m, (W, H))
    folder = tmp_path / "images"
    (folder / "p1").mkdir(parents=True)
    Image.fromarray(master).save(folder / "p1" / "a.png")
    Image.fromarray(image).save(folder / "p1" / "b.png")
    project = Project(sources=Sources(image_dir=folder))
    project.series_masters["p1"] = "p1/a.png"
    # image -> master is the opposite shift
    project.transforms["p1/b.png"] = Drift(
        "translation", [1, 0, -SHIFT[0], 0, 1, -SHIFT[1], 0, 0, 1], 10, 10, 0.1
    )
    return project, master


def test_warp_undoes_the_shift_and_leaves_black_bands(tmp_path):
    project, master = _setup(tmp_path)
    image = np.asarray(Image.open(project.sources.image_dir / "p1" / "b.png"))
    warped, valid = warp_to_master(image, project.transforms["p1/b.png"].matrix, (W, H))
    inner = (slice(20, H - 20), slice(20, W - 20))
    diff = np.abs(warped[inner].astype(float) - master[inner].astype(float)).mean()
    assert diff < 1.0
    # the image is the master shifted by (+7, -4): once warped back it does not reach
    # the last 7 columns and the first 4 rows, which stay black
    assert valid[5:, : W - 8].all()
    assert not valid[:, W - 6 :].any() and not valid[:3].any()
    assert not warped[:3].any() and not warped[:, W - 6 :].any()


def test_export_writes_every_image_with_a_transform_and_figures(tmp_path):
    project, master = _setup(tmp_path)
    project.sources.image_dir.joinpath("p1", "c.png").write_bytes(
        project.sources.image_dir.joinpath("p1", "b.png").read_bytes()
    )  # an image with no transform
    project.features.debug_every = 1
    out = tmp_path / "out"
    report = export_warped(
        project,
        ["p1/a.png", "p1/b.png", "p1/c.png"],
        out,
        debug_dir=out / "_debug",
    )
    assert report.written == ["p1/a.png", "p1/b.png"]
    assert report.skipped == {"p1/c.png": "no transform"}
    assert (out / "p1" / "a.png").read_bytes() == (
        project.sources.image_dir / "p1" / "a.png"
    ).read_bytes()  # the master is copied as it is
    got = np.asarray(Image.open(out / "p1" / "b.png"))
    assert (
        np.abs(got[20:-20, 20:-20].astype(float) - master[20:-20, 20:-20]).mean() < 1.0
    )
    fig = np.asarray(Image.open(out / "_debug" / "p1_b.jpg"))
    assert report.figures == 1 and fig.shape[0] >= H and fig.shape[1] >= W


def test_the_output_folder_cannot_be_the_image_folder(tmp_path):
    project, _ = _setup(tmp_path)
    with pytest.raises(ValueError, match="image folder"):
        export_warped(project, ["p1/b.png"], project.sources.image_dir)
    with pytest.raises(ValueError, match="image folder"):
        export_warped(project, ["p1/b.png"], project.sources.image_dir / "out")
