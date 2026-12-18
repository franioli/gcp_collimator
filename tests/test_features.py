"""Feature-based transform: a synthetic textured image warped by a known homography."""

from __future__ import annotations

import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from gcp_collimator.features import estimate_transforms, load_stable_mask  # noqa: E402
from gcp_collimator.project import Project, Sources  # noqa: E402

W, H = 640, 480
# image -> master, COLMAP pixels: a small shift, rotation and perspective
TRUE = np.array([[1.0, 0.004, -9.0], [-0.004, 1.0, 5.0], [2e-6, 1e-6, 1.0]])


def _scene() -> np.ndarray:
    rng = np.random.default_rng(3)
    img = cv2.GaussianBlur(rng.integers(0, 255, (H, W), dtype=np.uint8), (0, 0), 2.5)
    img = cv2.normalize(img, None, 0, 255, cv2.NORM_MINMAX)
    for _ in range(60):  # blobs and corners give SIFT something to hold on to
        x, y = rng.integers(20, W - 40), rng.integers(20, H - 40)
        cv2.rectangle(img, (x, y), (x + 14, y + 9), int(rng.integers(0, 255)), -1)
    return img


def _setup(tmp_path):
    master = _scene()
    # the image is the master seen through TRUE^-1 (OpenCV convention: pixel centres
    # at integers, so convert the COLMAP matrix with the half-pixel shift)
    s = np.array([[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1.0]])
    h_cv = np.linalg.inv(s) @ TRUE @ s  # image -> master
    image = cv2.warpPerspective(master, np.linalg.inv(h_cv), (W, H), borderValue=0)
    moving = image.copy()
    cv2.rectangle(moving, (400, 300), (600, 450), 255, -1)  # a moving distractor
    folder = tmp_path / "images"
    (folder / "p1").mkdir(parents=True)
    cv2.imwrite(str(folder / "p1" / "a.png"), master)
    cv2.imwrite(str(folder / "p1" / "b.png"), moving)
    mask = np.full((H, W), 255, np.uint8)
    mask[290:, 380:] = 0  # the distractor is outside the stable area
    cv2.imwrite(str(tmp_path / "mask.png"), mask)
    project = Project(sources=Sources(image_dir=folder))
    project.series_masters["p1"] = "p1/a.png"
    project.series_masks["p1"] = tmp_path / "mask.png"
    project.features.min_inliers = 20
    return project


@pytest.mark.parametrize("method", ["sift", "orb"])
def test_recovers_the_known_transform(tmp_path, method):
    project = _setup(tmp_path)
    project.features.method = method
    report = estimate_transforms(
        project, ["p1/a.png", "p1/b.png"], cache_dir=tmp_path / "cache"
    )
    assert report.estimated == ["p1/b.png"] and not report.failed
    t = project.transforms["p1/b.png"]
    assert t.source == "features" and t.method == method
    h = np.array(t.matrix).reshape(3, 3)
    # a marker in the middle of the stable area lands within a pixel
    p = np.array([200.0, 150.0, 1.0])
    got, want = h @ p, TRUE @ p
    assert np.abs(got[:2] / got[2] - want[:2] / want[2]).max() < 1.0


def test_second_run_reads_the_cache(tmp_path):
    project = _setup(tmp_path)
    names = ["p1/a.png", "p1/b.png"]
    estimate_transforms(project, names, cache_dir=tmp_path / "cache")
    again = estimate_transforms(project, names, cache_dir=tmp_path / "cache")
    assert again.cached == 1 and again.estimated == ["p1/b.png"]


def test_too_few_inliers_gives_no_transform_and_a_reason(tmp_path):
    project = _setup(tmp_path)
    project.features.min_inliers = 100000
    report = estimate_transforms(project, ["p1/a.png", "p1/b.png"])
    assert "p1/b.png" not in project.transforms
    assert "need" in report.failed["p1/b.png"]


def test_debug_figure_is_written(tmp_path):
    project = _setup(tmp_path)
    project.features.debug_every = 1
    estimate_transforms(project, ["p1/a.png", "p1/b.png"], debug_dir=tmp_path / "debug")
    assert (tmp_path / "debug" / "p1_b.jpg").stat().st_size > 1000


def test_rgba_mask_is_read_as_white_is_stable(tmp_path):
    rgba = np.zeros((10, 10, 4), np.uint8)
    rgba[:, :5] = 255
    cv2.imwrite(str(tmp_path / "m.png"), rgba)
    mask = load_stable_mask(tmp_path / "m.png")
    assert mask[:, :5].all() and not mask[:, 5:].any()


def test_transform_command_estimates_and_saves(tmp_path, capsys):
    from gcp_collimator.cli import main
    from gcp_collimator.project import load_project, save_project

    project = _setup(tmp_path)
    project.series_masks.clear()
    save_project(project, tmp_path / "p.json")
    main([
        "transform", str(tmp_path / "p.json"), "--mask", f"p1={tmp_path / 'mask.png'}",
        "--min-inliers", "20", "--method", "sift",
    ])  # fmt: skip
    assert "1 transform(s) estimated" in capsys.readouterr().out
    back = load_project(tmp_path / "p.json")
    assert back.transform_source == "features"
    assert back.transforms["p1/b.png"].source == "features"
    assert back.series_masks["p1"] == (tmp_path / "mask.png").resolve()


def test_a_concentrated_fit_falls_back_to_simpler_models():
    from gcp_collimator.features import fit_correspondences
    from gcp_collimator.project import FeatureSettings

    rng = np.random.default_rng(0)
    src = rng.uniform(
        [1000, 1000], [1300, 1250], (80, 2)
    )  # a small patch of a 6000x4000 image
    dst = src + np.array([4.0, -2.0]) + rng.normal(0, 0.2, src.shape)
    settings = FeatureSettings(min_inliers=30)
    drift, why = fit_correspondences(src, dst, (6000, 4000), settings)
    assert drift is not None and not why
    assert drift.kind == "translation"  # still concentrated as a similarity
    assert drift.warnings == ["concentrated", "reduced_model"]
    # spread over the image it stays a homography
    wide = rng.uniform([0, 0], [6000, 4000], (80, 2))
    drift, _ = fit_correspondences(
        wide, wide + np.array([4.0, -2.0]), (6000, 4000), settings
    )
    assert drift is not None and drift.kind == "homography" and not drift.warnings


def test_estimation_status_goes_stale_when_settings_or_mask_change(tmp_path):
    from gcp_collimator.features import estimation_status

    project = _setup(tmp_path)
    names = ["p1/a.png", "p1/b.png"]
    assert estimation_status(project, "p1", names)["state"] == "none"
    estimate_transforms(project, names)
    assert estimation_status(project, "p1", names) == {
        "state": "current", "estimated": 1, "missing": 0,
    }  # fmt: skip
    project.features.debug_every = 5  # does not change the result
    assert estimation_status(project, "p1", names)["state"] == "current"
    project.features.work_width = 800
    assert estimation_status(project, "p1", names)["state"] == "stale"
    project.features.work_width = 2400
    assert estimation_status(project, "p1", names)["state"] == "current"
    (tmp_path / "mask.png").write_bytes((tmp_path / "mask.png").read_bytes() + b" ")
    assert (
        estimation_status(project, "p1", names)["state"] == "stale"
    )  # the file changed
    estimate_transforms(project, names)
    assert estimation_status(project, "p1", names)["state"] == "current"


def test_search_radius_drops_matches_farther_than_the_expected_motion(tmp_path):
    from dataclasses import replace

    from gcp_collimator.features import detect, match_features

    project = _setup(tmp_path)
    folder = project.sources.image_dir
    s = project.features
    mask = load_stable_mask(tmp_path / "mask.png")
    master = detect(folder / "p1" / "a.png", s, mask, False)
    image = detect(folder / "p1" / "b.png", s, mask, True)
    src, _ = match_features(image, master, replace(s, max_shift_px=0))
    near_src, near_dst = match_features(image, master, replace(s, max_shift_px=40))
    assert len(src) > 20 and len(near_src) > 20
    assert np.linalg.norm(near_dst - near_src, axis=1).max() <= 40
    # the true motion here is about 10 px: a radius below it keeps almost nothing
    tiny, _ = match_features(image, master, replace(s, max_shift_px=2))
    assert len(tiny) < len(near_src) // 4
