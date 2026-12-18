"""Image quality: statistics, series-relative scores, rejection."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

cv2 = pytest.importorskip("cv2")

from gcp_collimator.project import Project, Sources, exclude_images  # noqa: E402
from gcp_collimator.quality import (  # noqa: E402
    compute_quality,
    image_metrics,
    quality_scores,
    reject_candidates,
    scores_for,
)


def _scene(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = rng.integers(0, 255, (400, 600), dtype=np.uint8)
    img = cv2.GaussianBlur(img, (0, 0), 1.2)
    return cv2.normalize(img, None, 30, 220, cv2.NORM_MINMAX)


def _make(tmp_path, n_good=10):
    folder = tmp_path / "images" / "p1"
    folder.mkdir(parents=True)
    names = []
    for i in range(n_good):
        Image.fromarray(np.dstack([_scene(i)] * 3)).save(folder / f"good{i}.png")
        names.append(f"p1/good{i}.png")
    base = _scene(99)
    blur = cv2.GaussianBlur(base, (0, 0), 6)  # out of focus
    fog = (base * 0.25 + 170).astype(np.uint8)  # veiled: low contrast, bright
    for tag, img in (("blur", blur), ("fog", fog)):
        Image.fromarray(np.dstack([img] * 3)).save(folder / f"{tag}.png")
        names.append(f"p1/{tag}.png")
    project = Project(sources=Sources(image_dir=tmp_path / "images"))
    return project, names


def test_blurred_and_foggy_images_score_far_below_the_others(tmp_path):
    project, names = _make(tmp_path)
    report = compute_quality(project, names, workers=2)
    assert report.computed == len(names) and not report.failed
    scores = quality_scores(project.quality)
    good = [scores[n].score for n in names if "good" in n]
    # the good ones are alike; the blurred and the veiled ones are far below all of them
    for bad in ("p1/blur.png", "p1/fog.png"):
        assert scores[bad].score < min(good) - 5
    assert scores["p1/blur.png"].worst == "sharp"
    found = {n for n, _ in reject_candidates(project, min(good) - 3)}
    assert found == {"p1/blur.png", "p1/fog.png"}


def test_a_small_series_gets_no_scores_and_metrics_are_plain_numbers(tmp_path):
    project, names = _make(tmp_path, n_good=3)
    compute_quality(project, names, workers=1)
    assert quality_scores(project.quality) == {}  # too few images to know "typical"
    m = image_metrics(tmp_path / "images" / "p1" / "good0.png")
    assert 0 < m["lum_mean"] < 1 and 0 < m["range"] <= 1


def test_rejecting_removes_the_images_and_their_statistics(tmp_path):
    project, names = _make(tmp_path)
    compute_quality(project, names, workers=2)
    scores = quality_scores(project.quality)
    bad = ["p1/blur.png", "p1/fog.png"]
    assert all(scores[n].score < -5 for n in bad)
    keep = {n: s.score for n, s in scores.items() if n not in bad}
    exclude_images(project, bad)
    assert set(bad) <= project.excluded_images
    after = scores_for(project)
    assert not set(bad) & set(after)  # no longer listed
    # the others keep their scores: the removed images stay in the reference population
    assert {n: s.score for n, s in after.items()} == pytest.approx(keep)


def test_statistics_survive_saving(tmp_path):
    from gcp_collimator.project import load_project, save_project

    project, names = _make(tmp_path)
    compute_quality(project, names, workers=2)
    project.quality_reject_below = -2.0
    save_project(project, tmp_path / "p.json")
    back = load_project(tmp_path / "p.json")
    assert back.quality_reject_below == -2.0 and set(back.quality) == set(names)
    assert back.quality["p1/blur.png"]["lap_med_log"] == pytest.approx(
        project.quality["p1/blur.png"]["lap_med_log"], abs=1e-3
    )


def test_quality_command_lists_and_applies(tmp_path, capsys):
    from gcp_collimator.cli import main
    from gcp_collimator.project import load_project, save_project

    project, _ = _make(tmp_path)
    save_project(project, tmp_path / "p.json")
    main(
        ["quality", str(tmp_path / "p.json"), "--reject-below", "-5", "--workers", "2"]
    )
    out = capsys.readouterr().out
    assert "12 image(s) measured" in out and "p1/blur.png" in out
    assert "nothing removed" in out
    assert not load_project(tmp_path / "p.json").excluded_images
    main(["quality", str(tmp_path / "p.json"), "--reject-below", "-5", "--apply"])
    back = load_project(tmp_path / "p.json")
    assert back.excluded_images == {"p1/blur.png", "p1/fog.png"}


def test_images_that_left_the_folder_are_reference_only(tmp_path):
    project, names = _make(tmp_path)
    compute_quality(project, names, workers=2)
    present = [n for n in names if n != "p1/blur.png"]  # the file was moved away
    assert "p1/blur.png" not in scores_for(project, present)
    assert {n for n, _ in reject_candidates(project, -5, names=present)} == {
        "p1/fog.png"
    }
    # ... yet it still shapes what "typical" is: the others keep their scores
    keep = scores_for(project)
    assert {
        n: s.score for n, s in scores_for(project, present).items()
    } == pytest.approx({n: keep[n].score for n in present})
