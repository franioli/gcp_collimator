"""Project file format 2 (plans/PLAN_COREGISTRATION.md section 7)."""

import json

import pytest

from gcp_collimator.project import (
    Drift,
    Match,
    Point,
    Project,
    load_project,
    project_from_dict,
    project_to_dict,
    save_project,
)

MASTER, IMG = "p2/a.jpg", "p2/b.jpg"


def _project() -> Project:
    project = Project(crs="EPSG:7791", series_masters={"p2": MASTER})
    project.drift_model, project.drift_robust = "similarity", "lmeds"
    project.points["D63"] = Point(
        "D63",
        [1.0, 2.0, 3.0],
        {
            MASTER: (845.123456, 1210.5),
            IMG: (846.0, 1211.0),
            "p2/c.jpg": (847.0, 1212.0),
            "p2/e.jpg": (848.0, 1213.0),
        },
        matches={
            "p2/c.jpg": Match(
                (847.0, 1212.0), "accepted", 0.91, 2.5, 4.0, MASTER, "series/robust"
            ),
            "p2/d.jpg": Match(
                (800.0, 900.0),
                "pending",
                0.5,
                1.6,
                3.6,
                MASTER,
                "series/robust",
                reason="far",
            ),
            "p2/e.jpg": Match((850.0, 1210.0), "rejected", 0.4, 1.1, 2.0, MASTER),
        },
        corrected={"p2/e.jpg"},
    )
    project.transforms[IMG] = Drift(
        "similarity",
        [1, 0, -14.1, 0, 1, -3.3, 0, 0, 1],
        3,
        3,
        0.01,
        "lmeds",
        None,
        ["minimal"],
    )
    return project


def test_v2_roundtrip_keeps_sources_candidates_and_transforms(tmp_path):
    path = tmp_path / "p.json"
    save_project(_project(), path)
    data = json.loads(path.read_text())
    assert (
        data["version"] == 2
        and data["settings"]["transformation"]["markers"]["model"] == "similarity"
    )
    point = data["points"]["D63"]
    assert {m["source"] for m in point["measurements"].values()} == {
        "manual",
        "match",
        "corrected",
    }
    assert point["measurements"]["p2/c.jpg"]["score"] == 0.91
    assert set(point["candidates"]) == {
        "p2/d.jpg",
        "p2/e.jpg",
    }  # not the accepted match
    assert data["series"]["p2"]["transforms"][IMG]["matrix"][0] == [1, 0, -14.1]

    back = load_project(path)
    p = back.points["D63"]
    assert p.observations[MASTER] == (845.1235, 1210.5)  # 4 decimals
    assert p.corrected == {"p2/e.jpg"}
    assert (
        p.matches["p2/c.jpg"].status == "accepted"
        and p.matches["p2/c.jpg"].uv == p.observations["p2/c.jpg"]
    )
    assert (
        p.matches["p2/d.jpg"].status == "pending"
        and p.matches["p2/d.jpg"].reason == "far"
    )
    assert back.series_masters == {"p2": MASTER}
    assert (back.drift_model, back.drift_robust) == ("similarity", "lmeds")
    assert back.transforms[IMG] == _project().transforms[IMG]


def test_a_record_is_one_line_and_the_file_is_plain_json(tmp_path):
    path = tmp_path / "p.json"
    save_project(_project(), path)
    lines = path.read_text().splitlines()
    assert any(line.strip().startswith('"p2/d.jpg": {"x": 800.0') for line in lines)
    assert (
        sum('"matrix"' in line for line in lines) == 1
    )  # the whole transform on one line
    assert json.loads("\n".join(lines))["format"] == "gcp-collimator project"


def test_v1_file_loads_and_is_written_as_v2(tmp_path):
    v1 = {
        "version": 1,
        "series_masters": {"p2": MASTER},
        "drift_model": "translation",
        "drift": {
            IMG: {
                MASTER: {"kind": "translation", "matrix": [1, 0, 1, 0, 1, 1, 0, 0, 1]}
            }
        },
        "points": {
            "A": {
                "world": None,
                "check": True,
                "observations": {
                    MASTER: {"x": 1.5, "y": 2.5},
                    IMG: {"x": 3.0, "y": 4.0},
                },
                "matches": {
                    IMG: {
                        "x": 3.0,
                        "y": 4.0,
                        "status": "accepted",
                        "score": 0.9,
                        "peak_ratio": 2.0,
                        "snr": None,
                        "reference": MASTER,
                        "method": "m",
                        "flags": [],
                        "reason": "",
                    }
                },
            }
        },
    }
    project = project_from_dict(v1)
    assert project.drift == {}  # the tracking drift is not kept
    assert project.drift_model == "translation" and project.series_masters == {
        "p2": MASTER
    }
    a = project.points["A"]
    assert a.check and a.matches[IMG].status == "accepted"
    again = project_from_dict(json.loads(json.dumps(project_to_dict(project))))
    assert again.points["A"].matches[IMG].uv == (3.0, 4.0) and again.points["A"].check


def test_a_newer_format_is_refused():
    with pytest.raises(ValueError, match="unsupported project version"):
        project_from_dict({"version": 3})


def test_csv_source_column_says_corrected_without_a_score():
    from gcp_collimator.project import export_csv

    p = _project()
    csv_text = export_csv(p, "markers", columns="image_name,marker_name,source,score")
    rows = {r.split(",")[0]: r.split(",") for r in csv_text.splitlines()[1:]}
    assert rows["p2/e.jpg"][2:] == ["corrected", ""]
    assert rows["p2/c.jpg"][2] == "match" and rows[MASTER][2] == "manual"


def test_every_parameter_is_written_even_when_unused(tmp_path):
    path = tmp_path / "p.json"
    save_project(Project(), path)
    data = json.loads(path.read_text())
    assert data["crs"] is None and data["excluded_images"] == []
    assert data["points"] == {} and data["series"] == {}
    t = data["settings"]["transformation"]
    assert data["settings"]["series_mode"] is None
    assert data["settings"]["quality"] == {"reject_below": -1.5}
    assert t["source"] == "off"  # a new project estimates no transformation
    assert t["markers"] == {
        "model": "auto",
        "robust": "exhaustive",
        "tolerance_px": 3.0,
    }
    assert t["features"]["method"] == "sift" and t["features"]["debug_every"] == 0
    project = Project()
    project.points["A"] = Point("A")
    project.series_masters["p2"] = MASTER
    save_project(project, path)
    data = json.loads(path.read_text())
    assert data["points"]["A"] == {
        "world": None, "type": "control", "measurements": {}, "candidates": {}
    }  # fmt: skip
    assert data["series"]["p2"] == {
        "master": MASTER,
        "reference": None,
        "mask": None,
        "estimated_with": None,
        "quality": {},
        "transforms": {},
    }
    assert load_project(path).series_masters == {"p2": MASTER}


def test_excluded_images_survive_saving_and_loading(tmp_path):
    path = tmp_path / "p.json"
    project = Project(
        excluded_images={"p2/gone.jpg", "p2/other.jpg"}
    )  # files may be missing
    save_project(project, path)
    assert load_project(path).excluded_images == {"p2/gone.jpg", "p2/other.jpg"}
    save_project(load_project(path), path)  # what every start of the app does
    assert json.loads(path.read_text())["excluded_images"] == [
        "p2/gone.jpg",
        "p2/other.jpg",
    ]


def test_format_command_normalises_a_file_and_checks_it(tmp_path, capsys):
    import pytest

    from gcp_collimator import cli

    path = tmp_path / "p.json"
    save_project(_project(), path)
    data = json.loads(path.read_text())
    path.write_text(json.dumps(data))  # one long line: valid JSON, not formatted
    with pytest.raises(SystemExit):
        cli.main(["format", str(path), "--check"])
    assert path.read_text().count("\n") == 0  # --check changed nothing
    cli.main(["format", str(path)])
    assert path.read_text().count("\n") > 10 and (tmp_path / "p.json.bak").exists()
    assert load_project(path).points["D63"].corrected == {"p2/e.jpg"}
    cli.main(["format", str(path), "--check"])
    assert "already formatted" in capsys.readouterr().out


def test_transformation_settings_masks_and_feature_transforms_roundtrip(tmp_path):
    project = _project()
    project.transform_source = "features"
    project.features.method, project.features.work_width = "orb", 1600
    project.features.debug_every = 10
    mask = tmp_path / "masks" / "p2.png"
    project.series_masks["p2"] = mask
    project.transforms[IMG] = Drift(
        "homography", [1, 0, -14.1, 0, 1, -3.3, 1e-8, 0, 1], 690, 663, 1.1, "magsac",
        None, [], "features", "orb", 0.62,
    )  # fmt: skip
    path = tmp_path / "p.json"
    save_project(project, path)
    data = json.loads(path.read_text())
    assert data["series"]["p2"]["mask"] == "masks/p2.png"  # relative to the project
    back = load_project(path)
    assert back.transform_source == "features" and back.features == project.features
    assert back.series_masks["p2"] == mask.resolve()
    assert (
        back.transforms[IMG].coverage == 0.62
        and back.transforms[IMG].source == "features"
    )


def test_files_without_the_transformation_block_keep_using_the_markers(tmp_path):
    old = {
        "version": 2,
        "settings": {
            "coregistration_model": "similarity",
            "coregistration_robust": "lmeds",
            "coregistration_tolerance_px": 2.0,
        },
        "points": {},
    }
    back = project_from_dict(old)
    assert back.transform_source == "markers"
    assert (back.drift_model, back.drift_robust, back.drift_tolerance_px) == (
        "similarity", "lmeds", 2.0,
    )  # fmt: skip
    assert project_from_dict({"version": 1, "points": {}}).transform_source == "markers"
    assert Project().transform_source == "off"
