import json

from gcp_collimator.project import (
    Project,
    export_csv,
    load_project,
    read_observations_csv,
    read_world_csv,
    save_project,
)


def test_json_roundtrip(tmp_path):
    project = Project()
    project.point("D63").world = [1.0, 2.0, 3.0]
    project.point("D63").observations["a.jpg"] = (10.5, 20.25)
    save_project(project, tmp_path / "p.json")
    loaded = load_project(tmp_path / "p.json")
    assert loaded == project


def test_csv_import_export(tmp_path):
    world = tmp_path / "world.csv"
    world.write_text("﻿Label;X;Y;Z;Accuracy\nD63;1;2;3;0.03\n")
    assert read_world_csv(world) == {"D63": [1.0, 2.0, 3.0]}

    obs = tmp_path / "obs.csv"
    obs.write_text(
        "image_label,marker_label,x,y\n"
        "cam01_2026_10_24,D63,1.5,2.5\n"
        "p2_2026_10_24,D63,3.5,4.5\n"
        "zz_unknown,D63,0,0\n"
    )
    names = ["cam01_2026_10_16.jpg", "p2_2026_10_16.JPG"]
    rows, unmatched = read_observations_csv(obs, names, match_regex=r"^([^_]+)_")
    assert rows == [
        ("cam01_2026_10_16.jpg", "D63", 1.5, 2.5),
        ("p2_2026_10_16.JPG", "D63", 3.5, 4.5),
    ]
    assert unmatched == ["zz_unknown"]

    project = Project()
    for name, label, x, y in rows:
        project.point(label).observations[name] = (x, y)
    text = export_csv(project, "markers")
    assert text.splitlines()[0] == "image_name,marker_name,u,v"
    assert "cam01_2026_10_16.jpg,D63,1.500,2.500" in text
    project.point("D63").world = [1.0, 2.0, 3.5]
    project.point("D66")  # no world coordinates: skipped
    assert export_csv(project, "world") == "marker_name,X,Y,Z\nD63,1.0,2.0,3.5\n"


def test_resume_from_project_alone(tmp_path):
    import json

    from PIL import Image

    from gcp_collimator.cli import main

    images = tmp_path / "data" / "images"
    images.mkdir(parents=True)
    Image.new("RGB", (40, 30)).save(images / "a.jpg")
    project = tmp_path / "work" / "gcps.json"
    project.parent.mkdir()

    p = Project()
    p.sources.image_dir = images
    p.point("D63").observations["a.jpg"] = (1.0, 2.0)
    save_project(p, project)
    assert json.loads(project.read_text())["sources"]["image_dir"] == "../data/images"

    out = tmp_path / "out.csv"
    main([str(project), "--export-csv", str(out)])  # resume: no image dir given
    assert "a.jpg,D63,1.000,2.000" in out.read_text()
    assert load_project(project).sources.image_dir == images.resolve()
    assert project.with_suffix(".json.bak").exists()


def test_check_point_flag(tmp_path):
    project = Project()
    project.point("D63").world = [1.0, 2.0, 3.0]
    project.point("K1").check = True
    path = tmp_path / "p.json"
    save_project(project, path)

    data = json.loads(path.read_text())["points"]
    assert data["D63"]["type"] == "control" and data["K1"]["type"] == "check"
    loaded = load_project(path)
    assert (loaded.points["D63"].check, loaded.points["K1"].check) == (False, True)


def test_import_report_explains_skipped_rows(tmp_path):
    from gcp_collimator import Project
    from gcp_collimator.api import merge_imported
    from gcp_collimator.interop import Imported

    rows = [("a.jpg", "P1", 1.0, 2.0), ("b.jpg", "P1", 3.0, 4.0)] + [
        (f"other_{i}.jpg", "P1", 5.0, 6.0) for i in range(6)
    ]
    project = Project()
    first = merge_imported(project, Imported(observations=rows), ["a.jpg", "b.jpg"])
    assert (first.imported, first.kept, first.skipped, first.level) == (2, 0, 6, "note")
    text = " ".join(first.summary())
    assert "6 image coordinates skipped" in text and "6 images are not loaded" in text
    assert "e.g. other_0.jpg" in text and "2 more" in text

    again = merge_imported(project, Imported(observations=rows), ["a.jpg", "b.jpg"])
    assert (again.imported, again.kept) == (0, 2)
    assert "already in the project and left unchanged" in " ".join(again.summary())

    none = merge_imported(Project(), Imported(observations=rows), ["zzz.jpg"])
    assert none.level == "problem" and none.summary()[0].startswith("Nothing imported")


def test_cli_project_type(tmp_path, monkeypatch):
    from flask import Flask

    from gcp_collimator import cli

    monkeypatch.setattr(Flask, "run", lambda *a, **k: None)  # do not serve
    images = tmp_path / "imgs"
    images.mkdir()
    path = tmp_path / "p.json"

    def stored() -> object:
        mode = json.loads(path.read_text())["settings"]["series_mode"]
        return "auto" if mode is None else mode

    cli.main([str(images), "--project", str(path), "--no-browser"])
    assert stored() == "auto"
    cli.main([str(path), "--project-type", "block", "--no-browser"])
    assert stored() is False
    cli.main([str(path), "--no-browser"])  # a stored choice is kept
    assert stored() is False
    cli.main([str(path), "--project-type", "series", "--no-browser"])
    assert stored() is True
    cli.main([str(path), "--project-type", "auto", "--no-browser"])
    assert stored() == "auto"


def test_cli_sets_the_coregistration_model_and_robust_fit(tmp_path, monkeypatch):
    from flask import Flask

    from gcp_collimator import cli

    monkeypatch.setattr(Flask, "run", lambda *a, **k: None)
    (tmp_path / "imgs").mkdir()
    path = tmp_path / "p.json"
    args = [str(tmp_path / "imgs"), "--project", str(path), "--no-browser"]
    cli.main([*args, "--drift-model", "similarity", "--drift-robust", "lmeds"])
    settings = json.loads(path.read_text())["settings"]
    assert settings["transformation"]["markers"]["model"] == "similarity"
    assert settings["transformation"]["markers"]["robust"] == "lmeds"


def test_project_records_the_app_version_and_refuses_a_newer_one(tmp_path):
    import pytest

    from gcp_collimator.project import (
        ProjectVersionError,
        app_version,
    )

    path = tmp_path / "p.json"
    save_project(Project(), path)
    assert json.loads(path.read_text())["app_version"] == app_version()
    load_project(path)  # the same version opens

    data = json.loads(path.read_text())
    data["app_version"] = "0.0.1"  # older: fine
    path.write_text(json.dumps(data))
    load_project(path)
    del data["app_version"]  # files from before the field existed: fine
    path.write_text(json.dumps(data))
    load_project(path)

    data["app_version"] = "999.2.0.dev1"  # newer: refused, and said why
    path.write_text(json.dumps(data))
    with pytest.raises(ProjectVersionError, match=r"999\.2\.0\.dev1.*newer"):
        load_project(path)

    # a command line refuses before it touches the file or its backup
    from gcp_collimator import cli

    before = path.read_text()
    with pytest.raises(SystemExit, match="newer"):
        cli.main([str(path), "--no-browser"])
    assert path.read_text() == before and not (tmp_path / "p.json.bak").exists()
