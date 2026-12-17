from PIL import Image

from gcp_collimator.project import Project, load_project
from gcp_collimator.server import Session, create_app


def test_api_roundtrip(tmp_path):
    Image.new("RGB", (40, 30)).save(tmp_path / "a.jpg")
    project_path = tmp_path / "p.json"
    project = Project()
    project.sources.image_dir = tmp_path
    client = create_app(Session(project, project_path)).test_client()

    state = client.get("/api/state").get_json()
    assert state["images"][0] == {
        "name": "a.jpg",
        "width": 40,
        "height": 30,
        "oriented": False,
        "focal": None,
        "series": None,
    }
    assert client.post("/api/points", json={"label": "D63"}).status_code == 200
    r = client.put("/api/points/D63/observations/a.jpg", json={"x": 1.25, "y": 2.5})
    assert r.get_json()["status"]["a.jpg"]["measured"] == [1.25, 2.5]
    assert load_project(project_path).points["D63"].observations == {
        "a.jpg": (1.25, 2.5)
    }

    csv = client.get("/api/export.csv?style=markers").get_data(as_text=True)
    assert "a.jpg,D63,1.250,2.500" in csv
    point = client.get("/api/state").get_json()["points"][0]
    assert point["stats"] == {
        "n_images": 1,
        "reproj_px": None,
        "world_m": None,
        "rms_px": None,
        "max_px": None,
        "angle_deg": None,
        "low_angle": False,
    }
    assert client.get("/api/images/a.jpg").status_code == 200
    assert client.get("/api/images/../p.json").status_code == 404


def test_import_from_ui(tmp_path):
    import io

    images = tmp_path / "imgs"
    images.mkdir()
    Image.new("RGB", (40, 30)).save(images / "cam01_x.jpg")
    project_path = tmp_path / "p.json"
    client = create_app(Session(Project(), project_path)).test_client()
    assert client.get("/api/state").get_json()["images"] == []

    # observations need images first
    obs = b"image_label,marker_label,x,y\ncam01_y,D63,1,2\n"
    r = client.post(
        "/api/import/markers",
        data={"observations": (io.BytesIO(obs), "o.csv")},
        content_type="multipart/form-data",
    )
    assert r.status_code == 400 and "images" in r.get_json()["error"]

    assert client.post(
        "/api/sources/images", json={"path": str(images)}
    ).get_json() == {"n_images": 1}
    assert client.get(f"/api/fs?path={images}").get_json()["n_images"] == 1
    r = client.post(
        "/api/import/markers",
        data={
            "world": (io.BytesIO(b"Label;X;Y;Z\nD63;1;2;3\n"), "w.csv"),
            "observations": (io.BytesIO(obs), "o.csv"),
            "match_regex": "^([^_]+)_",
        },
        content_type="multipart/form-data",
    )
    got = r.get_json()
    assert (got["world"], got["imported"], got["kept"], got["skipped"]) == (1, 1, 0, 0)
    assert got["unmatched"] == [] and got["level"] == "ok"
    assert got["summary"][0] == "1 world coordinates set, 1 image coordinates added."
    saved = load_project(project_path)
    assert saved.points["D63"].observations == {"cam01_x.jpg": (1.0, 2.0)}
    assert saved.sources.image_dir == images.resolve()
    r = client.post("/api/sources/reconstruction", json={"path": str(images)})
    assert r.status_code == 400 and "COLMAP" in r.get_json()["error"]


def test_open_project(tmp_path):
    from gcp_collimator.project import save_project

    images = tmp_path / "imgs"
    images.mkdir()
    Image.new("RGB", (40, 30)).save(images / "a.jpg")
    other = Project()
    other.sources.image_dir = images
    other.sources.reconstruction = tmp_path / "gone"  # moved / deleted
    other.point("D63").observations["a.jpg"] = (1.0, 2.0)
    save_project(other, tmp_path / "other.json")

    session = Session(Project(), tmp_path / "first.json")
    client = create_app(session).test_client()
    r = client.post("/api/project/open", json={"path": str(tmp_path / "other.json")})
    body = r.get_json()
    assert body["n_images"] == 1 and body["n_points"] == 1
    assert body["warnings"] == [f"reconstruction not found: {tmp_path / 'gone'}"]
    state = client.get("/api/state").get_json()
    assert state["project_path"] == str(tmp_path / "other.json")
    assert (tmp_path / "other.json.bak").exists()
    # edits now go to the opened file
    client.put("/api/points/D63/observations/a.jpg", json={"x": 5, "y": 6})
    assert load_project(tmp_path / "other.json").points["D63"].observations == {
        "a.jpg": (5.0, 6.0)
    }
    r = client.post("/api/project/open", json={"path": str(tmp_path / "nope.json")})
    assert r.status_code == 400
    listing = client.get(f"/api/fs?path={tmp_path}&json=1").get_json()
    assert "other.json" in listing["files"]


def test_delete_point(tmp_path):
    Image.new("RGB", (40, 30)).save(tmp_path / "a.jpg")
    project = Project()
    project.sources.image_dir = tmp_path
    client = create_app(Session(project, tmp_path / "p.json")).test_client()
    for label in ("D63", "D66"):
        client.post("/api/points", json={"label": label})
    client.put("/api/points/D63/observations/a.jpg", json={"x": 1, "y": 2})
    assert client.delete("/api/points/D63").status_code == 200
    assert [p["label"] for p in client.get("/api/state").get_json()["points"]] == [
        "D66"
    ]
    assert list(load_project(tmp_path / "p.json").points) == ["D66"]


def test_export_save_dialog(tmp_path, monkeypatch):
    from gcp_collimator import native_dialog

    Image.new("RGB", (40, 30)).save(tmp_path / "a.jpg")
    project = Project()
    project.sources.image_dir = tmp_path
    client = create_app(Session(project, tmp_path / "p.json")).test_client()
    client.post("/api/points", json={"label": "D63"})
    client.put("/api/points/D63/observations/a.jpg", json={"x": 1, "y": 2})

    chosen = tmp_path / "out" / "mine.csv"
    chosen.parent.mkdir()
    asked = {}

    def fake(start, name, title):
        asked.update(start=start, name=name)
        return chosen

    monkeypatch.setattr(native_dialog, "pick_save", fake)
    r = client.post("/api/export/save", json={"style": "markers"}).get_json()
    assert r == {"path": str(chosen), "folder": str(chosen.parent), "warnings": []}
    assert asked["name"] == "p_markers.csv"
    assert chosen.read_text().splitlines() == [
        "image_name,marker_name,u,v",
        "a.jpg,D63,1.000,2.000",
    ]
    # cancelled dialog: nothing written, no error
    monkeypatch.setattr(native_dialog, "pick_save", lambda *a: None)
    assert client.post("/api/export/save", json={"style": "world"}).get_json() == {
        "path": None
    }

    # no desktop: clear error, so the UI falls back to a download
    def no_desktop(*a):
        raise RuntimeError("no native dialog available")

    monkeypatch.setattr(native_dialog, "pick_save", no_desktop)
    assert client.post("/api/export/save", json={"style": "markers"}).status_code == 400
    assert client.post("/api/export/save", json={"style": "bad"}).status_code == 400


def test_save_dialog_command(monkeypatch):
    from pathlib import Path

    from gcp_collimator import native_dialog

    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setenv("XDG_CURRENT_DESKTOP", "KDE")
    monkeypatch.setattr(native_dialog.sys, "platform", "linux")
    monkeypatch.setattr(native_dialog.shutil, "which", lambda n: "/usr/bin/" + n)
    cmd = native_dialog._command(Path("/data/x_markers.csv"), "t", "save")
    assert cmd[:3] == ["kdialog", "--getsavefilename", "/data/x_markers.csv"]
    monkeypatch.setenv("XDG_CURRENT_DESKTOP", "GNOME")
    cmd = native_dialog._command(Path("/data/x_markers.csv"), "t", "save")
    assert cmd[0] == "zenity" and "--save" in cmd and "--confirm-overwrite" in cmd


def test_check_point_toggle(tmp_path):
    project_path = tmp_path / "p.json"
    client = create_app(Session(Project(), project_path)).test_client()
    client.post("/api/points", json={"label": "D63"})
    assert client.get("/api/state").get_json()["points"][0]["check"] is False

    r = client.patch("/api/points/D63", json={"check": True})
    assert r.get_json()["check"] is True
    assert load_project(project_path).points["D63"].check
    summary = client.get("/api/state").get_json()["summary"]
    assert (summary["control"]["n_points"], summary["check"]["n_points"]) == (0, 1)
    assert client.patch("/api/points/nope", json={"check": True}).status_code == 404


def test_formats_export_and_import_of_other_software(tmp_path):
    import io
    from pathlib import Path

    images = tmp_path / "imgs"
    images.mkdir()
    Image.new("RGB", (40, 30)).save(images / "cam01_x.jpg")
    project = Project()
    project.sources.image_dir = images
    client = create_app(Session(project, tmp_path / "p.json")).test_client()

    names = {f["name"] for f in client.get("/api/formats").get_json()}
    assert {"metashape-xml", "metashape-txt", "markers-csv"} <= names

    client.post("/api/points", json={"label": "D63", "world": [1.5, 2.5, 3.5]})
    client.put("/api/points/D63/observations/cam01_x.jpg", json={"x": 5, "y": 6})
    assert client.put("/api/crs", json={"crs": "EPSG:32632"}).get_json() == {
        "crs": "EPSG:32632"
    }
    r = client.get("/api/export?format=metashape-xml")
    assert "metashape_markers.xml" in r.headers["Content-Disposition"]
    assert "not WKT" in r.headers["X-Export-Warnings"]
    xml = r.get_data(as_text=True)
    assert 'label="cam01_x"' in xml and 'width="40"' in xml

    # the old CSV route still works, and an unknown format is a clean 400
    assert "D63,1.5,2.5,3.5" in client.get("/api/export.csv?style=world").get_data(
        as_text=True
    )
    assert client.get("/api/export?format=nope").status_code == 400

    # import the XML into a fresh session of the same images
    other = create_app(Session(Project(), tmp_path / "q.json"))
    other_client = other.test_client()
    other_client.post("/api/sources/images", json={"path": str(images)})
    r = other_client.post(
        "/api/import/markers",
        data={"other": (io.BytesIO(xml.encode()), "m.xml"), "format": "metashape-xml"},
        content_type="multipart/form-data",
    )
    assert r.get_json()["world"] == 1 and r.get_json()["imported"] == 1
    point = other_client.get("/api/state").get_json()["points"][0]
    assert point["world"] == [1.5, 2.5, 3.5]
    assert point["observations"]["cam01_x.jpg"] == {"x": 5.0, "y": 6.0}
    assert Path(tmp_path / "q.json").exists()


def test_delete_several_points_at_once(tmp_path):
    project_path = tmp_path / "p.json"
    client = create_app(Session(Project(), project_path)).test_client()
    for label in ("A", "B", "C", "D"):
        client.post("/api/points", json={"label": label})
    r = client.post("/api/points/delete", json={"labels": ["A", "C", "nope"]})
    assert r.get_json() == {"removed": 2}
    assert sorted(load_project(project_path).points) == ["B", "D"]
    assert [p["label"] for p in client.get("/api/state").get_json()["points"]] == [
        "B",
        "D",
    ]


def test_report_download(tmp_path):
    from gcp_collimator.project import Project
    from gcp_collimator.server import Session, create_app

    project = Project()
    project.sources.image_dir = tmp_path
    client = create_app(Session(project, tmp_path / "p.json")).test_client()
    client.post("/api/points", json={"label": "D63"})
    r = client.get("/api/report.csv")
    assert r.status_code == 200 and r.mimetype == "text/csv"
    assert 'filename="p_report.csv"' in r.headers["Content-Disposition"]
    assert r.get_data(as_text=True).startswith("label,role,n_images,")


def test_series_detail_and_epoch_review(tmp_path):
    from gcp_collimator.project import Match

    for key in ("p2", "p3"):
        (tmp_path / key).mkdir()
        for i in range(2):
            Image.new("RGB", (40, 30)).save(tmp_path / key / f"{i}.jpg")
    project = Project()
    project.sources.image_dir = tmp_path
    a, b = project.point("A"), project.point("B")
    a.observations["p2/0.jpg"] = (1.0, 2.0)
    b.observations["p3/0.jpg"] = (3.0, 4.0)  # measured in p3 only
    a.matches["p2/1.jpg"] = Match(uv=(1.5, 2.5), status="pending")
    b.matches["p2/1.jpg"] = Match(uv=(5.0, 6.0), status="pending")
    client = create_app(Session(project, tmp_path / "p.json")).test_client()

    got = client.get("/api/series/p2").get_json()
    assert got["n"] == 2 and got["master"] is None
    points = {p["label"]: p for p in got["points"]}
    assert points["A"]["reference"] == "p2/0.jpg" and points["A"]["pending"] == 1
    assert points["B"]["reference"] is None and points["B"]["measured"] == 0
    assert {(m["label"], m["image"]) for m in got["pending"]} == {
        ("A", "p2/1.jpg"),
        ("B", "p2/1.jpg"),
    }
    assert next(i for i in got["images"] if i["name"] == "p2/1.jpg")["pending"] == 2
    assert client.get("/api/series/nope").status_code == 404

    # one call accepts the matches of several points in one image
    items = [{"label": "A", "image": "p2/1.jpg"}, {"label": "B", "image": "p2/1.jpg"}]
    r = client.post("/api/match/review", json={"items": items, "status": "accepted"})
    assert r.status_code == 200
    assert client.get("/api/series/p2").get_json()["pending"] == []
    assert project.points["B"].observations["p2/1.jpg"] == (5.0, 6.0)
    bad = [{"label": "A", "image": "p3/1.jpg"}]
    r = client.post("/api/match/review", json={"items": bad, "status": "rejected"})
    assert r.status_code == 404


def test_series_detail_drift_scores_and_valid_json(tmp_path):
    from gcp_collimator.project import Match, Point

    for key in ("p2", "p3"):
        (tmp_path / key).mkdir()
        for i in range(3):
            Image.new("RGB", (40, 30)).save(tmp_path / key / f"{i}.jpg")
    project = Project()
    project.sources.image_dir = tmp_path
    # two markers seen in the first and in the second image, shifted by (+5, -2);
    # no master: the first image with a marker is the reference
    for label, (x, y) in {"A": (10.0, 10.0), "B": (20.0, 15.0)}.items():
        point = project.points[label] = Point(label)
        point.observations["p2/0.jpg"] = (x, y)
        point.observations["p2/1.jpg"] = (x + 5, y - 2)
    # a match with no peak ratio (NaN is not valid JSON) and one with both values
    project.points["A"].matches["p2/2.jpg"] = Match(
        uv=(1.0, 1.0), status="pending", score=0.7, peak_ratio=float("nan")
    )
    project.points["B"].matches["p2/2.jpg"] = Match(
        uv=(1.0, 1.0), status="pending", score=0.9, peak_ratio=1.8
    )
    client = create_app(Session(project, tmp_path / "p.json")).test_client()
    r = client.get("/api/series/p2")
    assert b"NaN" not in r.get_data()
    got = r.get_json()
    assert got["reference"] == "p2/0.jpg" and got["master"] is None
    rows = {i["name"]: i for i in got["images"]}
    drift = rows["p2/1.jpg"]["drift"]
    assert drift["kind"] == "translation" and drift["n"] == 2
    assert drift["matrix"][2:6:3] == [-5.0, 2.0]  # tx, ty: image -> reference
    assert rows["p2/0.jpg"]["drift"] is None  # the reference itself
    assert rows["p2/2.jpg"]["drift"] is None  # no marker measured there
    # the weakest match of the image; the missing ratio is ignored
    assert rows["p2/2.jpg"]["score"] == 0.7 and rows["p2/2.jpg"]["ratio"] == 1.8
    assert rows["p2/1.jpg"]["score"] is None  # measured by hand: no score


def test_world_coordinates_edit_without_reconstruction(tmp_path):
    Image.new("RGB", (40, 30)).save(tmp_path / "a.jpg")
    project_path = tmp_path / "p.json"
    project = Project()
    project.sources.image_dir = tmp_path
    project.point("D63")
    client = create_app(Session(project, project_path)).test_client()

    r = client.patch("/api/points/D63", json={"world": [1.5, 2.0, -3.25]})
    assert r.status_code == 200
    assert project.points["D63"].world == [1.5, 2.0, -3.25]
    assert load_project(project_path).points["D63"].world == [1.5, 2.0, -3.25]

    assert client.patch("/api/points/D63", json={"world": [1, 2]}).status_code == 400
    assert (
        client.patch("/api/points/D63", json={"world": ["a", 1, 2]}).status_code == 400
    )
    assert project.points["D63"].world == [1.5, 2.0, -3.25]  # unchanged

    assert client.patch("/api/points/D63", json={"world": None}).status_code == 200
    assert project.points["D63"].world is None
    assert client.patch("/api/points/D63", json={"check": True}).status_code == 200
    assert project.points["D63"].check is True


def test_world_import_preview_lists_changes(tmp_path):
    import io

    Image.new("RGB", (40, 30)).save(tmp_path / "a.jpg")
    project = Project()
    project.sources.image_dir = tmp_path
    project.point("D63").world = [1.0, 2.0, 3.0]
    project.point("D66")
    client = create_app(Session(project, tmp_path / "p.json")).test_client()
    world = b"Label;X;Y;Z\nD63;1.5;2;3\nD66;4;5;6\nD68;7;8;9\n"
    r = client.post(
        "/api/import/markers",
        data={"world": (io.BytesIO(world), "w.csv"), "preview": "true"},
        content_type="multipart/form-data",
    )
    got = r.get_json()
    assert got["changed"] == {"D63": {"old": [1.0, 2.0, 3.0], "new": [1.5, 2.0, 3.0]}}
    assert got["new"] == ["D66", "D68"] and got["unchanged"] == 0
    assert project.points["D63"].world == [1.0, 2.0, 3.0]  # nothing saved
    assert "D68" not in project.points


def test_export_per_series(tmp_path, monkeypatch):
    from gcp_collimator import native_dialog

    for key in ("p2", "p3"):
        (tmp_path / key).mkdir()
        Image.new("RGB", (40, 30)).save(tmp_path / key / "0.jpg")
        Image.new("RGB", (40, 30)).save(tmp_path / key / "1.jpg")
    project = Project()
    project.sources.image_dir = tmp_path
    project.point("A").observations["p2/0.jpg"] = (1.0, 2.0)
    project.point("A").observations["p3/1.jpg"] = (3.0, 4.0)
    project.point("A").world = [10.0, 20.0, 30.0]
    client = create_app(Session(project, tmp_path / "p.json")).test_client()

    csv = client.get("/api/export?format=markers-csv&series=p3").get_data(as_text=True)
    assert "p3/1.jpg,A,3.000,4.000" in csv and "p2/0.jpg" not in csv
    assert client.get("/api/export?format=markers-csv&series=nope").status_code == 404

    chosen = tmp_path / "markers.csv"
    monkeypatch.setattr(native_dialog, "pick_save", lambda *a: chosen)
    r = client.post(
        "/api/export/save", json={"format": "markers-csv", "series": "each"}
    )
    got = r.get_json()
    assert sorted(got["files"]) == sorted(
        [str(tmp_path / "markers_p2.csv"), str(tmp_path / "markers_p3.csv")]
    )
    assert "p2/0.jpg,A" in (tmp_path / "markers_p2.csv").read_text()
    assert "p3/1.jpg,A" not in (tmp_path / "markers_p2.csv").read_text()


def test_export_extension_follows_the_format():
    from pathlib import Path

    from gcp_collimator.server import with_export_extension

    assert with_export_extension(Path("m.csv"), ".xml") == Path("m.xml")
    assert with_export_extension(Path("m"), ".xml") == Path("m.xml")
    assert with_export_extension(Path("belvedere.v2"), ".txt") == Path(
        "belvedere.v2.txt"
    )
    assert with_export_extension(Path("m.xml"), ".xml") == Path("m.xml")


def test_export_sort_option(tmp_path):
    Image.new("RGB", (40, 30)).save(tmp_path / "a.jpg")
    project = Project()
    project.sources.image_dir = tmp_path
    project.point("D63").observations["a.jpg"] = (1.0, 2.0)
    client = create_app(Session(project, tmp_path / "p.json")).test_client()
    default = client.get("/api/export?format=markers-csv").get_data(as_text=True)
    assert default.startswith("image_name,marker_name")
    cols = "marker_name,image_name,u"
    marker = client.get(f"/api/export?format=markers-csv&columns={cols}").get_data(
        as_text=True
    )
    assert marker.startswith("marker_name,image_name,u\n")
    assert client.get("/api/export?format=markers-csv&columns=nope").status_code == 400
    assert client.get("/api/export?format=markers-csv&sort=nope").status_code == 400
    options = {
        o["name"]: o
        for f in client.get("/api/formats").get_json()
        if f["name"] == "markers-csv"
        for o in f["options"]
    }
    assert list(options) == ["columns", "sort"]  # the columns come first
    assert options["sort"]["default"] == "image"
    assert options["columns"]["kind"] == "columns"
    assert options["columns"]["default"] == "image_name,marker_name,u,v"
    assert "X" in [value for value, _ in options["columns"]["choices"]]


def test_save_dialog_offers_the_format_extension(monkeypatch):
    from pathlib import Path

    from gcp_collimator import native_dialog

    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setenv("XDG_CURRENT_DESKTOP", "KDE")
    monkeypatch.setattr(native_dialog.shutil, "which", lambda name: name)
    xml = native_dialog._command(Path("/tmp/a.xml"), "Export", "save", ".xml")
    assert "*.xml|XML file" in xml
    default = native_dialog._command(Path("/tmp/a.csv"), "Export", "save")
    assert "*.csv|CSV file" in default


def test_open_project_from_a_newer_version_is_refused(tmp_path):
    import json

    other = tmp_path / "newer.json"
    other.write_text(
        json.dumps(
            {"version": 1, "app_version": "999.0.0", "sources": {}, "points": {}}
        )
    )
    client = create_app(Session(Project(), tmp_path / "p.json")).test_client()
    r = client.post("/api/project/open", json={"path": str(other)})
    assert r.status_code == 400
    assert "999.0.0" in r.get_json()["error"] and "newer" in r.get_json()["error"]
    assert not (tmp_path / "newer.json.bak").exists()  # nothing was backed up or saved


def test_match_request_validates_the_existing_option(tmp_path):
    Image.new("RGB", (40, 30)).save(tmp_path / "a.jpg")
    project = Project()
    project.sources.image_dir = tmp_path
    client = create_app(Session(project, tmp_path / "p.json")).test_client()
    r = client.post("/api/match", json={"mode": "series", "existing": "nope"})
    assert r.status_code == 400 and "existing" in r.get_json()["error"]


def test_remove_projections_of_points_in_images(tmp_path):
    from gcp_collimator.project import Match, Point

    for i in range(3):
        Image.new("RGB", (40, 30)).save(tmp_path / f"{i}.jpg")
    project = Project()
    project.sources.image_dir = tmp_path
    for label in ("A", "B"):
        point = project.points[label] = Point(label, [1.0, 2.0, 3.0])
        for i in range(3):
            point.observations[f"{i}.jpg"] = (float(i), 1.0)
        point.matches["1.jpg"] = Match(uv=(1.0, 1.0), status="accepted")
    client = create_app(Session(project, tmp_path / "p.json")).test_client()

    r = client.post(
        "/api/projections/remove", json={"labels": ["A"], "images": ["1.jpg", "2.jpg"]}
    )
    assert r.get_json() == {"measurements": 2, "matches": 1}
    assert sorted(project.points["A"].observations) == ["0.jpg"]
    assert project.points["A"].matches == {}
    assert len(project.points["B"].observations) == 3  # the other point is untouched
    assert project.points["A"].world == [1.0, 2.0, 3.0]  # the point stays

    # an unknown point: an error, and nothing is removed
    r = client.post(
        "/api/projections/remove", json={"labels": ["B", "nope"], "images": ["0.jpg"]}
    )
    assert r.status_code == 404
    assert "0.jpg" in project.points["B"].observations


def test_demo_formats_have_the_fields_the_app_reads(tmp_path):
    """The static demo answers /api/formats itself: keep its shape like the server's."""
    import re
    from pathlib import Path

    demo = (Path(__file__).parents[1] / "demo" / "demo.js").read_text()
    block = demo[demo.index("const DEMO_FORMATS") : demo.index("async function route")]
    client = create_app(Session(Project(), tmp_path / "p.json")).test_client()
    server_keys = set(client.get("/api/formats").get_json()[0])
    for name in re.findall(r'name: "([a-z-]+)", label: "[^"]*", coords:', block):
        entry = block[block.index(f'name: "{name}"') :].split("\n  { name:")[0]
        missing = [k for k in server_keys if not re.search(rf"\b{k}:", entry)]
        assert not missing, f"demo format {name} lacks {missing}"
