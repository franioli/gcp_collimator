import re
from pathlib import Path

import pytest

from gcp_collimator.interop import FORMATS, export_text, import_text
from gcp_collimator.project import (
    Project,
    export_csv,
    load_project,
    match_images,
    save_project,
)

SAMPLE = Path(__file__).parent / "data" / "metashape_markers.xml"
SIZES = {"cam01_a.jpg": (6000, 4000), "sub/p2_b.JPG": (6000, 4000)}


def _project() -> Project:
    project = Project()
    project.point("D63").world = [6460.1458, 10872.68, 1975.7364]
    project.point("D63").observations = {
        "cam01_a.jpg": (777.545, 1575.514),
        "sub/p2_b.JPG": (829.073, 1208.043),
    }
    project.point("point 1").observations = {"cam01_a.jpg": (10.0, 20.0)}  # no world
    return project


def test_metashape_reads_real_export():
    got = import_text(SAMPLE.read_text(), "metashape-xml")
    assert got.world["D63"] == [6460.1458, 10872.68, 1975.7364]
    assert "point 12" not in got.world and "disabled" in got.warnings[0]
    assert got.crs.startswith("LOCAL_CS")
    assert ("cam01_canon_rgb_2026_10_24_140000", "D63", 777.544983, 1575.51392) in (
        got.observations
    )
    assert len(got.observations) == 5  # D63 x2, CAMERA x1, point 12 x2


def test_metashape_xml_roundtrip():
    project = _project()
    project.crs = 'LOCAL_CS["Local",LOCAL_DATUM["Local Datum",0],UNIT["metre",1]]'
    out = export_text(project, "metashape-xml", SIZES)
    assert out.warnings == []
    got = import_text(out.text, "metashape-xml")
    assert got.world == {"D63": project.points["D63"].world}  # "point 1" has none
    assert got.crs == project.crs
    rows, unmatched = match_images(got.observations, SIZES)  # labels are file stems
    assert unmatched == []
    assert ("sub/p2_b.JPG", "D63", 829.073, 1208.043) in rows
    assert ("cam01_a.jpg", "point 1", 10.0, 20.0) in rows


def test_metashape_xml_refuses_ambiguous_input():
    project = _project()
    project.point("X").observations = {"other/cam01_a.jpg": (1.0, 2.0)}  # same stem
    sizes = {**SIZES, "other/cam01_a.jpg": (6000, 4000)}
    with pytest.raises(ValueError, match="share the label"):
        export_text(project, "metashape-xml", sizes)
    with pytest.raises(ValueError, match="image size unknown"):
        export_text(_project(), "metashape-xml", {})


def test_metashape_xml_writes_check_points_as_disabled_references():
    project = _project()
    project.points["D63"].check = True
    out = export_text(project, "metashape-xml", SIZES).text
    assert re.findall(r'<reference[^>]*enabled="(\w+)"', out) == ["false"]
    got = import_text(out, "metashape-xml")  # one way: the flag is not read back
    assert got.world == {} and "D63" in got.warnings[0]


def test_metashape_xml_warns_when_crs_is_not_wkt():
    project = _project()
    project.crs = "EPSG:32632"
    out = export_text(project, "metashape-xml", SIZES)
    assert "<reference>EPSG" not in out.text and "not WKT" in out.warnings[0]


def test_metashape_reference_text():
    text = export_text(_project(), "metashape-txt").text
    assert text == "# label\tX\tY\tZ\nD63\t6460.1458\t10872.68\t1975.7364\n"
    assert import_text(text, "metashape-txt").world == {
        "D63": [6460.1458, 10872.68, 1975.7364]
    }
    spaced = import_text("# c\npoint 1;1;2;3\n", "metashape-txt")
    assert spaced.world == {"point 1": [1.0, 2.0, 3.0]}
    with pytest.raises(ValueError, match="line 1"):
        import_text("D63 1 2\n", "metashape-txt")


def test_registry_and_csv_formats():
    project = _project()
    assert export_text(project, "markers-csv").text == export_csv(project, "markers")
    assert import_text("marker_name,X,Y,Z\nA,1,2,3\n", "world-csv").world == {
        "A": [1.0, 2.0, 3.0]
    }
    assert set(FORMATS) >= {"metashape-xml", "metashape-txt"}
    with pytest.raises(ValueError, match="unknown format"):
        export_text(project, "nope")


def test_crs_roundtrip_in_project_json(tmp_path):
    project = Project(crs="EPSG:32632")
    save_project(project, tmp_path / "p.json")
    assert load_project(tmp_path / "p.json").crs == "EPSG:32632"
    save_project(Project(), tmp_path / "q.json")
    assert '"crs": null' in (tmp_path / "q.json").read_text()  # written even when unset


def test_markers_csv_sort_option():
    from gcp_collimator.project import Point, Project

    project = Project()
    project.points["B"] = Point(
        "B", None, {"img2.jpg": (1.0, 2.0), "img1.jpg": (3.0, 4.0)}
    )
    project.points["A"] = Point("A", None, {"img2.jpg": (5.0, 6.0)})
    by_image = export_text(project, "markers-csv").text.splitlines()
    assert by_image == [
        "image_name,marker_name,u,v",
        "img1.jpg,B,3.000,4.000",
        "img2.jpg,A,5.000,6.000",
        "img2.jpg,B,1.000,2.000",
    ]
    by_marker = export_text(project, "markers-csv", options={"sort": "marker"}).text
    assert by_marker.splitlines() == [  # the sort does not move the columns
        "image_name,marker_name,u,v",
        "img2.jpg,A,5.000,6.000",
        "img1.jpg,B,3.000,4.000",
        "img2.jpg,B,1.000,2.000",
    ]
    marker_first = export_text(
        project,
        "markers-csv",
        options={"sort": "marker", "columns": "marker_name, image_name, u, v"},
    ).text
    assert marker_first.splitlines() == [
        "marker_name,image_name,u,v",
        "A,img2.jpg,5.000,6.000",
        "B,img1.jpg,3.000,4.000",
        "B,img2.jpg,1.000,2.000",
    ]
    # more columns, in any order; case does not matter
    project.points["B"].world = [1.5, 2.0, 3.0]
    project.points["B"].check = True
    extra = export_text(
        project,
        "markers-csv",
        options={"columns": "marker_name,x,Z,type,series,source"},
    ).text.splitlines()
    assert extra[0] == "marker_name,X,Z,type,series,source"
    assert extra[1] == "B,1.5,3.0,check,,manual"
    assert extra[2] == "A,,,control,,manual"  # no world coordinates: empty cells
    with pytest.raises(ValueError, match="unknown column 'nope'"):
        export_text(project, "markers-csv", options={"columns": "image_name,nope"})
    with pytest.raises(ValueError):
        export_text(project, "markers-csv", options={"sort": "nope"})
    # the marker-first file reads back: columns are found by name
    back = import_text(marker_first, "markers-csv")
    assert len(back.observations) == 3
