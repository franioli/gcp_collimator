"""Agisoft Metashape: markers XML (world + image projections) and reference text.

Both directions live here so the conventions are stated once.

Pixel convention: Metashape's image origin is the centre of the top-left pixel,
with coordinates (0.5, 0.5) (Pro manual 2.1, "Camera models"), the same as the
project's COLMAP convention, so `PIXEL_OFFSET` is 0.

What Metashape needs in the markers XML was established by importing test files
(Metashape 2.1); see `plans/PLAN_FORMATS.md` §3.1. In short: sensors with `id`,
`label`, `type` and `resolution`, a `sensor_id` on every camera, and camera
labels equal to the image file stems (cameras are matched by label, the ids in
the file are arbitrary). Importing the file replaces all markers of the chunk,
and without a CRS in the file the chunk CRS is reset to Local.

Check points: `Point.check` is written as a disabled reference. Reading does not
bring it back: disabled references are skipped with a warning, because they can
also be markers that were never surveyed (see `plans/PLAN_FORMATS.md` section 8).
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from pathlib import Path

from ..project import Project
from .base import Exported, ImageSizes, Imported, unique_labels

PIXEL_OFFSET = 0.0
XML_VERSION = "1.2.0"
_WKT = re.compile(
    r"^\s*(PROJCS|GEOGCS|GEOCCS|COMPD_CS|LOCAL_CS|PROJCRS|GEOGCRS|COMPOUNDCRS|ENGCRS|"
    r"GEODCRS|BOUNDCRS)\s*\["
)


def _few(labels: list[str], n: int = 5) -> str:
    return ", ".join(labels[:n]) + (
        f" and {len(labels) - n} more" if len(labels) > n else ""
    )


def write_xml(project: Project, image_sizes: ImageSizes) -> Exported:
    """Markers XML for File > Import > Import Markers.

    One generic sensor per image size; cameras only for images with
    measurements, labelled by file stem. Points without world coordinates get
    no `<reference>`, points without measurements no projections. Check points
    are written with a disabled reference (`enabled="false"`): Metashape keeps
    their coordinates and projections and lists them as check points.

    Raises:
        ValueError: Two images share a stem, or an image size is unknown.
    """
    names = sorted({n for p in project.points.values() for n in p.observations})
    labels = unique_labels(names, lambda n: Path(n).stem)
    missing = [n for n in names if n not in image_sizes]
    if missing:
        raise ValueError(
            f"image size unknown for {_few(missing)}: the image folder is needed"
        )
    sizes = sorted({tuple(image_sizes[n]) for n in names})
    sensor_id = {s: i for i, s in enumerate(sizes)}
    camera_id = {n: str(i) for i, n in enumerate(names)}

    doc = ET.Element("document", version=XML_VERSION)
    chunk = ET.SubElement(doc, "chunk", label="Chunk 1", enabled="true")
    sensors = ET.SubElement(chunk, "sensors")
    for (w, h), i in sensor_id.items():
        s = ET.SubElement(
            sensors, "sensor", id=str(i), label=f"gcp-collimator {w}x{h}", type="frame"
        )
        ET.SubElement(s, "resolution", width=str(w), height=str(h))
    cameras = ET.SubElement(chunk, "cameras")
    for n in names:
        ET.SubElement(
            cameras,
            "camera",
            id=camera_id[n],
            sensor_id=str(sensor_id[tuple(image_sizes[n])]),
            label=labels[n],
        )
    markers = ET.SubElement(chunk, "markers")
    projections = ET.SubElement(
        ET.SubElement(ET.SubElement(chunk, "frames"), "frame", id="0"), "markers"
    )
    for i, p in enumerate(project.points.values()):
        m = ET.SubElement(markers, "marker", id=str(i), label=p.label)
        if p.world is not None:
            x, y, z = (repr(float(v)) for v in p.world)
            # a disabled reference is Metashape's check point (Reference pane)
            enabled = "false" if p.check else "true"
            ET.SubElement(m, "reference", x=x, y=y, z=z, enabled=enabled)
        proj = ET.SubElement(projections, "marker", marker_id=str(i))
        for n, (u, v) in sorted(p.observations.items()):
            ET.SubElement(
                proj,
                "location",
                camera_id=camera_id[n],
                pinned="true",
                x=f"{u + PIXEL_OFFSET:.5f}",
                y=f"{v + PIXEL_OFFSET:.5f}",
            )

    warnings = []
    if project.crs and _WKT.match(project.crs):
        ET.SubElement(chunk, "reference").text = project.crs.strip()
    elif project.crs:
        warnings.append(
            f"CRS {project.crs!r} is not WKT and was not written: Metashape will "
            "reset the chunk CRS to Local on import; set it in the Reference settings"
        )
    ET.indent(doc)
    text = ET.tostring(doc, encoding="unicode", xml_declaration=False)
    return Exported('<?xml version="1.0" encoding="UTF-8"?>\n' + text + "\n", warnings)


def read_xml(text: str) -> Imported:
    """Read markers and projections from a Metashape markers (or project) XML.

    World coordinates come from enabled references only: disabled ones are
    check points or unsurveyed markers with arbitrary values, and are reported.
    Only the first frame is read. Sensors, calibration, covariances and
    transforms are ignored.
    """
    try:
        root = ET.fromstring(text)
    except ET.ParseError as err:
        raise ValueError(f"not a valid XML file: {err}") from err
    chunks = root.findall("chunk")
    if not chunks:
        raise ValueError("not a Metashape XML: no <chunk> element")
    chunk = chunks[0]
    out = Imported()
    if len(chunks) > 1:
        out.warnings.append(f"{len(chunks)} chunks in the file: only the first is read")

    cameras = {
        c.get("id"): c.get("label", "") for c in chunk.findall("cameras//camera")
    }
    labels = {m.get("id"): m.get("label", "") for m in chunk.findall("markers/marker")}
    disabled = []
    for m in chunk.findall("markers/marker"):
        ref = m.find("reference")
        if ref is None or not all(k in ref.attrib for k in "xyz"):
            continue
        label = m.get("label", "")
        if ref.get("enabled", "true") == "false":
            disabled.append(label)
        else:
            out.world[label] = [float(ref.attrib[k]) for k in "xyz"]
    if disabled:
        out.warnings.append(
            f"{len(disabled)} disabled reference(s) skipped (check points or "
            f"unsurveyed markers): {_few(disabled)}"
        )

    frames = chunk.findall("frames/frame")
    if len(frames) > 1:
        out.warnings.append(f"{len(frames)} frames in the file: only the first is read")
    for m in frames[0].findall("markers/marker") if frames else []:
        marker = labels.get(m.get("marker_id"))
        for loc in m.findall("location"):
            camera = cameras.get(loc.get("camera_id"))
            if marker is None or camera is None or "x" not in loc.attrib:
                continue
            out.observations.append(
                (
                    camera,
                    marker,
                    float(loc.attrib["x"]) - PIXEL_OFFSET,
                    float(loc.attrib["y"]) - PIXEL_OFFSET,
                )
            )
    crs = (chunk.findtext("reference") or "").strip()
    out.crs = crs or None
    return out


def write_txt(project: Project, image_sizes: ImageSizes) -> Exported:
    """Reference text: `label X Y Z`, tab separated, for the Reference pane's Import.

    Only points with world coordinates. In Metashape pick the columns label=1,
    X=2, Y=3, Z=4 and accept creating the missing markers.
    """
    lines = ["# label\tX\tY\tZ"]
    for p in project.points.values():
        if p.world is not None:
            lines.append("\t".join((p.label, *(repr(float(v)) for v in p.world))))
    return Exported("\n".join(lines) + "\n")


def read_txt(text: str) -> Imported:
    """Read a reference text: a label and three coordinates; `#` lines are comments.

    The separator is a tab, else `;`, else `,`, else white space, so labels with
    spaces (`point 1`) work in tab or `;` separated files.
    """
    out = Imported()
    for n, raw in enumerate(text.lstrip("﻿").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        sep = next((s for s in ("\t", ";", ",") if s in line), None)
        cols = [c.strip() for c in (line.split(sep) if sep else line.split())]
        try:
            out.world[cols[0]] = [float(c) for c in cols[1:4]]
            if len(out.world[cols[0]]) != 3:
                raise ValueError
        except ValueError:
            raise ValueError(
                f"line {n}: expected a label and X, Y, Z: {raw!r}"
            ) from None
    return out
