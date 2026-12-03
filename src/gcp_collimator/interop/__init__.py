"""File formats of other software: one module per program, listed in `FORMATS`.

Each module has a writer `(Project, image sizes) -> Exported` and a reader
`text -> Imported`; the registry below is the one place the CLI, the server and
the UI take the available formats from.
"""

from __future__ import annotations

from ..project import (
    Project,
    export_csv,
    parse_observation_rows,
    parse_world_csv,
)
from . import metashape
from .base import Exported, Format, ImageSizes, Imported

__all__ = [
    "FORMATS",
    "Exported",
    "Format",
    "ImageSizes",
    "Imported",
    "export_text",
    "get_format",
    "import_text",
]

FORMATS: dict[str, Format] = {
    f.name: f
    for f in (
        Format(
            "markers-csv",
            "{stem}_markers.csv",
            "CSV image coordinates: image_name,marker_name,u,v (pycolmap_ba)",
            write=lambda p, _s: Exported(export_csv(p, "markers")),
            read=lambda t: Imported(observations=parse_observation_rows(t)),
        ),
        Format(
            "world-csv",
            "{stem}_world.csv",
            "CSV world coordinates: marker_name,X,Y,Z (pycolmap_ba)",
            write=lambda p, _s: Exported(export_csv(p, "world")),
            read=lambda t: Imported(world=parse_world_csv(t)),
        ),
        Format(
            "metashape-xml",
            "{stem}_metashape_markers.xml",
            "Metashape markers XML: world + image projections (Import Markers; "
            "replaces the chunk's markers)",
            write=metashape.write_xml,
            read=metashape.read_xml,
            needs_sizes=True,
        ),
        Format(
            "metashape-txt",
            "{stem}_metashape_reference.txt",
            "Metashape reference text: label X Y Z (Reference pane > Import)",
            write=metashape.write_txt,
            read=metashape.read_txt,
        ),
    )
}


def get_format(name: str) -> Format:
    """The registered format `name`."""
    try:
        return FORMATS[name]
    except KeyError:
        raise ValueError(
            f"unknown format {name!r}, use one of {', '.join(FORMATS)}"
        ) from None


def export_text(
    project: Project, fmt: str, image_sizes: ImageSizes | None = None
) -> Exported:
    """Serialise the project in format `fmt`."""
    f = get_format(fmt)
    if f.write is None:
        raise ValueError(f"{fmt} cannot be exported")
    return f.write(project, image_sizes or {})


def import_text(text: str, fmt: str) -> Imported:
    """Parse `text` as format `fmt`; images are not matched yet."""
    f = get_format(fmt)
    if f.read is None:
        raise ValueError(f"{fmt} cannot be imported")
    return f.read(text.lstrip("﻿"))
