"""File formats of other software: one module per program, listed in `FORMATS`.

Each module has a writer `(Project, image sizes, options) -> Exported` and a reader
`text -> Imported`; the registry below is the one place the CLI, the server and
the UI take the available formats from.
"""

from __future__ import annotations

from ..project import (
    DEFAULT_MARKER_COLUMNS,
    MARKER_COLUMN_HELP,
    MARKER_COLUMNS,
    Project,
    export_csv,
    parse_observation_rows,
    parse_world_csv,
)
from . import coregistration, metashape
from .base import Exported, Format, FormatOption, ImageSizes, Imported

__all__ = [
    "FORMATS",
    "Exported",
    "Format",
    "FormatOption",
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
            "Image coordinates: by default image_name, marker_name, u, v, the "
            "pycolmap_ba layout; more columns (world coordinates, ...) in the settings",
            label="Image coordinates (CSV)",
            coords="image",
            write=lambda p, _s, o: Exported(
                export_csv(
                    p,
                    "markers",
                    sort=o.get("sort", "image"),
                    columns=o.get("columns", DEFAULT_MARKER_COLUMNS),
                )
            ),
            options=(
                FormatOption(
                    "columns",
                    "Columns",
                    tuple((c, MARKER_COLUMN_HELP[c]) for c in MARKER_COLUMNS),
                    DEFAULT_MARKER_COLUMNS,
                    kind="columns",
                    help="Default: image_name, marker_name, u, v, the pycolmap_ba "
                    "layout (MarkerConstraints.observations). Tick other columns "
                    "to add them, and move them with the arrows.",
                ),
                FormatOption(
                    "sort",
                    "Sort by",
                    (
                        ("image", "image, then marker"),
                        ("marker", "marker, then image"),
                    ),
                    "image",
                ),
            ),
            read=lambda t: Imported(observations=parse_observation_rows(t)),
        ),
        Format(
            "world-csv",
            "{stem}_world.csv",
            "World coordinates: marker_name, X, Y, Z (pycolmap_ba)",
            label="World coordinates (CSV)",
            coords="world",
            write=lambda p, _s, _o: Exported(export_csv(p, "world")),
            read=lambda t: Imported(world=parse_world_csv(t)),
        ),
        Format(
            "coregistration-json",
            "{stem}_coregistration.json",
            "Transform of every image of a series to its master image (JSON): "
            "a pixel of the image goes to the master with the matrix, so the image "
            "can be warped onto the master and the markers transformed. Images "
            "without a transform have null",
            label="Image coregistration (JSON)",
            coords="image",
            write=lambda p, s, _o: coregistration.write_json(p, s),
            needs_sizes=True,
            all_images=True,
        ),
        Format(
            "metashape-xml",
            "{stem}_metashape_markers.xml",
            "Image and world coordinates in one file: Metashape Import Markers "
            "(replaces the chunk's markers)",
            label="Markers XML (image + world)",
            coords="image and world",
            software="Metashape",
            needs_crs=True,
            write=lambda p, s, _o: metashape.write_xml(p, s),
            read=metashape.read_xml,
            needs_sizes=True,
        ),
        Format(
            "metashape-txt",
            "{stem}_metashape_reference.txt",
            "World coordinates only: Metashape Reference pane > Import",
            label="Reference text (world only)",
            coords="world",
            software="Metashape",
            write=lambda p, s, _o: metashape.write_txt(p, s),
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
    project: Project,
    fmt: str,
    image_sizes: ImageSizes | None = None,
    options: dict[str, str] | None = None,
) -> Exported:
    """Serialise the project in format `fmt`; `options`: values of its options."""
    f = get_format(fmt)
    if f.write is None:
        raise ValueError(f"{fmt} cannot be exported")
    chosen = {o.name: o.default for o in f.options}
    for name, value in (options or {}).items():
        option = next((o for o in f.options if o.name == name), None)
        if option is None:
            continue  # not an option of this format
        if option.kind == "choice" and value not in {v for v, _ in option.choices}:
            raise ValueError(f"{name} must be one of {[v for v, _ in option.choices]}")
        chosen[name] = value
    return f.write(project, image_sizes or {}, chosen)


def import_text(text: str, fmt: str) -> Imported:
    """Parse `text` as format `fmt`; images are not matched yet."""
    f = get_format(fmt)
    if f.read is None:
        raise ValueError(f"{fmt} cannot be imported")
    return f.read(text.lstrip("﻿"))
