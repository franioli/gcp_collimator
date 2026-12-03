"""High-level Python API: everything the app does, without the browser.

    import gcp_collimator as gc

    project = gc.open_project("collimation.json")
    report = gc.import_file(project, "markers.xml", "metashape-xml")
    gc.export_file(project, "gcp.txt", "metashape-txt")
    gc.save_project(project, "collimation.json")

The CLI and the server are thin callers of these functions.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path

from PIL import Image

from .interop import FORMATS, Exported, ImageSizes, Imported, get_format, import_text
from .interop import export_text as _export_text
from .interop.base import Format
from .orientation import ColmapOrientation, NoOrientation, Orientation
from .predict import ImageStatus, predict_point
from .project import (
    Project,
    load_project,
    match_images,
    merge_observations,
    merge_world,
)

# Formats every browser decodes natively.
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
COLMAP_FILES = ("cameras", "images", "points3D")


@dataclass
class ImageInfo:
    """An image of the project's image folder."""

    name: str  # path relative to the image folder, POSIX separators
    width: int
    height: int


@dataclass
class ImportReport:
    """What an import changed."""

    world: int = 0  # world coordinates set
    imported: int = 0  # image coordinates added
    kept: int = 0  # image coordinates not replaced (already in the project)
    unmatched: list[str] = field(default_factory=list)  # image labels with no image
    warnings: list[str] = field(default_factory=list)


def scan_images(image_dir: Path) -> list[str]:
    """Browser-readable images below `image_dir`, as relative POSIX paths."""
    return sorted(
        p.relative_to(image_dir).as_posix()
        for p in image_dir.rglob("*")
        if p.suffix.lower() in IMAGE_SUFFIXES
    )


def is_colmap_model(folder: Path) -> bool:
    """Whether the folder holds a COLMAP sparse model (.bin or .txt)."""
    return all(
        (folder / f"{n}.bin").is_file() or (folder / f"{n}.txt").is_file()
        for n in COLMAP_FILES
    )


def open_project(path: Path | str) -> Project:
    """Load a project JSON, or a new empty project if the file does not exist."""
    path = Path(path)
    return load_project(path) if path.exists() else Project()


def list_images(project: Project) -> list[ImageInfo]:
    """The images of the project's image folder (empty without one)."""
    folder = project.sources.image_dir
    if folder is None or not folder.is_dir():
        return []
    out = []
    for name in scan_images(folder):
        with Image.open(folder / name) as im:  # reads the header only
            out.append(ImageInfo(name, *im.size))
    return out


def load_orientation(project: Project) -> tuple[Orientation, list[str]]:
    """The COLMAP orientation the project points to, with warnings if unusable."""
    folder = project.sources.reconstruction
    if folder is None:
        return NoOrientation(), []
    if not is_colmap_model(folder):
        return NoOrientation(), [f"reconstruction not found: {folder}"]
    return ColmapOrientation(folder), []


def predict(
    project: Project, label: str, orientation: Orientation | None = None
) -> dict[str, ImageStatus]:
    """Per-image predictions and residuals of one point."""
    if orientation is None:
        orientation = load_orientation(project)[0]
    names = [im.name for im in list_images(project)]
    return predict_point(
        orientation, project.points[label], names, project.sources.georeferenced
    )


def formats() -> list[Format]:
    """The registered import / export formats."""
    return list(FORMATS.values())


def merge_imported(
    project: Project,
    imported: Imported,
    image_names: Iterable[str] | None = None,
    match_regex: str | None = None,
    overwrite: bool = False,
) -> ImportReport:
    """Merge a parsed file into the project.

    World coordinates always replace the project's. Image coordinates are
    matched to `image_names` (default: the project's images) and only fill the
    gaps unless `overwrite`. The CRS is set if the project has none.

    Raises:
        ValueError: The file has image coordinates but there are no images.
    """
    report = ImportReport(warnings=list(imported.warnings))
    report.world = merge_world(project, imported.world)
    if imported.observations:
        names = (
            list(image_names)
            if image_names is not None
            else [im.name for im in list_images(project)]
        )
        if not names:
            raise ValueError(
                "import the images first: observations are matched to image names"
            )
        rows, report.unmatched = match_images(imported.observations, names, match_regex)
        report.imported, report.kept = merge_observations(project, rows, overwrite)
    if imported.crs:
        if project.crs is None:
            project.crs = imported.crs
        elif project.crs != imported.crs:
            report.warnings.append("the file has another CRS: kept the project's")
    return report


def import_file(
    project: Project,
    path: Path | str,
    fmt: str,
    image_names: Iterable[str] | None = None,
    match_regex: str | None = None,
    overwrite: bool = False,
) -> ImportReport:
    """Read a file of format `fmt` (see `formats()`) and merge it into the project."""
    text = Path(path).read_text(encoding="utf-8-sig")
    imported = import_text(text, fmt)
    return merge_imported(project, imported, image_names, match_regex, overwrite)


def image_sizes(project: Project, names: Iterable[str]) -> ImageSizes:
    """Sizes of the named images in the image folder; unreadable ones are left out."""
    folder = project.sources.image_dir
    sizes: dict[str, tuple[int, int]] = {}
    if folder is None:
        return sizes
    for name in names:
        try:
            with Image.open(folder / name) as im:
                sizes[name] = im.size
        except OSError:
            continue
    return sizes


def export_text(project: Project, fmt: str) -> Exported:
    """Serialise the project in format `fmt`; the image folder gives the sizes."""
    needed = (
        {n for p in project.points.values() for n in p.observations}
        if get_format(fmt).needs_sizes
        else set()
    )
    return _export_text(project, fmt, image_sizes(project, needed))


def export_file(project: Project, path: Path | str, fmt: str) -> list[str]:
    """Write the project in format `fmt`; returns warnings for the user."""
    out = export_text(project, fmt)
    Path(path).write_text(out.text, encoding="utf-8")
    return out.warnings
