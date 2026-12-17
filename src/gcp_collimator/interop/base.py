"""Types shared by the interop formats (file formats of other software)."""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field

from ..project import Project

ImageSizes = Mapping[str, tuple[int, int]]  # image name -> (width, height)
Observation = tuple[str, str, float, float]  # (image label, point label, x, y)


@dataclass
class Imported:
    """What every reader returns; pixels are in the COLMAP convention."""

    world: dict[str, list[float]] = field(default_factory=dict)
    observations: list[Observation] = field(default_factory=list)
    crs: str | None = None
    warnings: list[str] = field(default_factory=list)


@dataclass
class Exported:
    """What every writer returns: the file content and things the user should know."""

    text: str
    warnings: list[str] = field(default_factory=list)


@dataclass(frozen=True)
class FormatOption:
    """A choice offered with a format on export, e.g. the sort order of a CSV."""

    name: str
    label: str
    choices: tuple[tuple[str, str], ...]  # (value, label); empty for a text option
    default: str
    # "choice": one of `choices`; "text": free text, checked by the writer;
    # "columns": an ordered selection of `choices`, as a comma separated text
    kind: str = "choice"
    help: str = ""  # a hint shown with the option


@dataclass(frozen=True)
class Format:
    """One registered file format. `read` / `write` are None when unsupported."""

    name: str  # "metashape-xml"
    filename: str  # default output name; "{stem}" is the project file stem
    description: str
    write: Callable[[Project, ImageSizes, dict[str, str]], Exported] | None = None
    read: Callable[[str], Imported] | None = None
    needs_sizes: bool = False  # the writer needs the image sizes
    all_images: bool = False  # ... of every image of the folder, not only the measured
    label: str = ""  # short name in the export menu; "" : the name
    coords: str = ""  # what it holds: "image", "world" or "image and world"
    software: str = (
        "gcp-collimator"  # the software that reads it: one export block per software
    )
    needs_crs: bool = False  # the file carries the CRS: warn when the project has none
    options: tuple[FormatOption, ...] = ()  # choices shown with the export button


def unique_labels(
    names: Iterable[str], label_of: Callable[[str], str]
) -> dict[str, str]:
    """Map image names to labels, refusing labels shared by two images.

    Raises:
        ValueError: Two images (e.g. in different sub-folders) give one label.
    """
    labels = {n: label_of(n) for n in names}
    dup = sorted(k for k, v in Counter(labels.values()).items() if v > 1)
    if dup:
        raise ValueError(
            f"several images share the label {dup[0]!r}"
            + (f" (and {len(dup) - 1} more)" if len(dup) > 1 else "")
            + ": the format cannot tell them apart"
        )
    return labels
