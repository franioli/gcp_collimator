"""Measure GCPs and other manual points on images, in the browser.

Pixel convention everywhere (files, API, UI): COLMAP's - origin at the top-left
*corner* of the top-left pixel, pixel centres at +0.5.
"""

from importlib.metadata import version

from .orientation import ColmapOrientation, NoOrientation, Orientation
from .predict import ImageStatus, predict_point, triangulate_rays
from .project import (
    Point,
    Project,
    export_csv,
    load_project,
    read_observations_csv,
    read_world_csv,
    save_project,
)

__version__ = version("gcp-collimator")

__all__ = [
    "ColmapOrientation",
    "ImageStatus",
    "NoOrientation",
    "Orientation",
    "Point",
    "Project",
    "__version__",
    "export_csv",
    "load_project",
    "predict_point",
    "read_observations_csv",
    "read_world_csv",
    "save_project",
    "triangulate_rays",
]
