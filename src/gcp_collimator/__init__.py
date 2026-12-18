"""Measure GCPs and other manual points on images, in the browser.

Pixel convention everywhere (files, API, UI): COLMAP's - origin at the top-left
*corner* of the top-left pixel, pixel centres at +0.5.
"""

import logging
from importlib.metadata import version

from .api import (
    ImageInfo,
    ImportReport,
    coregistration,
    export_file,
    formats,
    import_file,
    list_images,
    load_orientation,
    open_project,
    predict,
)
from .features import FeatureReport, estimate_transforms
from .log import setup_logging
from .orientation import ColmapOrientation, NoOrientation, Orientation
from .predict import ImageStatus, predict_point, triangulate_rays
from .project import (
    Match,
    Point,
    Project,
    export_csv,
    load_project,
    read_observations_csv,
    read_world_csv,
    save_project,
)
from .refine import AcceptPolicy, MatchReport, match_points

__version__ = version("gcp-collimator")

# A library does not configure logging; the command line does (log.setup_logging).
logging.getLogger(__name__).addHandler(logging.NullHandler())

__all__ = [
    "AcceptPolicy",
    "ColmapOrientation",
    "FeatureReport",
    "ImageInfo",
    "ImageStatus",
    "ImportReport",
    "Match",
    "MatchReport",
    "NoOrientation",
    "Orientation",
    "Point",
    "Project",
    "__version__",
    "coregistration",
    "estimate_transforms",
    "export_csv",
    "export_file",
    "formats",
    "import_file",
    "list_images",
    "load_orientation",
    "load_project",
    "match_points",
    "open_project",
    "predict",
    "predict_point",
    "read_observations_csv",
    "read_world_csv",
    "save_project",
    "setup_logging",
    "triangulate_rays",
]
