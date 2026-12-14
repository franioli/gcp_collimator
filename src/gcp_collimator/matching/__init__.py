"""Template matching of points between images (needs the `match` extra)."""

from .core import extract_template, match_band, match_chip, match_point
from .params import DEFAULT_PARAMS, ROBUST_PARAMS, MatchParams, MatchResult
from .warp import apply_homography, homography_dlt, warp_chip

__all__ = [
    "DEFAULT_PARAMS",
    "ROBUST_PARAMS",
    "MatchParams",
    "MatchResult",
    "apply_homography",
    "extract_template",
    "homography_dlt",
    "match_band",
    "match_chip",
    "match_point",
    "warp_chip",
]
