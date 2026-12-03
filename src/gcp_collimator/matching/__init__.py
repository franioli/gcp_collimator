"""Template matching of points between images (needs the `match` extra)."""

from .core import extract_template, match_chip, match_point
from .params import DEFAULT_PARAMS, ROBUST_PARAMS, MatchParams, MatchResult

__all__ = [
    "DEFAULT_PARAMS",
    "ROBUST_PARAMS",
    "MatchParams",
    "MatchResult",
    "extract_template",
    "match_chip",
    "match_point",
]
