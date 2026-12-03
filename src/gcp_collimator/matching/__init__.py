"""Template matching of points between images (needs the `match` extra)."""

from .core import extract_template, match_chip, match_point
from .params import MatchParams, MatchResult

__all__ = [
    "MatchParams",
    "MatchResult",
    "extract_template",
    "match_chip",
    "match_point",
]
