"""Lazy OpenCV import: the matching extra is optional."""

from __future__ import annotations

from typing import Any


def require_cv2() -> Any:
    """The `cv2` module, or an error telling how to install the extra."""
    try:
        import cv2
    except ImportError as err:
        raise ImportError(
            "template matching needs OpenCV: pip install 'gcp-collimator[match]'"
        ) from err
    return cv2
