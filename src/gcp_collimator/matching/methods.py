"""Similarity surfaces between a template and a search window."""

from __future__ import annotations

import numpy as np

from ._cv import require_cv2

_MIN_REL_STD = 1e-3  # windows flatter than this (relative to the chip) score 0


def zncc_surface(search: np.ndarray, template: np.ndarray) -> np.ndarray:
    """Zero-mean normalised cross-correlation of `template` at every position.

    Lewis (1995), "Fast normalized cross-correlation". Entry `(i, j)` is the
    correlation of the template with the window whose top-left corner is
    `(j, i)`, so the surface has `search - template + 1` entries per axis.
    Invariant to a gain and offset of the whole window; windows with almost no
    texture score 0 instead of the numerically meaningless values OpenCV gives.

    Args:
        search: Search window, float32, 2D.
        template: Template, float32, 2D, smaller than `search`.
    """
    cv2 = require_cv2()
    surface = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
    surface = np.clip(np.nan_to_num(surface, nan=0.0, posinf=0.0, neginf=0.0), -1, 1)

    th, tw = template.shape
    centred = search - search.mean()
    mean = cv2.boxFilter(centred, -1, (tw, th), normalize=True)
    mean_sq = cv2.boxFilter(centred * centred, -1, (tw, th), normalize=True)
    std = np.sqrt(np.maximum(mean_sq - mean * mean, 0.0))
    oh, ow = surface.shape
    std = std[th // 2 : th // 2 + oh, tw // 2 : tw // 2 + ow]
    surface[std < _MIN_REL_STD * max(float(search.std()), 1e-12)] = 0.0
    return np.asarray(surface, dtype=np.float32)
