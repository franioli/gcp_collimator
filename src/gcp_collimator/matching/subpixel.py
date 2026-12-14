"""Sub-pixel position of a correlation peak: parabola fit, ECC refinement."""

from __future__ import annotations

import numpy as np

from ._cv import require_cv2

_ECC_ITERATIONS = 50
_ECC_EPSILON = 1e-5
_ECC_MAX_SHIFT = 2.0  # px from the parabola estimate


def parabola_offset(surface: np.ndarray, iy: int, ix: int) -> tuple[float, float]:
    """Peak offset `(dx, dy)` from a parabola through 3 samples per axis.

    `d = (c[-1] - c[+1]) / (2 (c[-1] - 2 c[0] + c[+1]))`. The peak must not be
    on the edge of `surface`. Slightly biased towards integer positions; peak
    fitting strategies for NCC are compared in Debella-Gilo & Kaab (2011).
    See docs/matching_methods.md.
    """

    def axis(left: float, mid: float, right: float) -> float:
        curvature = left - 2.0 * mid + right
        if curvature >= 0:  # not a maximum
            return 0.0
        return float(np.clip((left - right) / (2.0 * curvature), -0.5, 0.5))

    return (
        axis(*surface[iy, ix - 1 : ix + 2]),
        axis(*surface[iy - 1 : iy + 2, ix]),
    )


def ecc_offset(
    template: np.ndarray,
    search: np.ndarray,
    iy: int,
    ix: int,
    motion: str,
    expected: tuple[float, float],
) -> tuple[float, float] | None:
    """Template centre in `search` after ECC alignment, starting at an integer peak.

    Enhanced correlation coefficient maximisation (Evangelidis & Psarakis
    2008, IEEE TPAMI 30(10)): finds the warp `W` such that the search window
    sampled at `W(x)` best correlates with the template at `x`. The returned
    position is the image of the template centre, in search-window pixel
    coordinates; `None` if the iteration does not converge or ends more than
    2 px from `expected` (the parabola estimate).
    """
    cv2 = require_cv2()
    th, tw = template.shape
    warp = np.eye(2, 3, dtype=np.float32)
    warp[:, 2] = (ix, iy)
    criteria = (
        cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT,
        _ECC_ITERATIONS,
        _ECC_EPSILON,
    )
    mode = cv2.MOTION_TRANSLATION if motion == "translation" else cv2.MOTION_AFFINE
    try:
        _, warp = cv2.findTransformECC(template, search, warp, mode, criteria, None, 5)
    except cv2.error:
        return None
    centre = warp @ np.array([(tw - 1) / 2, (th - 1) / 2, 1.0])
    if np.hypot(centre[0] - expected[0], centre[1] - expected[1]) > _ECC_MAX_SHIFT:
        return None
    return float(centre[0]), float(centre[1])
