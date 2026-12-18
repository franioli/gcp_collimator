"""Image quality of the images of a series, to find the ones too poor to use.

Fog, blur, haze, low light and washed-out frames are useless for tracking and
coregistration. Seven cheap image statistics are measured per image (no model, no
training), and each image is then scored **against the other images of its own
series**: the scenes differ between cameras, but the images of one camera should
look alike when they are good. A score is how far the worst problems of the image sit
below that camera's typical image, in robust standard deviations (median and MAD):
0 is typical, negative is worse than typical.

The score is the mean of the two lowest of four components (all higher = better):

- `sharp`: median Laplacian energy of 64 px blocks (blur, smear),
- `contrast`: median local contrast (fog, rain, flat light),
- `haze`: the mean dark channel (He et al. 2009), inverted: veiling light raises it,
- `range`: the 1-99 % luminance range (low light, washed out).

On 707 Belvedere images (270 excluded by eye for quality, 437 kept) the score
separates them with AUC 0.82-0.90 per series, and a threshold of -1.5 flags 48-61 %
of the bad ones and 1 % of the kept ones. A model trained on labelled images would do
better, but needs labels.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
from PIL import Image

from .matching._cv import require_cv2
from .project import Project
from .series import series_key

log = logging.getLogger(__name__)

METRICS = (
    "lap_med_log",
    "local_std_med",
    "dark_channel",
    "range",
    "lum_mean",
    "clip_low",
    "clip_high",
)
# component -> (metric, sign: +1 higher is better, what a low value means)
COMPONENTS: dict[str, tuple[str, int, str]] = {
    "sharp": ("lap_med_log", 1, "blurry"),
    "contrast": ("local_std_med", 1, "low contrast"),
    "haze": ("dark_channel", -1, "hazy or foggy"),
    "range": ("range", 1, "flat, dark or washed out"),
}
MIN_SERIES_IMAGES = 8  # fewer: the "typical image" is not known well enough
DEFAULT_REJECT_BELOW = -1.5
_WORK_WIDTH = 750  # for the dark channel and the local contrast
_Z_LIMIT = 10.0


@dataclass
class QualityScore:
    """Quality of one image against its series.

    Attributes:
        score: Mean of the two lowest components (0 typical, negative worse).
        worst: The lowest component (`sharp`, `contrast`, `haze` or `range`).
        components: Every component, in robust standard deviations from typical.
    """

    score: float
    worst: str
    components: dict[str, float] = field(default_factory=dict)

    @property
    def reason(self) -> str:
        """What the worst component says is wrong with the image."""
        return COMPONENTS[self.worst][2]


@dataclass
class QualityReport:
    """What `compute_quality` did."""

    computed: int = 0
    failed: dict[str, str] = field(default_factory=dict)
    cancelled: bool = False


def image_metrics(path: Path) -> dict[str, float]:
    """The seven statistics of an image (decoded at half size for speed).

    Luminance is 0-1. `lap_med_log` is the log of the median variance of the Laplacian
    in 64 px blocks; `local_std_med` the median standard deviation in 24 px blocks of
    the 750 px version; `dark_channel` the mean of the 15 px minimum of the colour
    channels; `range` the 99 % minus the 1 % luminance; `clip_low` / `clip_high` the
    share of pixels at or below 2 / at or above 253.
    """
    cv2 = require_cv2()
    with Image.open(path) as im:
        w, h = im.size
        im.draft("RGB", (max(w // 2, 1), max(h // 2, 1)))
        rgb = np.asarray(im.convert("RGB"))
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    p1, p99 = np.percentile(grey, [1, 99])
    lap = cv2.Laplacian(grey, cv2.CV_32F)
    n_y, n_x = lap.shape[0] // 64, lap.shape[1] // 64
    blocks = lap[: n_y * 64, : n_x * 64].reshape(n_y, 64, n_x, 64).var(axis=(1, 3))
    small = cv2.resize(
        rgb,
        (_WORK_WIDTH, max(1, round(_WORK_WIDTH * rgb.shape[0] / rgb.shape[1]))),
        interpolation=cv2.INTER_AREA,
    )
    dark = cv2.erode(small.min(axis=2), np.ones((15, 15), np.uint8))
    gs = cv2.cvtColor(small, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255
    k = 24
    gy, gx = (gs.shape[0] // k) * k, (gs.shape[1] // k) * k
    local = gs[:gy, :gx].reshape(gy // k, k, gx // k, k).std(axis=(1, 3))
    return {
        "lap_med_log": float(np.log(np.median(blocks) + 1e-9)),
        "local_std_med": float(np.median(local)),
        "dark_channel": float(dark.mean() / 255),
        "range": float(p99 - p1),
        "lum_mean": float(grey.mean()),
        "clip_low": float((grey <= 2 / 255).mean()),
        "clip_high": float((grey >= 253 / 255).mean()),
    }


def quality_scores(
    metrics: dict[str, dict[str, float]],
) -> dict[str, QualityScore]:
    """Score every image of `metrics` against the other images of its series.

    Images without a series are scored together. A series with fewer than
    `MIN_SERIES_IMAGES` images measured gets no scores.
    """
    groups: dict[str, list[str]] = {}
    for name in metrics:
        groups.setdefault(series_key(name) or "", []).append(name)
    out: dict[str, QualityScore] = {}
    for names in groups.values():
        if len(names) < MIN_SERIES_IMAGES:
            continue
        z: dict[str, dict[str, float]] = {n: {} for n in names}
        for comp, (metric, sign, _) in COMPONENTS.items():
            values = np.array([metrics[n][metric] for n in names]) * sign
            med = float(np.median(values))
            mad = 1.4826 * float(np.median(np.abs(values - med)))
            scale = max(mad, 1e-4)
            for n, v in zip(names, values, strict=True):
                z[n][comp] = float(np.clip((v - med) / scale, -_Z_LIMIT, _Z_LIMIT))
        for n in names:
            ranked = sorted(z[n].items(), key=lambda kv: kv[1])
            out[n] = QualityScore(
                score=float(np.mean([ranked[0][1], ranked[1][1]])),
                worst=ranked[0][0],
                components={k: round(v, 2) for k, v in z[n].items()},
            )
    return out


def compute_quality(
    project: Project,
    names: Iterable[str],
    progress: Callable[[int, int], None] | None = None,
    cancel: Callable[[], bool] | None = None,
    workers: int = 8,
) -> QualityReport:
    """Measure the images `names` and store the statistics in `project.quality`.

    Args:
        project: Project with the image folder.
        names: Images to measure (an earlier measurement is replaced).
        progress: Called with (images done, images total).
        cancel: Returns True to stop; what is measured so far is kept.
        workers: Threads (decoding and OpenCV release the GIL).
    """
    folder = project.sources.image_dir
    if folder is None:
        raise ValueError("the project has no image folder")
    names = list(names)
    report = QualityReport()

    def one(name: str) -> tuple[str, dict[str, float] | str]:
        try:
            return name, image_metrics(folder / name)
        except (OSError, ValueError) as err:
            return name, str(err)

    with ThreadPoolExecutor(max_workers=max(1, workers)) as pool:
        for done, (name, result) in enumerate(pool.map(one, names), start=1):
            if cancel is not None and cancel():
                report.cancelled = True
                pool.shutdown(cancel_futures=True)
                break
            if isinstance(result, str):
                report.failed[name] = result
            else:
                project.quality[name] = {k: round(v, 4) for k, v in result.items()}
                report.computed += 1
            if progress is not None:
                progress(done, len(names))
    return report


def scores_for(
    project: Project, names: Iterable[str] | None = None
) -> dict[str, QualityScore]:
    """Scores of the images of the project that have been measured.

    `names` are the images that are in the project now (the image folder minus the
    removed ones); without it, every measured image that is not on the removed list.
    Statistics of images that left the folder are only kept as reference.

    The images taken out of the project still count as the reference population of
    their series: otherwise removing the worst images would move the median and the
    spread, and the next worst would fall below the threshold in their turn.
    """
    measured = {
        n: m for n, m in project.quality.items() if all(k in m for k in METRICS)
    }
    scores = quality_scores(measured)
    keep = None if names is None else set(names)
    return {
        n: s
        for n, s in scores.items()
        if n not in project.excluded_images and (keep is None or n in keep)
    }


def reject_candidates(
    project: Project,
    below: float,
    series: str | None = None,
    names: Iterable[str] | None = None,
) -> list[tuple[str, QualityScore]]:
    """Images scored below `below` (worst first), optionally of one series.

    `names`: the images in the project now (see `scores_for`).
    """
    found = [
        (n, s)
        for n, s in scores_for(project, names).items()
        if s.score < below and (series is None or series_key(n) == series)
    ]
    return sorted(found, key=lambda t: t[1].score)
