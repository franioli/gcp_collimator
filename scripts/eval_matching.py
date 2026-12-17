"""Evaluate the template-matching methods on a dataset of image pairs.

The dataset is read from disk, so it can come from `scripts/synth_matching.py`
or from anywhere else (real pairs with manual measurements, for instance). It
is a folder with `pairs.csv` and, optionally, `dataset.json`. Required columns
of `pairs.csv`:

    case, reference, target       case name; PNG/JPEG paths relative to the folder
    ref_u, ref_v                  point in the reference image
    true_u, true_v                true position in the target image
    guess_u, guess_v              initial guess given to the matcher

(COLMAP pixel convention: pixel centres at +0.5.) Optional: `scene`,
`condition` (grouping of the cases in the report), `index`, `target_size_px`
(error relative to the size of the target is then also reported, in the spirit
of the size-normalised distance of Blanch et al., AI_GCP) and anything else,
which is ignored.

Error classes: an error above 1 px is *inaccurate* (still a match); above
`--outlier-px` (default 5 px) or no match at all is an *outlier* (a complete
error). Statistics of the accurate part (inliers: error up to the outlier
threshold) are reported next to those of all matches: mean, standard deviation,
RMSE, min, max, median, NMAD (1.4826 x median absolute deviation of the signed
errors, a robust standard deviation) and the bias per axis.

Usage:
    python scripts/eval_matching.py [--dataset DIR] [--out DIR]
        [--half-template N] [--search-radius N] [--outlier-px PX] [--examples K]

Writes to `--out` (default `eval_out/matching`): `report.html` (open it in a
browser), `results.csv` (one row per pair and method), `summary.csv`, and
`images/gallery/` (example composites).
"""

from __future__ import annotations

import argparse
import csv
import html
import itertools
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from gcp_collimator.matching import MatchParams, match_point
from gcp_collimator.matching.core import _crop, extract_template
from gcp_collimator.matching.methods import zncc_surface

PLOTTED: list[str] = []  # methods drawn in the figures (<= 4), set from --methods
SLOT_LIGHT = ["#257de0", "#f47230", "#00b894", "#f2a600"]  # categorical slots 1-4
SLOT_DARK = ["#338ced", "#e76624", "#00a888", "#d28e05"]
SEQUENTIAL = [
    "#cce3fd",
    "#9dc8f7",
    "#6aabf1",
    "#338ced",
    "#1b64be",
    "#0f4a96",
    "#0e3d7e",
]
EXAMPLE_ZOOM = 6
EXAMPLE_CROP = 45  # px around the point in the example panels
ECDF_MAX = 2.0  # px, x range of the error distributions
SCATTER_LIM = 2.0  # px, range of the error-vector panels
MIN_SCORE, MIN_PEAK_RATIO = 0.7, 1.2  # initial accept policy (plans/PLAN_MATCHING.md sec. 5)
INACCURATE_PX = 1.0  # above this a point is matched but badly
DEFAULT_OUTLIER_PX = 5.0
OUTLIER_PX = DEFAULT_OUTLIER_PX  # above this (or no match): a complete error
NO_MATCH_PX = 100.0  # value given to failed matches in the box plots
OFFSET_BINS = [0, 2, 5, 10, 15, 20, 30]  # px, initial guess error

Row = dict[str, object]
Case = dict[str, str]


SIMILARITIES = ("zncc", "oc", "auto")
PREPROCESSING = ("none", "wallis", "clahe")
SUBPIXELS = ("none", "parabola", "ecc_translation", "ecc_affine")
SECOND_STAGES = {  # second stage (`refine`) parameters by name
    "wallis3": {"preprocess": "wallis", "search_radius": 3},
    "zncc3": {"search_radius": 3},
}
PRESETS = {  # alias -> spec "similarity/preprocessing/sub-pixel[/second stage]"
    "none": "zncc/none/none",
    "parabola": "zncc/none/parabola",
    "ecc_translation": "zncc/none/ecc_translation",
    "ecc_affine": "zncc/none/ecc_affine",
    "oc": "oc/none/parabola",
    "wallis": "zncc/wallis/parabola",
    "clahe": "zncc/clahe/parabola",
    "oc-wallis": "oc/none/parabola/wallis3",
    "auto": "auto/none/parabola",
    "robust": "auto/none/parabola/wallis3",
}
LABELS = {
    "zncc": "ZNCC",
    "oc": "orientation correlation",
    "auto": "auto (ZNCC / OC)",
    "none": "none",
    "wallis": "Wallis",
    "clahe": "CLAHE",
    "parabola": "parabola",
    "ecc_translation": "ECC translation",
    "ecc_affine": "ECC affine",
    "wallis3": "ZNCC on Wallis chips, +-3 px",
    "zncc3": "ZNCC, +-3 px",
}


@dataclass(frozen=True)
class Method:
    """One compared method: its name, the choices it makes and the parameters."""

    name: str
    similarity: str
    preprocess: str
    subpixel: str
    second_stage: str  # "-" or a key of `SECOND_STAGES`
    params: MatchParams

    @property
    def spec(self) -> str:
        """`similarity/preprocessing/sub-pixel[/second stage]`."""
        parts = [self.similarity, self.preprocess, self.subpixel]
        return "/".join(
            parts + ([self.second_stage] if self.second_stage != "-" else [])
        )

    @property
    def final_step(self) -> str:
        """What gives the final position: the second stage if any, else the sub-pixel step."""
        return self.second_stage if self.second_stage != "-" else self.subpixel


def parse_method(name: str, half: int, radius: int) -> Method:
    """A `Method` from a preset alias or a spec `similarity/preprocessing/sub-pixel[/second]`."""
    parts = PRESETS.get(name, name).split("/")
    if len(parts) not in (3, 4):
        raise SystemExit(
            f"bad method {name!r}: use a preset {list(PRESETS)} or a spec like zncc/wallis/parabola[/wallis3]"
        )
    similarity, preprocess, subpixel = parts[:3]
    stage = parts[3] if len(parts) == 4 else "-"
    if stage != "-" and stage not in SECOND_STAGES:
        raise SystemExit(
            f"unknown second stage {stage!r}; choose from {list(SECOND_STAGES)}"
        )
    second = (
        MatchParams(half_template=half, **SECOND_STAGES[stage])
        if stage != "-"
        else None
    )
    try:
        params = MatchParams(
            half_template=half,
            search_radius=radius,
            similarity=similarity,
            preprocess=preprocess,
            subpixel=subpixel,
            refine=second,
        )
    except ValueError as err:
        raise SystemExit(f"bad method {name!r}: {err}") from err
    return Method(name, similarity, preprocess, subpixel, stage, params)


def grid_specs() -> list[str]:
    """Full grid: similarity x preprocessing x final step, plus the integer-peak baseline."""
    finals = ("parabola", "ecc_translation", "parabola/wallis3")
    grid = [f"{s}/{p}/{f}" for s in SIMILARITIES for p in PREPROCESSING for f in finals]
    return ["zncc/none/none", *grid]


def css(method: str) -> str:
    """CSS class (colour slot) of a plotted method."""
    return f"c{PLOTTED.index(method)}"


def marker_rgb(method: str) -> tuple[int, ...]:
    """RGB colour of a plotted method, for the example images."""
    h = SLOT_LIGHT[PLOTTED.index(method)]
    return tuple(int(h[i : i + 2], 16) for i in (1, 3, 5))


def num(row: dict[str, str], key: str) -> float:
    """Float cell of a CSV row (NaN if empty or missing)."""
    value = row.get(key, "")
    return float(value) if value not in ("", None) else float("nan")


def fnum(row: Row, key: str) -> float:
    """Float value of a result row."""
    return float(row[key])  # type: ignore[arg-type]


def load_gray(path: Path) -> np.ndarray:
    """Image as a 2D uint8 array."""
    return np.asarray(Image.open(path).convert("L"))


# ------------------------------------------------------------------ evaluation
def evaluate(
    root: Path, pairs: list[dict[str, str]], methods: dict[str, MatchParams]
) -> list[Row]:
    """Match every pair with every method."""
    rows: list[Row] = []
    for n, pair in enumerate(pairs):
        ref, tgt = load_gray(root / pair["reference"]), load_gray(root / pair["target"])
        ref_uv = (num(pair, "ref_u"), num(pair, "ref_v"))
        truth = (num(pair, "true_u"), num(pair, "true_v"))
        guess = (num(pair, "guess_u"), num(pair, "guess_v"))
        size = num(pair, "target_size_px")
        for name, params in methods.items():
            t0 = time.perf_counter()
            r = match_point(ref, ref_uv, tgt, guess, params)
            ms = 1e3 * (time.perf_counter() - t0)
            ex = ey = err = float("nan")
            if r.uv is not None:
                ex, ey = r.uv[0] - truth[0], r.uv[1] - truth[1]
                err = float(np.hypot(ex, ey))
            rows.append(
                {
                    "case": pair["case"],
                    "scene": pair.get("scene", ""),
                    "condition": pair.get("condition", ""),
                    "index": pair.get("index", n),
                    "method": name,
                    "est_u": r.uv[0] if r.uv else "",
                    "est_v": r.uv[1] if r.uv else "",
                    "err_x": ex,
                    "err_y": ey,
                    "err": err,
                    "init_offset_px": float(
                        np.hypot(guess[0] - truth[0], guess[1] - truth[1])
                    ),
                    "err_pct_of_target": 100 * err / size,
                    "score": r.score,
                    "peak_ratio": r.peak_ratio,
                    "snr": r.snr,
                    "flags": " ".join(r.flags),
                    "ms": ms,
                }
            )
    return rows


def nmad(x: np.ndarray) -> float:
    """Normalised median absolute deviation, a robust standard deviation.

    `1.4826 * median(|x - median(x)|)`; equals the standard deviation for
    normally distributed errors (Hoehle & Hoehle 2009, ISPRS J. Photogramm. Remote
    Sens. 64(4), 398-406).
    """
    return float(1.4826 * np.median(np.abs(x - np.median(x)))) if len(x) else np.nan


def stats(rows: list[Row]) -> dict[str, float]:
    """Error statistics of a group of results of one method.

    Radial errors: `median`, `p90`, `max` over all matches. Inliers are the
    matches with an error up to `OUTLIER_PX`; over them: radial `mean`, `rmse`,
    `min`, `max_inlier`, and per axis (pooled over x and y) `std` and `nmad`, plus
    the `bias_x`, `bias_y` of the signed errors.
    """
    err = np.array([fnum(r, "err") for r in rows])
    ex = np.array([fnum(r, "err_x") for r in rows])
    ey = np.array([fnum(r, "err_y") for r in rows])
    matched = ~np.isnan(err)
    inlier = matched & (err <= OUTLIER_PX)
    rel = np.array([fnum(r, "err_pct_of_target") for r in rows])
    rel = rel[~np.isnan(rel)]
    nan = float("nan")
    n_in = int(inlier.sum())
    score = np.array([fnum(r, "score") for r in rows])
    ratio = np.array([fnum(r, "peak_ratio") for r in rows])
    ratio_fin = np.where(np.isinf(ratio), np.nan, ratio)
    flagged = ~matched | ~(score >= MIN_SCORE) | ~(ratio >= MIN_PEAK_RATIO)
    bad = ~inlier
    out: dict[str, float] = {
        "n": len(rows),
        "failed": int((~matched).sum()),
        "outliers": int(bad.sum()),
        "outlier_pct": 100 * float(bad.mean()),
        "inaccurate_pct": 100 * float((~matched | (err > INACCURATE_PX)).mean()),
        "median": float(np.median(err[matched])) if matched.any() else nan,
        "p90": float(np.percentile(err[matched], 90)) if matched.any() else nan,
        "max": float(err[matched].max()) if matched.any() else nan,
        "n_inliers": n_in,
        "mean": float(err[inlier].mean()) if n_in else nan,
        "rmse": float(np.sqrt(np.mean(err[inlier] ** 2))) if n_in else nan,
        "min": float(err[inlier].min()) if n_in else nan,
        "max_inlier": float(err[inlier].max()) if n_in else nan,
        "std": float(np.sqrt((ex[inlier].var() + ey[inlier].var()) / 2))
        if n_in
        else nan,
        "nmad": float(np.sqrt((nmad(ex[inlier]) ** 2 + nmad(ey[inlier]) ** 2) / 2))
        if n_in
        else nan,
        "bias_x": float(ex[inlier].mean()) if n_in else nan,
        "bias_y": float(ey[inlier].mean()) if n_in else nan,
        "median_score": float(np.median(score)),
        "median_peak_ratio": float(np.nanmedian(ratio_fin))
        if not np.all(np.isnan(ratio_fin))
        else nan,
        "outliers_flagged_pct": float(100 * flagged[bad].mean()) if bad.any() else nan,
        "good_rejected_pct": float(100 * flagged[~bad].mean()) if (~bad).any() else nan,
        "median_pct_of_target": float(np.median(rel)) if len(rel) else nan,
        "ms": float(np.median([fnum(r, "ms") for r in rows])),
    }
    return out


def summarise(
    rows: list[Row], cases: list[Case], methods: dict[str, Method]
) -> list[Row]:
    """Per case and method statistics, with the choices of each method."""
    out: list[Row] = []
    for case in cases:
        for name, m in methods.items():
            sel = [r for r in rows if r["case"] == case["name"] and r["method"] == name]
            if sel:
                head: Row = {
                    "case": case["name"],
                    "scene": case["scene"],
                    "condition": case["condition"],
                    "method": name,
                    "similarity": m.similarity,
                    "preprocess": m.preprocess,
                    "subpixel": m.subpixel,
                    "second_stage": m.second_stage,
                }
                out.append({**head, **stats(sel)})
    return out


def auc(good: np.ndarray, bad: np.ndarray) -> float:
    """P(value of a good match > value of a bad one) (Mann-Whitney), ties count half."""
    x = np.concatenate([good, bad])
    _, inv, cnt = np.unique(x, return_inverse=True, return_counts=True)
    ranks = np.bincount(inv, weights=x.argsort().argsort() + 1.0) / cnt
    r = ranks[inv][: len(good)].sum()
    return float((r - len(good) * (len(good) + 1) / 2) / (len(good) * len(bad)))


def discrimination(rows: list[Row], conditions: list[str], method: str) -> list[Row]:
    """How well each quality value separates good from bad matches (AUC, 0.5 = chance).

    Bad = failed or error above `OUTLIER_PX`; groups with fewer than 5 good or 5
    bad matches are left out. Failed matches count as the lowest value.
    """
    out: list[Row] = []
    for cond in ["all", *conditions]:
        sel = [
            r
            for r in rows
            if r["method"] == method and (cond == "all" or r["condition"] == cond)
        ]
        err = np.array([fnum(r, "err") for r in sel])
        bad = np.isnan(err) | (err > OUTLIER_PX)
        row: Row = {"condition": cond, "n": len(sel), "outliers": int(bad.sum())}
        for key in ("score", "peak_ratio", "snr"):
            v = np.array([fnum(r, key) for r in sel])
            v = np.where(np.isinf(v), 1e9, np.where(np.isnan(v), -1e9, v))
            ok = bad.sum() >= 5 and (~bad).sum() >= 5
            row[key] = auc(v[~bad], v[bad]) if ok else float("nan")
        out.append(row)
    return out


def discrimination_table(table: list[Row]) -> str:
    """HTML table of `discrimination`."""
    cols = ("condition", "pairs", "outliers", "score", "peak ratio", "SNR")
    head = "".join(f"<th>{h}</th>" for h in cols)
    body = "".join(
        f"<tr><td>{r['condition']}</td><td>{r['n']}</td><td>{r['outliers']}</td>"
        f"<td>{fmt(fnum(r, 'score'), 2)}</td><td>{fmt(fnum(r, 'peak_ratio'), 2)}</td>"
        f"<td>{fmt(fnum(r, 'snr'), 2)}</td></tr>"
        for r in table
    )
    return f'<div class="card"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def write_csv(path: Path, rows: list[Row]) -> None:
    """Write dict rows as CSV."""
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


# --------------------------------------------------------------------- images
def ramp(t: float) -> tuple[str, bool]:
    """Colour on the blue ramp for `t` in [0, 1]; True if the text should be light."""
    stops = [[int(h[i : i + 2], 16) for i in (1, 3, 5)] for h in SEQUENTIAL]
    pos = float(np.clip(t, 0, 1)) * (len(stops) - 1)
    lo = min(int(pos), len(stops) - 2)
    frac = pos - lo
    rgb = [
        round(a * (1 - frac) + b * frac)
        for a, b in zip(stops[lo], stops[lo + 1], strict=True)
    ]
    return "#{:02x}{:02x}{:02x}".format(*rgb), t > 0.5


def sequential_rgb(values: np.ndarray) -> np.ndarray:
    """Map values (scaled to their own range) onto the blue ramp."""
    stops = np.array([[int(h[i : i + 2], 16) for i in (1, 3, 5)] for h in SEQUENTIAL])
    span = float(values.max() - values.min())
    t = (values - values.min()) / (span if span > 0 else 1.0)
    pos = t * (len(stops) - 1)
    lo = np.clip(np.floor(pos).astype(int), 0, len(stops) - 2)
    frac = (pos - lo)[..., None]
    return (stops[lo] * (1 - frac) + stops[lo + 1] * frac).astype(np.uint8)


def _cross(draw: ImageDraw.ImageDraw, xy: tuple[float, float], size: int) -> None:
    """White cross with a dark outline: the true position."""
    x, y = xy
    for colour, width in (((0, 0, 0), 4), ((255, 255, 255), 2)):
        draw.line([(x - size, y), (x + size, y)], fill=colour, width=width)
        draw.line([(x, y - size), (x, y + size)], fill=colour, width=width)


def example_image(
    pair: dict[str, str],
    root: Path,
    estimates: dict[str, tuple[float, float]],
    params: MatchParams,
) -> Image.Image:
    """Reference + template box | target + truth and estimates | ZNCC surface."""
    ref, tgt = load_gray(root / pair["reference"]), load_gray(root / pair["target"])
    ref_uv = (num(pair, "ref_u"), num(pair, "ref_v"))
    truth = (num(pair, "true_u"), num(pair, "true_v"))
    guess = (num(pair, "guess_u"), num(pair, "guess_v"))
    z, half = EXAMPLE_ZOOM, EXAMPLE_CROP // 2
    size = EXAMPLE_CROP * z

    def crop_zoom(
        img: np.ndarray, uv: tuple[float, float]
    ) -> tuple[Image.Image, int, int]:
        x0, y0 = int(np.floor(uv[0])) - half, int(np.floor(uv[1])) - half
        patch = img[max(y0, 0) : y0 + EXAMPLE_CROP, max(x0, 0) : x0 + EXAMPLE_CROP]
        big = Image.fromarray(patch).resize(
            (patch.shape[1] * z, patch.shape[0] * z), Image.NEAREST
        )
        panel = Image.new("RGB", (size, size), (255, 255, 255))
        panel.paste(big.convert("RGB"), (max(-x0, 0) * z, max(-y0, 0) * z))
        return panel, x0, y0

    ref_panel, x0, y0 = crop_zoom(ref, ref_uv)
    d = ImageDraw.Draw(ref_panel)
    cx, cy = (ref_uv[0] - x0) * z, (ref_uv[1] - y0) * z
    r = (params.half_template + 0.5) * z
    d.rectangle([cx - r, cy - r, cx + r, cy + r], outline=(236, 70, 71), width=2)
    _cross(d, (cx, cy), 7)

    tgt_panel, x0, y0 = crop_zoom(tgt, truth)
    d = ImageDraw.Draw(tgt_panel)
    for name, uv in estimates.items():
        px, py = (uv[0] - x0) * z, (uv[1] - y0) * z
        d.ellipse([px - 5, py - 5, px + 5, py + 5], outline=marker_rgb(name), width=3)
    _cross(d, ((truth[0] - x0) * z, (truth[1] - y0) * z), 7)

    surf_panel = Image.new("RGB", (size, size), (255, 255, 255))
    template = extract_template(ref, ref_uv, params.half_template)
    gx, gy = int(np.floor(guess[0])), int(np.floor(guess[1]))
    reach = params.half_template + params.search_radius
    search = _crop(tgt, gx - reach, gy - reach, gx + reach + 1, gy + reach + 1)
    if template is not None and search is not None:
        surface = zncc_surface(search, template)
        zs = max(size // surface.shape[0], 1)
        img = Image.fromarray(sequential_rgb(surface)).resize(
            (surface.shape[1] * zs, surface.shape[0] * zs), Image.NEAREST
        )
        surf_panel.paste(img, (0, 0))
        d = ImageDraw.Draw(surf_panel)
        tx = (params.search_radius + truth[0] - (gx + 0.5) + 0.5) * zs
        ty = (params.search_radius + truth[1] - (gy + 0.5) + 0.5) * zs
        _cross(d, (tx, ty), 7)

    gap = 10
    sheet = Image.new("RGB", (3 * size + 2 * gap, size), (255, 255, 255))
    for i, panel in enumerate((ref_panel, tgt_panel, surf_panel)):
        sheet.paste(panel, (i * (size + gap), 0))
    return sheet


# ----------------------------------------------------------------------- SVG
def ecdf_svg(
    label: str,
    series: dict[str, tuple[list[float], int]],
    width: int = 300,
    height: int = 190,
) -> str:
    """Fraction of pairs with error below x, per method (failures never reach it)."""
    ml, mr, mt, mb = 34, 10, 8, 36
    pw, ph = width - ml - mr, height - mt - mb

    def sx(v: float) -> float:
        return ml + pw * min(v, ECDF_MAX) / ECDF_MAX

    def sy(v: float) -> float:
        return mt + ph * (1 - v)

    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="Error distribution, {html.escape(label)}">'
    ]
    for yv in (0, 0.5, 1):
        parts.append(
            f'<line class="grid" x1="{ml}" x2="{ml + pw}" y1="{sy(yv):.1f}" y2="{sy(yv):.1f}"/>'
            f'<text class="tick" x="{ml - 5}" y="{sy(yv) + 3:.1f}" text-anchor="end">{yv:g}</text>'
        )
    for xv in (0, 0.5, 1, 1.5, 2):
        parts.append(
            f'<text class="tick" x="{sx(xv):.1f}" y="{height - 20}" text-anchor="middle">{xv:g}</text>'
        )
    parts.append(
        f'<text class="tick" x="{ml + pw / 2}" y="{height - 5}" text-anchor="middle">position error [px]</text>'
    )
    for method, (errs, total) in series.items():
        e = np.sort([v for v in errs if v <= ECDF_MAX])
        pts = [f"{sx(0):.1f},{sy(0):.1f}"]
        for i, v in enumerate(e):
            pts.append(
                f"{sx(v):.1f},{sy(i / total):.1f} {sx(v):.1f},{sy((i + 1) / total):.1f}"
            )
        pts.append(f"{sx(ECDF_MAX):.1f},{sy(len(e) / total):.1f}")
        parts.append(
            f'<polyline class="line {css(method)}" points="{" ".join(pts)}"><title>{method}: {len(e)} of {total} matched</title></polyline>'
        )
    parts.append("</svg>")
    return "".join(parts)


def scatter_svg(
    label: str, method: str, points: list[tuple[float, float, str]], size: int = 190
) -> str:
    """Error vectors (x, y) with the mean; points beyond the axes are hollow, on the edge."""
    lim, m = SCATTER_LIM, 30
    pw = size - m - 16

    def px(v: float) -> float:
        return m + pw * (np.clip(v, -lim, lim) + lim) / (2 * lim)

    def py(v: float) -> float:
        return 6 + pw * (1 - (np.clip(v, -lim, lim) + lim) / (2 * lim))

    parts = [
        f'<svg viewBox="0 0 {size} {size}" role="img" aria-label="{html.escape(label)} {method} error vectors">'
    ]
    for v in (-lim, -lim / 2, 0, lim / 2, lim):
        parts.append(
            f'<line class="grid" x1="{px(v):.1f}" x2="{px(v):.1f}" y1="6" y2="{6 + pw}"/>'
            f'<line class="grid" x1="{m}" x2="{m + pw}" y1="{py(v):.1f}" y2="{py(v):.1f}"/>'
        )
    parts.append(
        f'<line class="axis" x1="{px(0):.1f}" x2="{px(0):.1f}" y1="6" y2="{6 + pw}"/>'
        f'<line class="axis" x1="{m}" x2="{m + pw}" y1="{py(0):.1f}" y2="{py(0):.1f}"/>'
    )
    for v in (-lim, 0, lim):
        parts.append(
            f'<text class="tick" x="{px(v):.1f}" y="{size - 16}" text-anchor="middle">{v:g}</text>'
            f'<text class="tick" x="{m - 4}" y="{py(v) + 3:.1f}" text-anchor="end">{v:g}</text>'
        )
    parts.append(
        f'<text class="tick" x="{m + pw / 2}" y="{size - 3}" text-anchor="middle">error x, y [px]</text>'
    )
    outside = 0
    for ex, ey, tip in points:
        out = abs(ex) > lim or abs(ey) > lim
        outside += out
        parts.append(
            f'<circle class="dot {css(method)}{" out" if out else ""}" cx="{px(ex):.1f}" cy="{py(ey):.1f}" r="3"><title>{html.escape(tip)}</title></circle>'
        )
    if points:
        mx = float(np.mean([p[0] for p in points]))
        my = float(np.mean([p[1] for p in points]))
        parts.append(
            f'<path class="mean" d="M{px(mx) - 6:.1f},{py(my):.1f}h12M{px(mx):.1f},{py(my) - 6:.1f}v12"><title>mean dx {mx:+.3f}, dy {my:+.3f}</title></path>'
        )
    parts.append("</svg>")
    note = (
        f'<span class="note">{outside} beyond ±{lim:g} px (on the edge)</span>'
        if outside
        else ""
    )
    return "".join(parts) + note


def offset_rates(
    rows: list[Row], threshold: float
) -> dict[str, tuple[list[float], list[int]]]:
    """Per method: % of pairs lost (error above `threshold` or no match) by initial offset bin."""
    out = {}
    for method in PLOTTED:
        sel = [r for r in rows if r["method"] == method]
        offset = np.array([fnum(r, "init_offset_px") for r in sel])
        err = np.array([fnum(r, "err") for r in sel])
        lost = np.isnan(err) | (err > threshold)
        rates, counts = [], []
        for lo, hi in itertools.pairwise(OFFSET_BINS):
            m = (offset >= lo) & (offset < hi)
            counts.append(int(m.sum()))
            rates.append(100 * float(lost[m].mean()) if m.any() else float("nan"))
        out[method] = (rates, counts)
    return out


def offset_svg(
    label: str,
    data: dict[str, tuple[list[float], list[int]]],
    radius: int,
    width: int = 430,
    height: int = 220,
) -> str:
    """% of pairs lost against the error of the initial guess; dashed line = search radius."""
    ml, mr, mt, mb = 38, 10, 10, 44
    pw, ph = width - ml - mr, height - mt - mb
    n = len(OFFSET_BINS) - 1

    def sx(i: float) -> float:
        return ml + pw * (i + 0.5) / n

    def sy(v: float) -> float:
        return mt + ph * (1 - v / 100)

    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(label)}">'
    ]
    for yv in (0, 25, 50, 75, 100):
        parts.append(
            f'<line class="grid" x1="{ml}" x2="{ml + pw}" y1="{sy(yv):.1f}" y2="{sy(yv):.1f}"/>'
            f'<text class="tick" x="{ml - 5}" y="{sy(yv) + 3:.1f}" text-anchor="end">{yv}</text>'
        )
    for i, (lo, hi) in enumerate(itertools.pairwise(OFFSET_BINS)):
        parts.append(
            f'<text class="tick" x="{sx(i):.1f}" y="{height - 26}" text-anchor="middle">{lo}-{hi}</text>'
        )
    parts.append(
        f'<text class="tick" x="{ml + pw / 2}" y="{height - 8}" text-anchor="middle">initial guess error [px]</text>'
    )
    if radius in OFFSET_BINS:
        x = ml + pw * OFFSET_BINS.index(radius) / n
        parts.append(
            f'<line class="axis" x1="{x:.1f}" x2="{x:.1f}" y1="{mt}" y2="{mt + ph}" stroke-dasharray="4 3"/>'
            f'<text class="tick" x="{x + 3:.1f}" y="{mt + 9}">search radius</text>'
        )
    for method, (rates, counts) in data.items():
        pts = [
            (sx(i), sy(r), r, c)
            for i, (r, c) in enumerate(zip(rates, counts, strict=True))
            if not np.isnan(r)
        ]
        if len(pts) > 1:
            path = " ".join(f"{x:.1f},{y:.1f}" for x, y, _, _ in pts)
            parts.append(f'<polyline class="line {css(method)}" points="{path}"/>')
        for x, y, r, c in pts:
            parts.append(
                f'<circle class="dot {css(method)}" cx="{x:.1f}" cy="{y:.1f}" r="3"><title>{method}: {r:.0f} % of {c} pairs</title></circle>'
            )
    parts.append("</svg>")
    return "".join(parts)


def box_stats(values: np.ndarray, lo: float, hi: float) -> dict[str, object]:
    """Quartiles, Tukey whiskers (1.5 IQR) and fliers of `values`, computed in log10."""
    v = np.log10(np.clip(values, lo, hi))
    q1, med, q3 = np.percentile(v, [25, 50, 75])
    iqr = q3 - q1
    inside = v[(v >= q1 - 1.5 * iqr) & (v <= q3 + 1.5 * iqr)]
    return {
        "q1": q1,
        "med": med,
        "q3": q3,
        "lo": float(inside.min()),
        "hi": float(inside.max()),
        "fliers": v[(v < inside.min()) | (v > inside.max())],
        "n": len(v),
    }


def boxplot_svg(
    label: str,
    groups: list[tuple[str, dict[str, np.ndarray]]],
    width: int = 1120,
    height: int = 400,
) -> str:
    """Box plots (log axis) of the position error per group and method.

    Box = quartiles, line = median, whiskers = 1.5 IQR (in log10), dots =
    beyond. Failed matches sit at `NO_MATCH_PX` (top). Dashed: the accuracy
    and outlier thresholds.
    """
    ml, mr, mt, mb = 62, 10, 12, 40
    pw, ph = width - ml - mr, height - mt - mb
    lo, hi = 0.005, NO_MATCH_PX
    span = np.log10(hi) - np.log10(lo)

    def sy(logv: float) -> float:
        return mt + ph * (1 - (logv - np.log10(lo)) / span)

    parts = [
        f'<svg viewBox="0 0 {width} {height}" role="img" aria-label="{html.escape(label)}">'
    ]
    for dec in (0.01, 0.1, 1, 10, 100):
        text = "no match" if dec == 100 else f"{dec:g}"
        parts.append(
            f'<line class="grid" x1="{ml}" x2="{ml + pw}" y1="{sy(np.log10(dec)):.1f}" y2="{sy(np.log10(dec)):.1f}"/>'
            f'<text class="tick" x="{ml - 5}" y="{sy(np.log10(dec)) + 3:.1f}" text-anchor="end">{text}</text>'
        )
    for thr in (INACCURATE_PX, OUTLIER_PX):
        y = sy(np.log10(thr))
        parts.append(
            f'<line class="axis" x1="{ml}" x2="{ml + pw}" y1="{y:.1f}" y2="{y:.1f}" stroke-dasharray="4 3"/>'
            f'<text class="tick" x="{ml + pw - 2}" y="{y - 3:.1f}" text-anchor="end">{thr:g} px</text>'
        )
    n_methods = len(PLOTTED)
    gw = pw / len(groups)
    bw = gw * 0.82 / n_methods
    for i, (name, by_method) in enumerate(groups):
        x0 = ml + gw * i + gw * 0.09
        parts.append(
            f'<text class="tick" x="{ml + gw * (i + 0.5):.1f}" y="{height - 22}" text-anchor="middle">{html.escape(name)}</text>'
        )
        for k, method in enumerate(PLOTTED):
            vals = by_method.get(method)
            if vals is None or len(vals) == 0:
                continue
            b = box_stats(vals, lo, hi)
            cx = x0 + bw * (k + 0.5)
            bx = bw * 0.7
            yq1, yq3, ym = sy(b["q1"]), sy(b["q3"]), sy(b["med"])  # type: ignore[arg-type]
            title = (
                f"{method}, {name}: median {10 ** float(b['med']):.3g} px, "  # type: ignore[arg-type]
                f"quartiles {10 ** float(b['q1']):.3g} to {10 ** float(b['q3']):.3g} px, n {b['n']}"  # type: ignore[arg-type]
            )
            parts.append(
                f"<g><title>{html.escape(title)}</title>"
                f'<line class="whisk {css(method)}" x1="{cx:.1f}" x2="{cx:.1f}" y1="{sy(b["hi"]):.1f}" y2="{yq3:.1f}"/>'  # type: ignore[arg-type]
                f'<line class="whisk {css(method)}" x1="{cx:.1f}" x2="{cx:.1f}" y1="{yq1:.1f}" y2="{sy(b["lo"]):.1f}"/>'  # type: ignore[arg-type]
                f'<rect class="boxr {css(method)}" x="{cx - bx / 2:.1f}" y="{min(yq3, yq1):.1f}" width="{bx:.1f}" height="{max(abs(yq1 - yq3), 1):.1f}"/>'
                f'<line class="med" x1="{cx - bx / 2:.1f}" x2="{cx + bx / 2:.1f}" y1="{ym:.1f}" y2="{ym:.1f}"/></g>'
            )
            for fl in np.unique(np.round(b["fliers"], 2)):  # type: ignore[call-overload]
                parts.append(
                    f'<circle class="fl {css(method)}" cx="{cx:.1f}" cy="{sy(float(fl)):.1f}" r="1.6"/>'
                )
    parts.append("</svg>")
    return "".join(parts)


def error_groups(
    rows: list[Row], key: str, names: list[str]
) -> list[tuple[str, dict[str, np.ndarray]]]:
    """Radial errors per group (a condition or a scene) and method; no match -> `NO_MATCH_PX`."""
    groups = []
    for name in names:
        by = {}
        for method in PLOTTED:
            err = np.array(
                [
                    fnum(r, "err")
                    for r in rows
                    if r[key] == name and r["method"] == method
                ]
            )
            by[method] = np.where(np.isnan(err), NO_MATCH_PX, err)
        groups.append((name, by))
    return groups


# ----------------------------------------------------------------------- HTML
CSS = """
:root { color-scheme: light dark; --surface:#fff; --page:#f9f9f9; --ink:#191919; --ink2:#666; --grid:#e7e7e7;
  --c0:#257de0; --c1:#f47230; --c2:#00b894; --c3:#f2a600; }
@media (prefers-color-scheme: dark) { :root { --surface:#191919; --page:#0b0b0b; --ink:#efefef; --ink2:#9c9c9c; --grid:#303030;
  --c0:#338ced; --c1:#e76624; --c2:#00a888; --c3:#d28e05; } }
body { margin:0; padding:24px 32px 64px; background:var(--page); color:var(--ink); font:14px/1.5 system-ui,sans-serif; }
main { max-width:1380px; margin:auto; }
h1 { font-size:22px; margin:0 0 4px; } h2 { font-size:17px; margin:36px 0 8px; } h3 { font-size:14px; margin:18px 0 6px; }
p, li { max-width:80ch; } .sub, .note, figcaption, .tick { color:var(--ink2); }
.card { background:var(--surface); border-radius:8px; padding:14px 16px; overflow-x:auto; }
table { border-collapse:collapse; font-variant-numeric:tabular-nums; } th, td { padding:3px 10px; text-align:right; }
th:first-child, td:first-child, th:nth-child(2), td:nth-child(2) { text-align:left; }
thead th { border-bottom:1px solid var(--grid); font-weight:600; } tbody tr.first td { border-top:1px solid var(--grid); }
table.heat th, table.heat td { padding:4px 8px; text-align:center; } table.heat th:first-child, table.heat td:first-child { text-align:left; }
table.heat td { min-width:46px; } table.heat td:first-child { white-space:nowrap; } th.lab { text-align:left !important; } td.name { text-align:left !important; white-space:nowrap; }
.legend { display:flex; gap:18px; margin:6px 0 12px; } .legend i { display:inline-block; width:14px; height:3px; margin-right:6px; vertical-align:middle; border-radius:2px; }
.grid-charts { display:grid; grid-template-columns:repeat(auto-fill,minmax(280px,1fr)); gap:12px; }
.chart h3 { margin:0 0 2px; } .note { display:block; font-size:11px; margin-top:2px; } svg { width:100%; height:auto; display:block; }
.grid { stroke:var(--grid); stroke-width:1; } .axis { stroke:var(--ink2); stroke-width:1; } .tick { font-size:10px; fill:var(--ink2); }
.line { fill:none; stroke-width:2; stroke-linejoin:round; } .mean { stroke:var(--ink); stroke-width:2; fill:none; }
.dot { fill-opacity:.8; stroke:var(--surface); stroke-width:1.5; } .dot.out { fill-opacity:0; stroke-width:2; }
.c0 { stroke:var(--c0); fill:var(--c0); } .c1 { stroke:var(--c1); fill:var(--c1); }
.c2 { stroke:var(--c2); fill:var(--c2); } .c3 { stroke:var(--c3); fill:var(--c3); }
.dot.out { fill-opacity:0; }
.row { display:grid; grid-template-columns:repeat(3,minmax(0,250px)); gap:12px; } .row h3 { grid-column:1/-1; margin:14px 0 0; }
figure { margin:0 0 14px; } figure img { max-width:100%; border-radius:4px; image-rendering:pixelated; }
figcaption { font-size:12px; margin-top:4px; max-width:110ch; } code { background:var(--surface); padding:1px 5px; border-radius:4px; }
details { margin-top:10px; } summary { cursor:pointer; }
nav { position:sticky; top:0; z-index:5; background:var(--page); padding:8px 0; border-bottom:1px solid var(--grid); display:flex; flex-wrap:wrap; gap:6px 16px; font-size:13px; }
nav a { color:var(--ink2); text-decoration:none; } nav a:hover { color:var(--ink); text-decoration:underline; }
h2 { scroll-margin-top:48px; } .sw { display:inline-block; width:10px; height:10px; border-radius:2px; margin-right:6px; vertical-align:baseline; }
td.param { color:var(--ink2); font-size:12px; text-align:left; white-space:nowrap; } table.heat td.param { text-align:left; }
td.best { font-weight:700; box-shadow:inset 0 0 0 2px var(--ink); }
td.mono, .mono { font-family:ui-monospace,monospace; font-size:12px; }
.guide li { margin-bottom:3px; } .callout { background:var(--surface); border-left:4px solid var(--c0); padding:8px 14px; border-radius:4px; max-width:100ch; }
.boxr { fill-opacity:.35; stroke-width:1.5; } .whisk { fill:none; stroke-width:1.5; }
.med { stroke:var(--ink); stroke-width:2; } .fl { fill-opacity:.45; stroke:none; }
.line, .whisk { fill:none; }
"""


def fmt(v: float, digits: int = 3) -> str:
    """Number for a table cell."""
    return "-" if np.isnan(v) else f"{v:.{digits}f}"


def heat_table(
    summary: list[Row],
    method: str,
    metric: str,
    scenes: list[str],
    conditions: list[str],
) -> str:
    """Scene x condition matrix of a statistic, shaded on the blue ramp."""
    by = {
        (str(s["scene"]), str(s["condition"])): s
        for s in summary
        if s["method"] == method
    }
    head = "".join(f"<th>{html.escape(c)}</th>" for c in conditions)
    body = []
    for scene in scenes:
        cells = []
        for cond in conditions:
            s = by.get((scene, cond))
            if s is None:
                cells.append("<td>-</td>")
                continue
            v = fnum(s, metric)
            if metric == "median":
                t = np.log10(max(v, 1e-9) / 0.02) / 2  # 0.02 px -> 0, 2 px -> 1
                text = f"{v:.2f}"
            else:
                t = v / 100
                text = f"{v:.0f}"
            colour, light = ramp(0.0 if np.isnan(t) else float(t))
            ink = "#fff" if light else "#191919"
            cells.append(f'<td style="background:{colour};color:{ink}">{text}</td>')
        body.append(f"<tr><td>{html.escape(scene)}</td>{''.join(cells)}</tr>")
    return (
        f'<div class="card"><table class="heat"><thead><tr><th></th>{head}</tr></thead>'
        f"<tbody>{''.join(body)}</tbody></table></div>"
    )


def summary_table(summary: list[Row]) -> str:
    """HTML table of all statistics (also the accessible view of the charts)."""
    cols = (
        "case", "method", "n", "no match", f"outliers % (>{OUTLIER_PX:g} px)",
        f"inaccurate % (>{INACCURATE_PX:g} px)", "median", "p90", "max",
        "inlier mean", "inlier std", "inlier NMAD", "inlier RMSE", "inlier min",
        "inlier max", "bias x", "bias y", "median score", "median peak ratio",
        "outliers flagged %", "good rejected %", "median % of target", "ms / match",
    )  # fmt: skip
    head = "".join(f"<th>{h}</th>" for h in cols)
    keys = (
        ("failed", 0), ("outlier_pct", 0), ("inaccurate_pct", 0), ("median", 3),
        ("p90", 3), ("max", 2), ("mean", 3), ("std", 3), ("nmad", 3), ("rmse", 3),
        ("min", 3), ("max_inlier", 2), ("bias_x", 3), ("bias_y", 3),
        ("median_score", 2), ("median_peak_ratio", 2), ("outliers_flagged_pct", 0),
        ("good_rejected_pct", 0), ("median_pct_of_target", 2), ("ms", 2),
    )  # fmt: skip
    body, last = [], ""
    for s in summary:
        cls = ' class="first"' if s["case"] != last else ""
        last = str(s["case"])
        cells = "".join(f"<td>{fmt(fnum(s, k), d)}</td>" for k, d in keys)
        body.append(
            f"<tr{cls}><td>{s['case'] if cls else ''}</td><td>{s['method']}</td>"
            f"<td>{s['n']}</td>{cells}</tr>"
        )
    return f'<div class="card"><table><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def describe(meta: dict[str, object]) -> str:
    """Lists of scenes and conditions from `dataset.json`, if present."""
    out = ""
    for key, title in (
        ("scenes", "Scenes"),
        ("conditions", "Conditions (applied to the target image only)"),
    ):
        items = meta.get(key)
        if isinstance(items, dict):
            li = "".join(
                f"<li><b>{html.escape(k)}</b>: {html.escape(str(v))}</li>"
                for k, v in items.items()
            )
            out += f"<h3>{title}</h3><ul>{li}</ul>"
    return out


def shade(v: float, kind: str) -> tuple[str, str]:
    """Cell style and text of a value: `pct` (0-100 %) or `px` (log scale 0.02-2 px)."""
    if np.isnan(v):
        return "", "-"
    if kind == "pct":
        t, text = v / 100, (f"{v:.1f}" if v < 10 else f"{v:.0f}")
    else:
        t = float(np.log10(max(v, 1e-9) / 0.02) / 2)
        text = f"{v:.3f}" if v < 1 else (f"{v:.2f}" if v < 10 else f"{v:.0f}")
    colour, light = ramp(float(t))
    return f"background:{colour};color:{'#fff' if light else '#191919'}", text


def render_matrix(
    label_head: list[str],
    labels: list[list[str]],
    values: list[list[float]],
    columns: list[str],
    kind: str,
    groups: list[int] | None = None,
) -> str:
    """Shaded table of label cells and values; the best of each column is outlined.

    The best is the lowest value, within its group.
    """
    groups = groups if groups is not None else [0] * len(values)
    best: dict[tuple[int, int], float] = {}
    worst: dict[tuple[int, int], float] = {}
    for g, vals in zip(groups, values, strict=True):
        for j, v in enumerate(vals):
            if not np.isnan(v):
                best[(g, j)] = min(best.get((g, j), np.inf), v)
                worst[(g, j)] = max(worst.get((g, j), -np.inf), v)
    head = "".join(f'<th class="lab">{h}</th>' for h in label_head) + "".join(
        f"<th>{h}</th>" for h in columns
    )
    body, prev = [], None
    for lab, g, vals in zip(labels, groups, values, strict=True):
        cells = "".join(
            f"<td{'' if i == 0 else ' class=param'}>{c}</td>" for i, c in enumerate(lab)
        )
        shared = sum(1 for gg in groups if gg == g) > 1
        for j, v in enumerate(vals):
            style, text = shade(v, kind)
            is_best = (
                shared
                and (g, j) in best
                and abs(v - best[(g, j)]) < 1e-12
                and worst[(g, j)] - best[(g, j)] > 1e-9
            )
            cells += (
                f'<td{" class=best" if is_best else ""} style="{style}">{text}</td>'
            )
        sep = ' class="first"' if prev is not None and g != prev else ""
        prev = g
        body.append(f"<tr{sep}>{cells}</tr>")
    return (
        f'<div class="card"><table class="heat"><thead><tr>{head}</tr></thead>'
        f"<tbody>{''.join(body)}</tbody></table></div>"
    )


def mean_of(values: list[float], kind: str) -> float:
    """Mean over the conditions: arithmetic for percentages, geometric for errors in px.

    The geometric mean keeps the 20 px errors of the hardest conditions from
    hiding the differences among the others.
    """
    v = np.array(values, dtype=float)
    if kind == "pct":
        return float(np.nanmean(v))
    return float(np.exp(np.nanmean(np.log(np.maximum(v, 1e-6)))))


def swatch(name: str) -> str:
    """Colour square of a plotted method (nothing for the others)."""
    return (
        f'<i class="sw" style="background:var(--{css(name)})"></i>'
        if name in PLOTTED
        else ""
    )


SHORT = {
    "zncc": "ZNCC",
    "oc": "OC",
    "auto": "auto",
    "none": "-",
    "wallis": "Wallis",
    "clahe": "CLAHE",
    "parabola": "parabola",
    "ecc_translation": "ECC transl.",
    "ecc_affine": "ECC affine",
    "wallis3": "Wallis +-3 px",
    "zncc3": "ZNCC +-3 px",
}


def short_final(m: Method) -> str:
    """Compact final step for the matrices."""
    if m.second_stage != "-":
        return "2nd: " + SHORT[m.second_stage]
    return SHORT[m.subpixel] if m.subpixel != "none" else "integer peak"


def final_label(m: Method) -> str:
    """Readable final step of a method."""
    if m.second_stage != "-":
        return f"2nd stage: {LABELS[m.second_stage]}"
    return LABELS[m.subpixel] if m.subpixel != "none" else "integer peak"


def pooled_stats(
    rows: list[Row], methods: dict[str, Method], conditions: list[str]
) -> dict[tuple[str, str], dict[str, float]]:
    """Statistics per method and condition, all scenes pooled."""
    out = {}
    for name in methods:
        for cond in conditions:
            sel = [r for r in rows if r["method"] == name and r["condition"] == cond]
            if sel:
                out[(name, cond)] = stats(sel)
    return out


def overall(
    pooled: dict[tuple[str, str], dict[str, float]], name: str, conditions: list[str]
) -> dict[str, float]:
    """Mean over the conditions (equal weight) of the main statistics of a method."""

    def mean(key: str) -> float:
        kind = "pct" if key.endswith("pct") or key in ("nmad", "ms") else "px"
        return mean_of([pooled[(name, c)][key] for c in conditions], kind)

    return {
        "outlier_pct": mean("outlier_pct"),
        "inaccurate_pct": mean("inaccurate_pct"),
        "median": mean("median"),
        "nmad": mean("nmad"),
        "ms": mean("ms"),
    }


def methods_table(methods: list[Method], half: int, radius: int) -> str:
    """The parameters of every compared method."""
    head = "".join(
        f"<th>{h}</th>"
        for h in (
            "method",
            "first stage",
            "preprocessing",
            "sub-pixel",
            "second stage",
            "template",
            "search radius",
            "spec",
        )
    )
    body = []
    for m in methods:
        second = LABELS[m.second_stage] if m.second_stage != "-" else "-"
        sub = LABELS[m.subpixel] if m.subpixel != "none" else "integer peak"
        body.append(
            f"<tr><td>{swatch(m.name)}<b>{html.escape(m.name)}</b></td>"
            f"<td class=param>{LABELS[m.similarity]}</td><td class=param>{LABELS[m.preprocess]}</td>"
            f"<td class=param>{sub}</td><td class=param>{second}</td>"
            f"<td class=param>{2 * half + 1} px</td><td class=param>+-{radius} px</td>"
            f'<td class="param mono">{html.escape(m.spec)}</td></tr>'
        )
    return f'<div class="card"><table><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def leaderboard(
    order: list[str], methods: dict[str, Method], over: dict[str, dict[str, float]]
) -> str:
    """Methods ranked by the mean outlier rate over the conditions."""
    cols = (
        "#",
        "method",
        "first stage",
        "preprocessing",
        "final step",
        "outliers %",
        "inaccurate %",
        "median [px] (geo. mean)",
        "inlier NMAD [px]",
        "ms / match",
    )
    head = "".join(
        f'<th class="lab">{h}</th>' if i < 5 else f"<th>{h}</th>"
        for i, h in enumerate(cols)
    )
    body = []
    for rank, name in enumerate(order, 1):
        m, o = methods[name], over[name]
        cells = ""
        for key, kind in (
            ("outlier_pct", "pct"),
            ("inaccurate_pct", "pct"),
            ("median", "px"),
            ("nmad", "px"),
        ):
            style, text = shade(o[key], kind)
            cells += f'<td style="{style}">{text}</td>'
        body.append(
            f'<tr><td>{rank}</td><td class="name">{swatch(name)}<b>{html.escape(name)}</b></td>'
            f"<td class=param>{LABELS[m.similarity]}</td><td class=param>{LABELS[m.preprocess]}</td>"
            f"<td class=param>{final_label(m)}</td>{cells}<td>{o['ms']:.2f}</td></tr>"
        )
    return f'<div class="card"><table class="heat"><thead><tr>{head}</tr></thead><tbody>{"".join(body)}</tbody></table></div>'


def factor_groups(methods: list[Method]) -> list[tuple[str, str, str, list[Method]]]:
    """`(factor, value, label, methods)` for every value of every factor that varies."""

    def name(v: str) -> str:
        return "none" if v == "none" else SHORT[v]

    factors = (
        ("first stage", lambda m: m.similarity, name),
        ("preprocessing", lambda m: m.preprocess, name),
        (
            "final step",
            lambda m: m.final_step,
            lambda v: ("2nd stage: " + SHORT[v]) if v in SECOND_STAGES else name(v),
        ),
    )
    out = []
    for title, key, label in factors:
        values = list(dict.fromkeys(key(m) for m in methods))
        if len(values) > 1:
            out += [
                (title, v, label(v), [m for m in methods if key(m) == v])
                for v in values
            ]
    return out


def factor_section(
    methods: dict[str, Method],
    pooled: dict[tuple[str, str], dict[str, float]],
    conditions: list[str],
) -> str:
    """Mean outlier rate and median error by value of each choice (marginal means)."""
    pool = [
        m for m in methods.values() if m.final_step != "none"
    ]  # integer-peak baseline apart
    groups = factor_groups(pool)
    if not groups:
        return "<p class=sub>Only one value of every choice was compared, so there is nothing to separate.</p>"
    combos = {(m.similarity, m.preprocess, m.final_step) for m in pool}
    expected = (
        len({m.similarity for m in pool})
        * len({m.preprocess for m in pool})
        * len({m.final_step for m in pool})
    )
    balanced = len(combos) == expected == len(pool)
    note = (
        "The selection is a full grid, so each row averages over the same mix of the other choices."
        if balanced
        else "<b>Caution:</b> the selection is not a full grid (use <code>--grid</code>), so the rows average over different mixes of the other choices and differences can come from those."
    )
    out = f"<p class=sub>Each row is the mean over the methods that use that value. {note}</p>"
    factor_ids = {t: i for i, t in enumerate(dict.fromkeys(g[0] for g in groups))}
    for metric, kind, title in (
        ("outlier_pct", "pct", "Outliers [%]"),
        ("median", "px", "Median error [px]"),
    ):
        labels, values, gids = [], [], []
        for factor, _, label, ms in groups:
            vals = [
                float(np.nanmean([pooled[(m.name, c)][metric] for m in ms]))
                for c in conditions
            ]
            labels.append(
                [
                    f"{factor}: <b>{label}</b>",
                    f"{len(ms)} method{'s' if len(ms) > 1 else ''}",
                ]
            )
            values.append([*vals, mean_of(vals, kind)])
            gids.append(factor_ids[factor])
        out += f"<h3>{title}</h3>" + render_matrix(
            ["choice", "n"], labels, values, [*conditions, "mean"], kind, gids
        )
    return out


def build_report(
    meta: dict[str, object],
    rows: list[Row],
    summary: list[Row],
    cases: list[Case],
    gallery: list[tuple[dict[str, str], str, list[Row]]],
    methods: dict[str, Method],
    order: list[str],
    scatter_conditions: list[str],
    dataset: Path,
    discriminate: list[Row],
) -> str:
    """Assemble the HTML report."""
    scenes = list(dict.fromkeys(c["scene"] for c in cases))
    conditions = list(dict.fromkeys(c["condition"] for c in cases))
    first = methods[PLOTTED[0]].params
    half, radius = first.half_template, first.search_radius
    legend = "".join(
        f'<span><i style="background:var(--{css(m)})"></i>{html.escape(m)}</span>'
        for m in PLOTTED
    )
    n_pairs = len({(r["case"], r["index"]) for r in rows})
    pooled = pooled_stats(rows, methods, conditions)
    over = {n: overall(pooled, n, conditions) for n in methods}
    cols = [*conditions, "mean"]
    ordered = [methods[n] for n in order]

    def matrix(metric: str, kind: str) -> str:
        labels = [
            [
                swatch(m.name) + f"<b>{html.escape(m.name)}</b>",
                SHORT[m.similarity],
                SHORT[m.preprocess],
                short_final(m),
            ]
            for m in ordered
        ]
        values = []
        for m in ordered:
            vals = [pooled[(m.name, c)][metric] for c in conditions]
            values.append([*vals, mean_of(vals, kind)])
        return render_matrix(
            ["method", "first stage", "preprocessing", "final step"],
            labels,
            values,
            cols,
            kind,
        )

    by_scene = ""
    for name in PLOTTED:
        by_scene += f"<details><summary>{swatch(name)}<b>{html.escape(name)}</b>: by scene and condition</summary>"
        for metric, title in (
            ("median", "Median error [px]"),
            ("outlier_pct", f"Outliers [%] (> {OUTLIER_PX:g} px or no match)"),
        ):
            by_scene += f"<h3>{title}</h3>" + heat_table(
                summary, name, metric, scenes, conditions
            )
        by_scene += "</details>"

    ecdfs = ""
    for cond in conditions:
        series = {}
        for m in PLOTTED:
            sel = [r for r in rows if r["condition"] == cond and r["method"] == m]
            errs = [fnum(r, "err") for r in sel if not np.isnan(fnum(r, "err"))]
            series[m] = (errs, max(len(sel), 1))
        ecdfs += f'<div class="card chart"><h3>{html.escape(cond)}</h3>{ecdf_svg(cond, series)}</div>'

    offset_charts = "".join(
        f'<div class="card chart"><h3>{title}</h3>{offset_svg(title, offset_rates(rows, thr), radius)}</div>'
        for title, thr in (
            (f"outliers (error > {OUTLIER_PX:g} px or no match)", OUTLIER_PX),
            (f"inaccurate (error > {INACCURATE_PX:g} px or no match)", INACCURATE_PX),
        )
    )

    scatters = ""
    for cond in scatter_conditions:
        for scene in scenes:
            case = f"{scene}-{cond}"
            panels = ""
            for m in PLOTTED:
                pts = [
                    (
                        fnum(r, "err_x"),
                        fnum(r, "err_y"),
                        f"pair {r['index']}: dx {fnum(r, 'err_x'):+.2f}, dy {fnum(r, 'err_y'):+.2f} px, score {fnum(r, 'score'):.2f}",
                    )
                    for r in rows
                    if r["case"] == case
                    and r["method"] == m
                    and not np.isnan(fnum(r, "err"))
                ]
                panels += f'<div class="card chart"><h3>{html.escape(m)}</h3>{scatter_svg(case, m, pts)}</div>'
            scatters += f"<h3>{html.escape(case)}</h3>{panels}"

    figs = []
    for scene in scenes:
        figs.append(f"<h3>{html.escape(scene)}</h3>")
        for pair, img, res in gallery:
            if pair.get("scene") != scene:
                continue
            by = {str(r["method"]): r for r in res}
            errs = ", ".join(
                f"{m} {fnum(by[m], 'err'):.2f}" for m in PLOTTED if m in by
            )
            figs.append(
                f'<figure><a href="{img}"><img src="{img}" alt="{html.escape(pair["case"])}"></a>'
                f"<figcaption><b>{html.escape(pair['case'])}</b>, pair {pair.get('index', '')}. "
                f"Error [px]: {errs}. Score of {html.escape(PLOTTED[0])} {fnum(by[PLOTTED[0]], 'score'):.2f}. "
                f'Raw: <a href="{dataset / pair["reference"]}">reference</a>, <a href="{dataset / pair["target"]}">target</a>.</figcaption></figure>'
            )

    n_plot = len(PLOTTED)
    nav = "".join(
        f'<a href="#{i}">{t}</a>'
        for i, t in (
            ("methods", "Methods"),
            ("glance", "At a glance"),
            ("choices", "Effect of each choice"),
            ("scenes", "By scene"),
            ("curves", "Distributions"),
            ("capture", "Capture range"),
            ("vectors", "Error vectors"),
            ("quality", "Quality values"),
            ("examples", "Examples"),
            ("boxes", "Box plots"),
            ("numbers", "All numbers"),
        )
    )
    return f"""<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Template matching evaluation</title>
<style>{CSS}</style></head><body><main>
<h1>Template matching evaluation</h1>
<p class="sub">Dataset <code>{html.escape(str(dataset))}</code>: {len(cases)} cases, {n_pairs} pairs, {len(methods)} methods. Error = estimated minus true position in the target; <b>inaccurate</b> = error above {INACCURATE_PX:g} px (still matched), <b>outlier</b> = error above {OUTLIER_PX:g} px or no match (a complete error); <b>inlier</b> statistics use the matches that are not outliers.</p>
<nav>{nav}</nav>

<details class="guide"><summary><b>How to read this report</b></summary>
<ul>
<li><b>Methods</b>: the choices each method makes (first stage, preprocessing, sub-pixel or second stage) and its parameters.</li>
<li><b>At a glance</b>: methods ranked by their mean outlier rate over the conditions, then methods x conditions tables (darker = worse; the best of each column is outlined). Start here.</li>
<li><b>Effect of each choice</b>: the same tables averaged over the methods that share a choice, to see what the first stage, the preprocessing or the final step contribute.</li>
<li>The figures (distributions, capture range, error vectors, examples, box plots) show the {n_plot} best methods, in colour; use <code>--plot</code> to pick others. Hover a mark for its numbers.</li>
<li>Outliers are mostly decided by the first stage; the sub-pixel step changes the precision of the matches that worked (see the NMAD tables).</li>
</ul></details>

<h2 id="methods">Methods compared</h2>
<p class="sub">Template {2 * half + 1} px, search radius +-{radius} px. A method is written <span class="mono">first stage / preprocessing / sub-pixel [/ second stage]</span>; the second stage re-matches within 3 px of the first-stage result.</p>
{methods_table(ordered, half, radius)}
<details><summary>Dataset: scenes and conditions</summary>{describe(meta)}</details>

<h2 id="glance">At a glance</h2>
<h3>Ranking</h3>
<p class="sub">Mean over the {len(conditions)} conditions (equal weight) of the pooled results of all scenes; sorted by outliers, then median error.</p>
{leaderboard(order, methods, over)}
<h3>Outliers [%] (error &gt; {OUTLIER_PX:g} px or no match)</h3>
{matrix("outlier_pct", "pct")}
<h3>Median error [px]</h3>
{matrix("median", "px")}
<h3>Precision of the inliers: NMAD [px]</h3>
<p class="sub">Robust standard deviation per axis of the matches that are not outliers (1.4826 x median absolute deviation).</p>
{matrix("nmad", "px")}

<h2 id="choices">Effect of each choice</h2>
{factor_section(methods, pooled, conditions)}

<h2 id="scenes">By scene</h2>
<p class="sub">Scene x condition tables of the {n_plot} plotted methods (open one).</p>
{by_scene}

<h2 id="curves">Error distribution per condition</h2>
<p class="sub">Fraction of the pairs of all scenes with an error below x; a curve that stops below 1 has outliers beyond {ECDF_MAX:g} px or failed matches.</p>
<div class="legend">{legend}</div>
<div class="grid-charts">{ecdfs}</div>

<h2 id="capture">Capture range: outliers against the initial guess error</h2>
<p class="sub">Share of the pairs of all conditions that end above the threshold, by how far the initial guess was from the truth. The search radius is larger than every offset, so the truth is always inside the search window and an outlier is a real matching failure.</p>
<div class="legend">{legend}</div>
<div class="grid-charts">{offset_charts}</div>

<h2 id="vectors">Error vectors</h2>
<p class="sub">Each dot is one pair; the cross is the mean (a bias). Axes +-{SCATTER_LIM:g} px; a hollow dot is beyond them.</p>
<div class="legend">{legend}</div>
<div class="row">{scatters}</div>

<h2 id="quality">Can the quality values flag the bad matches?</h2>
<p class="sub">AUC of each quality value for telling a good match (error up to {OUTLIER_PX:g} px) from an outlier, for the best method ({html.escape(PLOTTED[0])}): 1 = perfect, 0.5 = chance, below 0.5 = inverted. Groups with fewer than 5 outliers or 5 good matches are left out.</p>
{discrimination_table(discriminate)}

<h2 id="examples">Examples</h2>
<p class="sub">Left to right: reference with the template box; target around the true position (white cross) with the estimates of the plotted methods (rings, colours as above); similarity surface of the first stage over the search window (darker = higher), true position as a white cross. Click an image for full size.</p>
<div class="legend">{legend}</div>
{"".join(figs)}

<h2 id="boxes">Summary: error distributions of all results</h2>
<p class="sub">Position error of every pair, one box per plotted method. Box = quartiles, line = median, whiskers = 1.5 x IQR, dots beyond; log axis, failed matches at the top. Dashed: {INACCURATE_PX:g} px and {OUTLIER_PX:g} px.</p>
<div class="legend">{legend}</div>
<div class="card">{boxplot_svg("by condition", error_groups(rows, "condition", conditions))}</div>
<h3>By scene (all conditions pooled)</h3>
<div class="card">{boxplot_svg("by scene", error_groups(rows, "scene", scenes), height=340)}</div>

<h2 id="numbers">All numbers</h2>
<details><summary>Full table: every case and method</summary>{summary_table(summary)}</details>
<ul><li><code>methods.csv</code> the parameters of every method; <code>results.csv</code> one row per pair and method; <code>summary.csv</code> and <code>discrimination.csv</code> the tables above.</li>
<li>Reproduce: <code>python scripts/synth_matching.py</code> then <code>python scripts/eval_matching.py</code> (deterministic).</li></ul>
</main></body></html>"""


def main() -> None:
    """Evaluate a dataset and write the outputs."""
    base = Path(__file__).resolve().parent.parent / "eval_out"
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--dataset", type=Path, default=base / "synthetic")
    parser.add_argument("--out", type=Path, default=base / "matching")
    parser.add_argument("--half-template", type=int, default=15)
    parser.add_argument("--search-radius", type=int, default=40)
    parser.add_argument(
        "--outlier-px",
        type=float,
        default=DEFAULT_OUTLIER_PX,
        help="error above which (or no match) a result is an outlier",
    )
    parser.add_argument(
        "--examples", type=int, default=1, help="example pairs per case"
    )
    parser.add_argument("--scatter-conditions", default="affine,hard")
    parser.add_argument(
        "--methods",
        default=None,
        help=f"comma-separated presets ({', '.join(PRESETS)}) or specs "
        "'similarity/preprocessing/subpixel[/second]', e.g. oc/wallis/ecc_translation; "
        "default: none,parabola,ecc_translation,ecc_affine",
    )
    parser.add_argument(
        "--grid",
        action="store_true",
        help="all combinations of first stage x preprocessing x final step",
    )
    parser.add_argument(
        "--plot",
        default="",
        help="methods drawn in the figures (<= 4); default: the 4 best",
    )
    args = parser.parse_args()
    global OUTLIER_PX  # run-wide setting read by the statistics
    OUTLIER_PX = args.outlier_px

    root: Path = args.dataset
    with (root / "pairs.csv").open() as f:
        pairs = list(csv.DictReader(f))
    meta: dict[str, object] = {}
    if (root / "dataset.json").exists():
        meta = json.loads((root / "dataset.json").read_text())
    cases: list[Case] = list(meta.get("cases", []))  # type: ignore[call-overload]
    if not cases:
        for name in dict.fromkeys(p["case"] for p in pairs):
            first = next(p for p in pairs if p["case"] == name)
            cases.append(
                {
                    "name": name,
                    "scene": first.get("scene", ""),
                    "condition": first.get("condition", ""),
                }
            )

    names = [m for m in (args.methods or "").split(",") if m]
    if args.grid:
        names = [*grid_specs(), *names]
    elif not names:
        names = ["none", "parabola", "ecc_translation", "ecc_affine"]
    methods: dict[str, Method] = {}
    for n in names:
        m = parse_method(n, args.half_template, args.search_radius)
        if all(m.spec != k.spec for k in methods.values()):
            methods[m.name] = m

    rows = evaluate(root, pairs, {n: m.params for n, m in methods.items()})
    conditions = list(dict.fromkeys(c["condition"] for c in cases))
    pooled = pooled_stats(rows, methods, conditions)
    over = {n: overall(pooled, n, conditions) for n in methods}
    order = sorted(methods, key=lambda n: (over[n]["outlier_pct"], over[n]["median"]))
    if args.plot:
        chosen = [m for m in args.plot.split(",") if m]
        unknown = [m for m in chosen if m not in methods]
        if unknown:
            raise SystemExit(f"--plot: {unknown} not among the methods {list(methods)}")
    else:
        chosen = [n for n in order if methods[n].final_step != "none"][
            : len(SLOT_LIGHT)
        ]
    if not chosen or len(chosen) > len(SLOT_LIGHT):
        raise SystemExit(f"plot 1 to {len(SLOT_LIGHT)} methods")
    PLOTTED[:] = chosen
    summary = summarise(rows, cases, methods)

    out: Path = args.out
    (out / "images" / "gallery").mkdir(parents=True, exist_ok=True)
    gallery = []
    for case in cases:
        for pair in [p for p in pairs if p["case"] == case["name"]][: args.examples]:
            res = [
                r
                for r in rows
                if r["case"] == pair["case"]
                and str(r["index"]) == pair.get("index", "")
            ]
            est = {
                str(r["method"]): (fnum(r, "est_u"), fnum(r, "est_v"))
                for r in res
                if r["method"] in PLOTTED and r["est_u"] != ""
            }
            name = f"images/gallery/{pair['case']}_{pair.get('index', '')}.png"
            example_image(pair, root, est, methods[PLOTTED[0]].params).save(out / name)
            gallery.append((pair, name, res))

    write_csv(out / "results.csv", rows)
    write_csv(out / "summary.csv", summary)
    write_csv(
        out / "methods.csv",
        [
            {
                "method": m.name,
                "spec": m.spec,
                "similarity": m.similarity,
                "preprocess": m.preprocess,
                "subpixel": m.subpixel,
                "second_stage": m.second_stage,
                "half_template": m.params.half_template,
                "search_radius": m.params.search_radius,
            }
            for m in methods.values()
        ],
    )
    discriminate = discrimination(rows, conditions, PLOTTED[0])
    write_csv(out / "discrimination.csv", discriminate)
    scatter = [c for c in args.scatter_conditions.split(",") if c]
    report = build_report(
        meta,
        rows,
        summary,
        cases,
        gallery,
        methods,
        order,
        scatter,
        root.resolve(),
        discriminate,
    )
    (out / "report.html").write_text(report)
    print(
        f"wrote {out / 'report.html'}  ({len(methods)} methods, plotted: {', '.join(PLOTTED)})"
    )

    print(f"\nranking: mean over conditions, outliers > {OUTLIER_PX:g} px")
    print("  #  method".ljust(34) + "outliers %   median px   NMAD px")
    for i, n in enumerate(order[:12], 1):
        o = over[n]
        print(
            f"{i:3d}  {n[:28]:28s}  {o['outlier_pct']:8.1f}   {o['median']:9.3f}   {o['nmad']:7.3f}"
        )


if __name__ == "__main__":
    main()
