r"""Validate single-measurement block matching against manual measurements.

For every point of a project with at least `--min-obs` manual measurements, one
(the first by image name, or `--reference-rule median`) is kept as the template
source and the others are hidden; the point is then searched in the hidden images
with `match_points` (block mode: epipolar band, optional template warp) and each
result is compared with the hidden manual measurement, which is the ground truth
(it is a click, so a good part of the error is the click's: about 0.5 px).

Usage (first test, enrich aerial block, 2 and 3 manual clicks kept per point):
    uv run python scripts/eval_block_real.py sandbox/enrich-nadir-2/collimation.json \\
        --n-ref 1,2,3 --min-obs 4 --warp none,bisector --out eval_out/enrich_block_refs --gallery

Usage (Belvedere stereo pair of 16/10, both directions, the grid below):
    uv run python scripts/eval_block_real.py \\
        ~/data/polimi/belvedere/cameras/stereosfm/proc/20261016_1500/collimation.json \\
        --warp none,facing,bisector --band-px 4,15,45 --half-template 15,30 \\
        --direction forward,reverse --gallery --out eval_out/belvedere_block_20261016

Comma lists are swept as a grid. `--preset`, `--min-obs` (2 for a stereo pair),
`--max-pairs`, `--max-back-px`, `--outlier-px` are single values.

Prints, per configuration: pairs, found, errors (median, NMAD, share above 1 / 5
px / outliers), and the share of what the automatic policy would accept that is
wrong. With `--out` also writes one CSV row per pair.
"""

from __future__ import annotations

import argparse
import csv
import functools
import itertools
import json
import math
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from gcp_collimator import AcceptPolicy, load_project, match_points
from gcp_collimator.api import list_images, load_orientation
from gcp_collimator.orientation import Orientation
from gcp_collimator.predict import locate_point, predict_point
from gcp_collimator.project import Point, Project
from gcp_collimator.refine import params_from_preset


def run(project_path: Path, warp: str, preset: str, band_px: float, min_obs: int, reverse: bool, half: int,
        max_pairs: int | None, back: float, n_ref: int = 1, use_world: bool = False, ref_select: str = "first") -> list[dict]:  # fmt: skip
    """One row per hidden measurement for one configuration.

    World coordinates of the points are ignored unless `use_world`.
    `n_ref` manual clicks per point (the first ones by image name, the last ones
    with `reverse`) are kept; with 1 the point is searched along the epipolar
    curve, with 2 or more it is triangulated and searched around the projection.
    """
    base = load_project(project_path)
    truth: dict[tuple[str, str], tuple[float, float]] = {}
    refs: dict[str, list[str]] = {}
    for label, point in base.points.items():
        manual = sorted(
            n
            for n in point.observations
            if n not in point.matches  # accepted matches are not manual clicks
        )
        if len(manual) < max(min_obs, n_ref + 1):
            continue
        if reverse:
            manual.reverse()
        if ref_select == "spread":  # evenly along the list: wide convergence angles
            chosen = [manual[round(i)] for i in np.linspace(0, len(manual) - 1, n_ref)]
        else:
            chosen = manual[:n_ref]
        refs[label] = chosen
        for name in manual:
            if name not in chosen:
                truth[(label, name)] = point.observations[name]
    rows: list[dict] = []
    policy = AcceptPolicy(mode="auto", max_back_px=back)
    params = params_from_preset(preset)
    if half:
        params = replace(params, half_template=half)
    nan = math.nan
    angles = _view_angles(base, refs, truth)
    for label in sorted({k[0] for k in truth}):
        project = load_project(project_path)
        point = project.points[label]
        point.observations = {n: point.observations[n] for n in refs[label]}
        point.matches = {}
        if not use_world:
            point.world = None  # else a georeferenced project predicts from it
        hidden = [n for (lab, n) in truth if lab == label]
        if max_pairs is not None:
            hidden = hidden[: max(max_pairs // 20, 1)]
        started = time.perf_counter()
        report = match_points(
            project, labels=[label], images=hidden, params=params, policy=policy,
            warp=warp, band_px=band_px,
        )  # fmt: skip
        ms = 1000 * (time.perf_counter() - started) / max(len(hidden), 1)
        found = {o.image: o for o in report.outcomes}
        for name in hidden:
            o = found.get(name)
            true = truth[(label, name)]
            uv = o.result.uv if o and o.result.uv else None
            reference = o.reference if o else refs[label][0]
            guess = o.guess if o else (nan, nan)
            rows.append(
                {
                    "label": label, "image": name, "reference": reference,
                    "n_ref": n_ref, "refs": "|".join(refs[label]), "warp": warp,
                    "source": o.source if o else "",
                    "angle_deg": angles.get((label, name), nan),
                    "status": o.status if o else "skipped",
                    "err": math.dist(uv, true) if uv else nan,
                    "pred_err": math.dist(guess, true) if o and not math.isnan(guess[0]) else nan,
                    "ref_u": base.points[label].observations[reference][0],
                    "ref_v": base.points[label].observations[reference][1],
                    "true_u": true[0], "true_v": true[1],
                    "pred_u": guess[0], "pred_v": guess[1],
                    "est_u": uv[0] if uv else nan, "est_v": uv[1] if uv else nan,
                    "peak_ratio": o.result.peak_ratio if o else nan,
                    "score": o.result.score if o else nan,
                    "reason": o.reason if o else "",
                    "ms": ms,
                }
            )  # fmt: skip
    return rows


def _direction(
    orientation: Orientation, point: Point, name: str, xyz: np.ndarray
) -> np.ndarray | None:
    """Unit vector from the 3D point to the camera of image `name`."""
    ray = orientation.ray(name, np.asarray(point.observations[name], float))
    if ray is None:
        return None
    v = ray[0] - xyz
    return v / np.linalg.norm(v)


def _view_angles(
    project: Project,
    refs: dict[str, list[str]],
    truth: dict[tuple[str, str], tuple[float, float]],
) -> dict[tuple[str, str], float]:
    """Angle [deg] at the 3D point between the target camera and the nearest reference.

    The point is triangulated from all its manual measurements (the truth, which
    the matching never sees); empty without an orientation.
    """
    try:
        orientation = load_orientation(project)[0]
    except Exception:  # no reconstruction in the project
        return {}
    out: dict[tuple[str, str], float] = {}
    for label, point in project.points.items():
        xyz = locate_point(orientation, point)[0] if label in refs else None
        if xyz is None:
            continue
        found = (_direction(orientation, point, n, xyz) for n in refs[label])
        ref_dirs = [d for d in found if d is not None]
        for lab, name in truth:
            d = _direction(orientation, point, name, xyz) if lab == label else None
            if d is not None and ref_dirs:
                cos = max(float(np.dot(d, r)) for r in ref_dirs)
                out[(label, name)] = math.degrees(math.acos(np.clip(cos, -1, 1)))
    return out


@functools.lru_cache(maxsize=4)
def _load(path: Path) -> Image.Image:
    """Image as RGB (cached: the same two images serve every row)."""
    return Image.open(path).convert("RGB")


@functools.lru_cache(maxsize=4)
def _overview(path: Path, width: int) -> Image.Image:
    """Image scaled to `width` px (cached)."""
    img = _load(path)
    return img.resize((width, round(img.height * width / img.width)), Image.BILINEAR)


def _crop(
    img: Image.Image, uv: tuple[float, float], half: int = 80, zoom: int = 2
) -> Image.Image:
    """Zoomed window of `img` around `uv` (COLMAP pixels), black outside the image."""
    x, y = uv[0] - 0.5, uv[1] - 0.5
    box = (round(x) - half, round(y) - half, round(x) + half + 1, round(y) + half + 1)
    out = Image.new("RGB", (2 * half + 1, 2 * half + 1))
    out.paste(img.crop(box), (0, 0))
    return out.resize((out.width * zoom, out.height * zoom), Image.LANCZOS)


def _mark(
    draw: ImageDraw.ImageDraw,
    centre: tuple[float, float],
    uv: tuple[float, float],
    colour: str,
    shape: str,
    zoom: int = 2,
    half: int = 80,
) -> None:
    """Marker of `uv` in a crop centred on `centre`, if inside it."""
    px = (uv[0] - centre[0] + half + 0.5) * zoom
    py = (uv[1] - centre[1] + half + 0.5) * zoom
    if not (0 <= px < (2 * half + 1) * zoom and 0 <= py < (2 * half + 1) * zoom):
        return
    r = 9
    if shape == "circle":
        draw.ellipse((px - r, py - r, px + r, py + r), outline=colour, width=2)
    elif shape == "x":
        draw.line((px - r, py - r, px + r, py + r), fill=colour, width=2)
        draw.line((px - r, py + r, px + r, py - r), fill=colour, width=2)
    else:
        draw.line((px - r, py, px + r, py), fill=colour, width=2)
        draw.line((px, py - r, px, py + r), fill=colour, width=2)


def draw_pair(
    folder: Path, row: dict, curves: list[list[tuple[float, float]]] | None, out: Path
) -> None:
    """Composite: reference crop | truth crop | match crop, and the target overview.

    Green circle: the manual measurement (truth); red cross: the match; yellow
    cross: the reference click; blue x: the prediction the search started from;
    cyan: the epipolar curve of the reference click (single measurement only).
    """
    ref = _load(folder / row["reference"])
    tgt = _load(folder / row["image"])
    ref_uv = (row["ref_u"], row["ref_v"])
    true = (row["true_u"], row["true_v"])
    est = (row["est_u"], row["est_v"])
    pred = (row["pred_u"], row["pred_v"])
    has_est = not math.isnan(est[0])
    a = _crop(ref, ref_uv)
    _mark(ImageDraw.Draw(a), ref_uv, ref_uv, "yellow", "cross")
    b = _crop(tgt, true)
    db = ImageDraw.Draw(b)
    _mark(db, true, true, "lime", "circle")
    if has_est:
        _mark(db, true, est, "red", "cross")
    if not math.isnan(pred[0]):
        _mark(db, true, pred, "deepskyblue", "x")
    c = _crop(tgt, est if has_est else true)
    dc = ImageDraw.Draw(c)
    _mark(dc, est if has_est else true, true, "lime", "circle")
    if has_est:
        _mark(dc, est, est, "red", "cross")
    width = a.width * 3
    scale = width / tgt.width
    over = _overview(folder / row["image"], width).copy()
    do = ImageDraw.Draw(over)
    for line in curves or []:
        do.line([(x * scale, y * scale) for x, y in line], fill="cyan", width=1)
    marks = (
        (true, "lime", "circle"),
        (est, "red", "cross"),
        (pred, "deepskyblue", "x"),
    )
    for uv, colour, shape in marks:
        if not math.isnan(uv[0]):
            r = 10
            px, py = uv[0] * scale, uv[1] * scale
            if shape == "circle":
                do.ellipse((px - r, py - r, px + r, py + r), outline=colour, width=2)
            elif shape == "x":
                do.line((px - r, py - r, px + r, py + r), fill=colour, width=2)
                do.line((px - r, py + r, px + r, py - r), fill=colour, width=2)
            else:
                do.line((px - r, py, px + r, py), fill=colour, width=2)
                do.line((px, py - r, px, py + r), fill=colour, width=2)
    head = 34
    sheet = Image.new("RGB", (width, head + a.height + over.height), "black")
    sheet.paste(a, (0, head))
    sheet.paste(b, (a.width, head))
    sheet.paste(c, (2 * a.width, head))
    sheet.paste(over, (0, head + a.height))
    ImageDraw.Draw(sheet).text(
        (4, 2),
        f"point {row['label']}  {row['direction']} refs={row['n_ref']} {row['source']} h={row['half_template']} band={row['band_px']:g} "
        f"warp={row['warp']}  {row['status']}  err {row['err']:.1f} px  "
        f"ratio {row['peak_ratio']:.2f}  score {row['score']:.2f}\n"
        "reference | target at manual click (green) | target at match (red) ; "
        "blue x = prediction, cyan = epipolar curve",
        fill="white",
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out, quality=82)


def write_gallery(
    project_path: Path, rows: list[dict], out: Path, limit: int = 12
) -> None:
    """Images of every row under `out/images` and `out/report.html` linking them."""
    base = load_project(project_path)
    project = load_project(project_path)
    orientation = load_orientation(project)[0]
    names = [i.name for i in list_images(project)]
    folder = project.sources.image_dir
    html = ["<meta charset=utf-8><title>block matching</title><style>body{font:14px sans-serif;"
            "background:#111;color:#ddd}img{width:480px;margin:4px;border:3px solid #444}"
            ".ok{border-color:#2a2}.bad{border-color:#a22}.pend{border-color:#aa2}</style>"
            "<h1>Block matching from manual references</h1><p>Green circle: manual click (truth); red cross: "
            "match; blue x: prediction; cyan: epipolar curve (one reference); border: green = within 5 px, yellow = not accepted and wrong, "
            "red = accepted and wrong. Click for full size.</p>"]  # fmt: skip
    by_cfg: dict[str, list[dict]] = {}
    for r in rows:
        cfg = (
            f"{r['direction']}_{r['ref_select']}{r['n_ref']}_h{r['half_template']}"
            f"_band{r['band_px']:g}_{r['warp']}"
        )
        by_cfg.setdefault(cfg, []).append(r)
    for cfg, group in by_cfg.items():
        # the worst rows first (not found = worst): they are what needs looking at
        group = sorted(
            group, key=lambda r: -(math.inf if math.isnan(r["err"]) else r["err"])
        )
        html.append(
            f"<h2>{cfg}: {len(group)} pairs, worst {min(limit, len(group))} shown</h2>"
        )
        for r in group[:limit]:
            point = project.points[r["label"]]
            point.observations = {
                n: base.points[r["label"]].observations[n] for n in r["refs"].split("|")
            }
            curves = predict_point(orientation, point, names)[r["image"]].epipolar
            rel = Path("images") / cfg / f"{r['label']}__{Path(r['image']).stem}.jpg"
            draw_pair(folder, r, curves, out / rel)
            good = r["err"] <= 5
            cls = "ok" if good else ("bad" if r["status"] == "accepted" else "pend")
            tip = f"{r['label']} in {r['image']}: err {r['err']:.1f} px, {r['status']}"
            html.append(
                f'<a href="{rel}"><img class="{cls}" src="{rel}" title="{tip}"></a>'
            )
    (out / "report.html").write_text("\n".join(html))


def _median(values: list[float]) -> float:
    """Median ignoring NaN (NaN if there is none)."""
    v = np.array(values, float)
    return float(np.median(v[~np.isnan(v)])) if (~np.isnan(v)).any() else math.nan


ANGLE_BINS = (0, 10, 20, 40, 60, 90, 181)


def angle_table(rows: list[dict], outlier_px: float) -> list[dict]:
    """Share of pairs within `outlier_px`, per configuration and viewing-angle bin."""
    out = []
    keys = ("direction", "ref_select", "n_ref", "half_template", "band_px", "warp")
    for cfg in dict.fromkeys(tuple(r[k] for k in keys) for r in rows):
        mine = [r for r in rows if tuple(r[k] for k in keys) == cfg]
        for lo, hi in itertools.pairwise(ANGLE_BINS):
            sel = [r for r in mine if lo <= r.get("angle_deg", math.nan) < hi]
            if sel:
                good = sum(r["err"] <= outlier_px for r in sel)
                out.append(dict(zip(keys, cfg, strict=True)) | {
                    "angle": f"{lo}-{hi}", "pairs": len(sel), "within_px": good,
                    "pct": round(100 * good / len(sel)),
                })  # fmt: skip
    return out


def summarise(rows: list[dict], outlier_px: float) -> str:
    """One line of statistics."""
    n = len(rows)
    err = np.array([r["err"] for r in rows])
    found = ~np.isnan(err)
    good = found & (err <= outlier_px)
    accepted = np.array([r["status"] == "accepted" for r in rows])
    wrong_accepted = accepted & ~good
    e = err[found]
    nmad = 1.4826 * np.median(np.abs(e - np.median(e))) if len(e) else math.nan
    return (
        f"{n:4d} pairs  found {found.sum():4d}  within {outlier_px:g} px {good.sum():4d} "
        f"({100 * good.sum() / max(n, 1):4.0f} %)  median {np.median(e) if len(e) else math.nan:6.2f}  "
        f"NMAD {nmad:6.2f}  <1px {np.sum(found & (err < 1)):4d}  accepted {accepted.sum():4d}  "
        f"wrong among accepted {wrong_accepted.sum():3d}  pred median {_median([r['pred_err'] for r in rows]):6.1f}  {np.mean([r['ms'] for r in rows]):6.0f} ms/pair"
    )


def main() -> None:
    """Command line: runs the grid of configurations and writes `--out`."""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("project", type=Path)
    p.add_argument(
        "--warp", default="none", help="comma list of none,facing,bisector,vertical"
    )
    p.add_argument("--band-px", default="4", help="comma list [px]")
    p.add_argument("--half-template", default="15", help="comma list [px]")
    p.add_argument("--n-ref", default="1", help="comma list: manual clicks kept per point "
                   "(1: epipolar search; 2+: triangulated prediction, window search)")  # fmt: skip
    p.add_argument("--ref-select", default="first", choices=("first", "spread"),
                   help="which clicks to keep: the first by image name, or evenly "
                   "spread over the list (wide convergence angles)")  # fmt: skip
    p.add_argument("--direction", default="forward", help="comma list of forward,reverse "
                   "(reference = first / last image by name)")  # fmt: skip
    p.add_argument("--preset", default="robust")
    p.add_argument("--min-obs", type=int, default=2)
    p.add_argument("--max-pairs", type=int)
    p.add_argument("--max-back-px", type=float, default=0.0)
    p.add_argument("--outlier-px", type=float, default=5.0)
    p.add_argument(
        "--use-world", action="store_true",
        help="georeferenced project: predict from the known world coordinates "
        "(default: ignore them, so one click means the epipolar search)",
    )  # fmt: skip
    p.add_argument(
        "--gallery", action="store_true", help="write images and report.html to --out"
    )
    p.add_argument(
        "--gallery-max",
        type=int,
        default=12,
        help="worst pairs drawn per configuration",
    )
    p.add_argument(
        "--out", type=Path, help="output folder (e.g. eval_out/belvedere_block)"
    )
    args = p.parse_args()
    all_rows: list[dict] = []
    summary: list[dict] = []
    lines: list[str] = []
    grid = itertools.product(
        args.direction.split(","), (int(x) for x in args.n_ref.split(","))
    )
    for direction, n_ref in grid:
        for half in (int(x) for x in args.half_template.split(",")):
            for band in (float(x) for x in args.band_px.split(",")):
                for warp in args.warp.split(","):
                    rows = run(args.project, warp, args.preset, band, args.min_obs,
                               direction == "reverse", half, args.max_pairs,
                               args.max_back_px, n_ref, args.use_world, args.ref_select)  # fmt: skip
                    config = {"direction": direction, "ref_select": args.ref_select, "n_ref": n_ref, "half_template": half,
                              "band_px": band, "warp": warp}  # fmt: skip
                    all_rows += [config | r for r in rows]
                    err = np.array([r["err"] for r in rows])
                    good = ~np.isnan(err) & (err <= args.outlier_px)
                    acc = np.array([r["status"] == "accepted" for r in rows])
                    summary.append(config | {
                        "pairs": len(rows), "within_px": int(good.sum()),
                        "accepted": int(acc.sum()), "wrong_accepted": int((acc & ~good).sum()),
                        "median_err_px": float(np.nanmedian(err)) if (~np.isnan(err)).any() else math.nan,
                    })  # fmt: skip
                    line = f"{direction:7s} refs={n_ref} h={half:<3d} band={band:<5g} {warp:9s} {summarise(rows, args.outlier_px)}"
                    lines.append(line)
                    print(line, flush=True)
    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        for name, table in (("pairs.csv", all_rows), ("summary.csv", summary)):
            with open(args.out / name, "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(table[0]))
                w.writeheader()
                w.writerows(table)
        by_angle = angle_table(all_rows, args.outlier_px)
        if by_angle:
            with open(args.out / "by_angle.csv", "w", newline="") as fh:
                w = csv.DictWriter(fh, fieldnames=list(by_angle[0]))
                w.writeheader()
                w.writerows(by_angle)
            lines += [
                "",
                "within the outlier distance by angle to the nearest reference:",
            ]
            lines += [", ".join(f"{k}={v}" for k, v in r.items()) for r in by_angle]
        if args.gallery:
            write_gallery(args.project, all_rows, args.out, args.gallery_max)
            print(f"open {args.out / 'report.html'}")
        if args.gallery:
            write_gallery(args.project, all_rows, args.out, args.gallery_max)
            print(f"open {args.out / 'report.html'}")
        (args.out / "summary.txt").write_text("\n".join(lines) + "\n")
        (args.out / "config.json").write_text(
            json.dumps({k: str(v) for k, v in vars(args).items()}, indent=2)
        )


if __name__ == "__main__":
    main()
