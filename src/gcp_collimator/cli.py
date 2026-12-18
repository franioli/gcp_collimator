"""Command line entry point.

Empty session:  gcp-collimator            (import everything from the UI)
New session:    gcp-collimator IMAGE_DIR --project gcps.json [--reconstruction ...]
Resume session: gcp-collimator gcps.json
Match points:   gcp-collimator match gcps.json [--labels A,B] [--policy auto]
                (template matching in the other images, needs the `match` extra)

The log goes to stderr (level: `--log-level`, or GCP_COLLIMATOR_LOG_LEVEL; default
INFO) and to the app's log panel; stdout carries only results.
"""

from __future__ import annotations

import argparse
import logging
import signal
import sys
import threading
import webbrowser
from dataclasses import replace
from fnmatch import fnmatchcase
from pathlib import Path

import numpy as np

from . import __version__
from .api import export_file, import_file, list_images, merge_imported, scan_images
from .features import estimate_transforms
from .interop import FORMATS, Imported
from .log import ENV_LEVEL, LEVELS, setup_logging
from .project import (
    CSV_STYLES,
    DRIFT_MODELS,
    DRIFT_ROBUST,
    FEATURE_METHODS,
    FEATURE_MODELS,
    FEATURE_ROBUST,
    TRANSFORM_SOURCES,
    FeatureSettings,
    Project,
    ProjectVersionError,
    backup_project,
    exclude_images,
    export_csv,
    load_project,
    merge_world,
    read_observation_rows,
    read_world_csv,
    save_project,
)
from .quality import (
    DEFAULT_REJECT_BELOW,
    compute_quality,
    reject_candidates,
    scores_for,
)
from .series import series_key
from .server import Session, create_app

logger = logging.getLogger(__name__)


def _log_options(p: argparse.ArgumentParser) -> None:
    """The logging options shared by the app and the `match` command."""
    p.add_argument(
        "--log-level",
        type=str.upper,
        choices=LEVELS,
        help=f"verbosity of the log on stderr and in the app (default: ${ENV_LEVEL}, "
        "else INFO)",
    )
    p.add_argument("--log-file", type=Path, help="also write the log to this file")


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="gcp-collimator",
        description="Measure GCPs / manual points on images in the browser.",
    )
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    p.add_argument(
        "source",
        type=Path,
        nargs="?",
        help="image folder (new session) or project .json (resume); optional, "
        "everything can also be imported from the UI",
    )
    p.add_argument(
        "--project",
        type=Path,
        help="project JSON: the working file, created if missing and saved on "
        "every change; remembers the image folder and reconstruction "
        "(default: ./collimation.json)",
    )
    p.add_argument(
        "--reconstruction",
        type=Path,
        help="COLMAP sparse model folder: enables predictions (needs pycolmap)",
    )
    p.add_argument("--world", type=Path, help="CSV with label,X,Y,Z to import")
    p.add_argument(
        "--observations", type=Path, help="CSV with image,label,x,y to import"
    )
    p.add_argument(
        "--overwrite-observations",
        action="store_true",
        help="imported observations replace those already in the project "
        "(default: only add missing ones)",
    )
    p.add_argument(
        "--match-regex",
        help="match imported observations to images by the first group of this "
        r"regex, e.g. '^([^_]+)_' (camera station) for another epoch",
    )
    p.add_argument(
        "--georeferenced",
        action="store_true",
        help="world coordinates are in the reconstruction frame: use them to "
        "predict points before any measurement",
    )
    p.add_argument(
        "--drift-model",
        choices=DRIFT_MODELS,
        help="series: the model fitted to the motion between the images, to "
        "coregister them (auto: from the number of markers; saved in the project)",
    )
    p.add_argument(
        "--drift-robust",
        choices=DRIFT_ROBUST,
        help="series: how the fit resists wrong markers (exhaustive: every minimal "
        "subset, for few markers; ransac, lmeds, magsac: OpenCV; least_squares: "
        "no rejection; saved in the project)",
    )
    p.add_argument(
        "--project-type",
        choices=("auto", "series", "block"),
        help="series: fixed cameras over time, one folder per camera (shows the "
        "Series tools); block: no series; auto: series if a sub-folder has two or "
        "more images. Saved in the project; without it a stored choice is kept "
        "(a new project is auto)",
    )
    p.add_argument(
        "--import",
        dest="import_file",
        type=Path,
        metavar="FILE",
        help="import a file from other software (needs --import-format)",
    )
    p.add_argument(
        "--export",
        dest="export_file",
        type=Path,
        metavar="FILE",
        help="write the project in the format of other software and exit "
        "(needs --export-format)",
    )
    formats_help = "; ".join(f"{f.name}: {f.description}" for f in FORMATS.values())
    p.add_argument(
        "--import-format",
        choices=sorted(FORMATS),
        help=f"format of --import: {formats_help}",
    )
    p.add_argument(
        "--export-format",
        choices=sorted(FORMATS),
        help="format of --export (same choices as --import-format)",
    )
    p.add_argument(
        "--crs",
        help="CRS of the world coordinates (WKT, EPSG:xxxx or PROJ string); "
        "written by formats that carry it, e.g. Metashape XML (WKT only)",
    )
    p.add_argument("--export-csv", type=Path, help="write a CSV export and exit")
    p.add_argument(
        "--csv-style",
        choices=CSV_STYLES,
        default="markers",
        help="markers: image coordinates; world: world coordinates",
    )
    p.add_argument("--host", default="127.0.0.1", help="use 0.0.0.0 inside Docker")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true")
    _log_options(p)
    return p


def _match_command(argv: list[str]) -> None:
    """`gcp-collimator match PROJECT`: find measured points in the other images."""
    from .block import WARPS
    from .refine import PRESETS, AcceptPolicy, match_points, params_from_preset

    p = argparse.ArgumentParser(
        prog="gcp-collimator match",
        description="Find the points measured in some images in the others by "
        "template matching, starting from the prediction of the orientation. "
        "The project file is changed (a .bak copy is kept).",
    )
    p.add_argument("project", type=Path, help="project .json (with image folder)")
    p.add_argument("--labels", help="comma-separated points (default all)")
    p.add_argument(
        "--mode",
        choices=("block", "series"),
        default="block",
        help="block: oriented images, the guess comes from the orientation; "
        "series: images of a fixed camera, one folder per camera (p2/..., p3/...), "
        "found near their position in the earliest measured image (default: block)",
    )
    p.add_argument(
        "--master",
        action="append",
        metavar="IMAGE",
        help="series: image to cut the templates from, for the points measured in "
        "it (repeat for several cameras); default: the earliest measured image of "
        "each point. A name as in the app or a pattern, e.g. '*20261016*'",
    )
    p.add_argument(
        "--images",
        metavar="PATTERNS",
        help="images to search the points in: comma-separated names or patterns, "
        "e.g. 'p2/*20261024*,p3/*20261024*' (default: all that lack the point)",
    )
    p.add_argument(
        "--series-radius", type=int, default=60, help="series: wide search [px]"
    )
    p.add_argument(
        "--local-radius",
        type=int,
        default=8,
        help="series: search around the drift prediction [px]",
    )
    p.add_argument(
        "--max-consensus-px",
        type=float,
        default=AcceptPolicy.max_consensus_px,
        help="series: largest distance of a match from the drift prediction",
    )
    p.add_argument(
        "--min-drift-points",
        type=int,
        default=AcceptPolicy.min_drift_points,
        help="series: points the drift must agree with (1: no consensus needed)",
    )
    p.add_argument(
        "--warp",
        choices=WARPS,
        default="none",
        help="block: resample the template with the homography of a local plane "
        "(facing the reference camera, halfway between the cameras, or vertical "
        "in a georeferenced orientation); for oblique or wide-baseline views",
    )
    p.add_argument(
        "--band-px",
        type=float,
        default=4.0,
        help="block, one measurement: search within this distance of the epipolar "
        "curve [px] (default: 4)",
    )
    p.add_argument(
        "--max-back-px",
        type=float,
        default=AcceptPolicy.max_back_px,
        help="block: largest distance of the back match from the reference point "
        "[px]; 0: do not check",
    )
    p.add_argument(
        "--masks",
        type=Path,
        metavar="DIR",
        help="folder of masks, one .png per image with the same relative path "
        "(a/b.jpg -> a/b.png); black pixels of the reference are not used",
    )
    p.add_argument(
        "--bank",
        type=int,
        default=0,
        help="series: also try the templates of this many nearest epochs and keep "
        "the best score (default: 0, reference only)",
    )
    p.add_argument(
        "--policy",
        choices=("auto", "advanced", "manual"),
        default="auto",
        help="auto (default): quality criteria, plus the geometric ones where "
        "something can check them (needs 4 or more markers in a series image); "
        "advanced: choose the checks with --checks and how they combine with "
        "--combine; manual: everything stays pending for review",
    )
    p.add_argument(
        "--checks",
        default="quality,geometry",
        help="advanced: the checks to apply, some of quality (peak ratio, score), "
        "geometry (series: agreement with the transformation of the other points) and "
        "temporal (series: agreement with the point's own history in time); "
        "default: quality,geometry",
    )
    p.add_argument(
        "--combine",
        choices=("all", "rescue"),
        default="all",
        help="advanced: all = every check must pass; rescue = a match that agrees "
        "geometrically is accepted even below the quality thresholds, and a weak one "
        "that disagrees is rejected",
    )
    p.add_argument(
        "--temporal-neighbours",
        type=int,
        default=AcceptPolicy.temporal_neighbours,
        help="temporal: neighbours taken on each side (default: 3)",
    )
    p.add_argument(
        "--temporal-px",
        type=float,
        default=AcceptPolicy.temporal_px,
        help="temporal: agrees within this distance [px] of its neighbours",
    )
    p.add_argument(
        "--transform",
        choices=TRANSFORM_SOURCES,
        default=None,
        help="series: where the transformation between images comes from while "
        "tracking: features (stored, see the transform command), markers, or off "
        "(each point is searched alone around its old position and accepted on "
        "quality only); default: the project's setting",
    )
    p.add_argument(
        "--no-transform",
        action="store_true",
        help="same as --transform off",
    )
    p.add_argument(
        "--min-score",
        type=float,
        default=AcceptPolicy.min_score,
        help="smallest accepted correlation score (0: not used)",
    )
    p.add_argument(
        "--geo-accept-px",
        type=float,
        default=AcceptPolicy.geo_accept_px,
        help="geometric: accept a match within this distance [px] of the position "
        "the other points predict, even below --min-peak-ratio",
    )
    p.add_argument(
        "--geo-min-peak-ratio",
        type=float,
        default=AcceptPolicy.geo_min_peak_ratio,
        help="geometric: lowest peak ratio accepted on the geometry alone",
    )
    p.add_argument(
        "--geo-min-markers",
        type=int,
        default=AcceptPolicy.geo_min_markers,
        help="geometric: fewest markers in the image (this one included) for the "
        "geometry to be trusted; with fewer it behaves like auto",
    )
    p.add_argument("--preset", choices=sorted(PRESETS), default="robust")
    p.add_argument("--search-radius", type=int, help="search half range [px]")
    p.add_argument("--min-peak-ratio", type=float, default=AcceptPolicy.min_peak_ratio)
    p.add_argument("--max-pred-px", type=float, default=AcceptPolicy.max_pred_px)
    p.add_argument(
        "--reject-failed",
        action="store_true",
        help="auto mode: reject the matches failing a criterion instead of "
        "leaving them pending",
    )
    p.add_argument(
        "--existing",
        choices=("keep", "rejected", "all"),
        default="keep",
        help="matches already in the project: keep (skip the images that have one), "
        "rejected (match the rejected ones again), all (replace every match)",
    )
    p.add_argument(
        "--measurements",
        action="store_true",
        help="also match again where a point is measured (by hand or imported); the "
        "measurement is replaced only by an accepted match",
    )
    p.add_argument(
        "--retry-rejected",
        action="store_true",
        help="the same as --existing rejected",
    )
    _log_options(p)
    args = p.parse_args(argv)
    setup_logging(args.log_level, str(args.log_file) if args.log_file else None)
    if not args.project.is_file():
        sys.exit(f"no such project: {args.project}")
    try:
        project = load_project(args.project)
    except ProjectVersionError as err:
        sys.exit(str(err))
    backup_project(args.project)
    policy = AcceptPolicy(
        mode=args.policy,
        checks=args.checks,
        combine=args.combine,
        min_peak_ratio=args.min_peak_ratio,
        min_score=args.min_score,
        max_pred_px=args.max_pred_px,
        max_back_px=args.max_back_px,
        max_consensus_px=args.max_consensus_px,
        min_drift_points=args.min_drift_points,
        geo_accept_px=args.geo_accept_px,
        geo_min_peak_ratio=args.geo_min_peak_ratio,
        geo_min_markers=args.geo_min_markers,
        temporal_neighbours=args.temporal_neighbours,
        temporal_px=args.temporal_px,
        on_fail="rejected" if args.reject_failed else "pending",
    )
    labels = [x for x in (args.labels or "").split(",") if x] or None
    names = scan_images(project.sources.image_dir) if project.sources.image_dir else []

    def resolve(patterns: list[str], what: str) -> list[str]:
        for pattern in patterns:
            if not any(fnmatchcase(n, pattern) for n in names):
                sys.exit(f"{what}: no image matches {pattern!r}")
        return [n for n in names if any(fnmatchcase(n, p) for p in patterns)]

    masters = resolve(args.master, "--master") if args.master else None
    images = (
        resolve([x for x in args.images.split(",") if x], "--images")
        if args.images
        else None
    )
    stop = threading.Event()  # Ctrl-C: finish the current match and keep the results
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    try:
        report = match_points(
            project,
            labels=labels,
            params=params_from_preset(args.preset, args.search_radius),
            policy=policy,
            retry_rejected=args.retry_rejected,
            existing=args.existing,
            measurements=args.measurements,
            mode=args.mode,
            series_radius=args.series_radius,
            local_radius=args.local_radius,
            images=images,
            masters=masters,
            warp=args.warp,
            band_px=args.band_px,
            masks_dir=args.masks,
            bank=args.bank,
            transform="off" if args.no_transform else args.transform,
            cancel=stop.is_set,
        )
    except (ImportError, ValueError, KeyError) as err:
        sys.exit(str(err))
    save_project(project, args.project)
    print("\n".join(report.summary()))
    for o in report.outcomes:
        if o.status != "accepted":
            print(f"  {o.label} in {o.image}: {o.status}  {o.reason}")


def _format_command(argv: list[str]) -> None:
    """`gcp-collimator format PROJECT`: rewrite a project file in the current layout."""
    p = argparse.ArgumentParser(
        prog="gcp-collimator format",
        description="Rewrite a project file in the current layout (format 2, one record"
        " "
        "per line, every parameter present). Nothing else changes; the app does the "
        "same on every save. A file of format 1 is upgraded (its tracking drifts are "
        "dropped) and the old one kept as PROJECT.json.bak.",
    )
    p.add_argument("project", type=Path, help="project .json file")
    p.add_argument(
        "--check",
        action="store_true",
        help="change nothing; exit with 1 if the file is not in the current layout",
    )
    args = p.parse_args(argv)
    if not args.project.is_file():
        sys.exit(f"no such file: {args.project}")
    try:
        project = load_project(args.project)
    except (ProjectVersionError, ValueError, KeyError) as err:
        sys.exit(str(err))
    current = args.project.read_text()
    save_project(project, args.project.with_name(args.project.name + ".tmp-format"))
    tmp = args.project.with_name(args.project.name + ".tmp-format")
    formatted = tmp.read_text()
    tmp.unlink()
    if formatted == current:
        print(f"{args.project}: already formatted")
        return
    if args.check:
        sys.exit(f"{args.project}: not in the current layout")
    backup_project(args.project)
    save_project(project, args.project)
    print(f"{args.project}: formatted (previous file: {args.project.name}.bak)")


def _transform_command(argv: list[str]) -> None:
    """`gcp-collimator transform PROJECT`: estimate the image -> master transforms."""
    d = FeatureSettings()
    p = argparse.ArgumentParser(
        prog="gcp-collimator transform",
        description="Estimate, from image features inside a stable-area mask, the "
        "transform that brings each image of a series onto its master (image -> "
        "master, full-resolution COLMAP pixels). Sets the project's transformation "
        "source to features and saves the project (the old file is kept as "
        "PROJECT.json.bak). The matches are cached next to the project.",
    )
    p.add_argument("project", type=Path, help="project .json file")
    p.add_argument("--series", help="only this series (default: all)")
    p.add_argument(
        "--mask",
        action="append",
        default=[],
        metavar="SERIES=FILE",
        help="stable-area mask of a series (white = use); repeat for each series",
    )
    p.add_argument("--method", choices=FEATURE_METHODS, default=None)
    p.add_argument("--model", choices=FEATURE_MODELS, default=None)
    p.add_argument("--robust", choices=FEATURE_ROBUST, default=None)
    p.add_argument(
        "--width", type=int, default=None, help=f"working width [{d.work_width}]"
    )
    p.add_argument("--max-features", type=int, default=None, help=str(d.max_features))
    p.add_argument("--ratio", type=float, default=None, help=f"ratio test [{d.ratio}]")
    p.add_argument(
        "--max-shift",
        type=float,
        default=None,
        help=f"search radius [px, full resolution]; 0: no limit [{d.max_shift_px:g}]",
    )
    p.add_argument("--tolerance", type=float, default=None, help="inlier distance [px]")
    p.add_argument("--min-inliers", type=int, default=None, help=str(d.min_inliers))
    p.add_argument("--min-coverage", type=float, default=None, help=str(d.min_coverage))
    p.add_argument("--no-clahe", action="store_true", help="no contrast equalisation")
    p.add_argument(
        "--debug-every",
        type=int,
        default=None,
        metavar="N",
        help="write a figure of the matches for every N-th image to PROJECT_debug/",
    )
    args = p.parse_args(argv)
    if not args.project.is_file():
        sys.exit(f"no such file: {args.project}")
    try:
        project = load_project(args.project)
    except (ProjectVersionError, ValueError, KeyError) as err:
        sys.exit(str(err))
    if project.sources.image_dir is None:
        sys.exit("the project has no image folder")
    picked = {
        "method": args.method,
        "model": args.model,
        "robust": args.robust,
        "work_width": args.width,
        "max_features": args.max_features,
        "ratio": args.ratio,
        "max_shift_px": args.max_shift,
        "tolerance_px": args.tolerance,
        "min_inliers": args.min_inliers,
        "min_coverage": args.min_coverage,
        "debug_every": args.debug_every,
        "clahe": False if args.no_clahe else None,
    }
    project.features = replace(
        project.features, **{k: v for k, v in picked.items() if v is not None}
    )
    for item in args.mask:
        key, _, file = item.partition("=")
        if not file or not Path(file).is_file():
            sys.exit(f"--mask expects SERIES=FILE with an existing file, got {item!r}")
        project.series_masks[key] = Path(file).resolve()
    project.transform_source = "features"
    setup_logging("INFO", None)
    names = [im.name for im in list_images(project)]
    if args.series:
        names = [n for n in names if series_key(n) == args.series]
    stem = args.project.with_suffix("")
    report = estimate_transforms(
        project,
        names,
        progress=None,
        cache_dir=stem.parent / f"{stem.name}.cache" / "features",
        debug_dir=stem.parent / f"{stem.name}_debug",
    )
    backup_project(args.project)
    save_project(project, args.project)
    print(
        f"{len(report.estimated)} transform(s) estimated, {len(report.failed)} "
        f"without ({report.cached} from the cache)"
    )
    for key, why in report.skipped_series.items():
        print(f"series {key} skipped: {why}")
    for name, why in list(report.failed.items())[:10]:
        print(f"  {name}: {why}")
    if len(report.failed) > 10:
        print(f"  ... and {len(report.failed) - 10} more")


def _quality_command(argv: list[str]) -> None:
    """`gcp-collimator quality PROJECT`: score the images, optionally reject the bad."""
    p = argparse.ArgumentParser(
        prog="gcp-collimator quality",
        description="Measure the quality of the images (blur, fog and haze, low light, "
        "washed out) and score each against the other images of its series: 0 is "
        "typical, negative is worse. The statistics are saved in the project (the old "
        "file is kept as PROJECT.json.bak); the Epochs table shows the score. With "
        "--reject-below, lists the images under that score; with --apply, takes them "
        "out of the project too (the files stay, their measurements are dropped).",
    )
    p.add_argument("project", type=Path, help="project .json file")
    p.add_argument("--series", help="only this series (default: all)")
    p.add_argument(
        "--reject-below",
        type=float,
        default=None,
        metavar="SCORE",
        help="images scored below this are reject candidates "
        f"(default of the app: {DEFAULT_REJECT_BELOW:g}); saved in the project",
    )
    p.add_argument(
        "--apply",
        action="store_true",
        help="remove the candidates from the project (without it, only list them)",
    )
    p.add_argument("--workers", type=int, default=8, help="threads [8]")
    args = p.parse_args(argv)
    if not args.project.is_file():
        sys.exit(f"no such file: {args.project}")
    try:
        project = load_project(args.project)
    except (ProjectVersionError, ValueError, KeyError) as err:
        sys.exit(str(err))
    if project.sources.image_dir is None:
        sys.exit("the project has no image folder")
    if args.apply and args.reject_below is None:
        sys.exit("--apply needs --reject-below SCORE")
    if args.reject_below is not None:
        project.quality_reject_below = args.reject_below
    setup_logging("INFO", None)
    names = [im.name for im in list_images(project)]
    if args.series:
        names = [n for n in names if series_key(n) == args.series]
    report = compute_quality(project, names, workers=args.workers)
    scores = scores_for(project, names)
    below = project.quality_reject_below
    print(f"{report.computed} image(s) measured, {len(report.failed)} unreadable")
    for key in sorted({series_key(n) or "" for n in scores}):
        s = sorted(v.score for n, v in scores.items() if (series_key(n) or "") == key)
        low = sum(v < below for v in s)
        print(
            f"  {key or '(no series)':8s} {len(s):4d} scored, "
            f"median {np.median(s):+.2f}, lowest {s[0]:+.2f}; {low} below {below:g}"
        )
    found = reject_candidates(project, below, args.series, names)
    for name, sc in found[:15]:
        print(f"    {sc.score:+6.2f}  {sc.reason:26s} {name}")
    if len(found) > 15:
        print(f"    ... and {len(found) - 15} more")
    backup_project(args.project)
    if args.apply and found:
        dropped = exclude_images(project, [n for n, _ in found])
        print(
            f"{len(found)} image(s) removed from the project ({dropped} measurements)"
        )
    elif found:
        print("nothing removed (add --apply to remove them from the project)")
    save_project(project, args.project)


def main(argv: list[str] | None = None) -> None:
    """Run the app."""
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "match":
        _match_command(argv[1:])
        return
    if argv and argv[0] == "format":
        _format_command(argv[1:])
        return
    if argv and argv[0] == "transform":
        _transform_command(argv[1:])
        return
    if argv and argv[0] == "quality":
        _quality_command(argv[1:])
        return
    args = _parser().parse_args(argv)
    setup_logging(args.log_level, str(args.log_file) if args.log_file else None)
    image_dir = args.source
    if image_dir is not None and image_dir.suffix.lower() == ".json":
        if args.project is not None:
            sys.exit("give the project either as SOURCE or --project, not both")
        args.project, image_dir = image_dir, None
    if args.project is None:
        args.project = Path("collimation.json")

    if args.project.exists():
        try:
            project = load_project(args.project)
        except ProjectVersionError as err:
            sys.exit(str(err))
        backup_project(args.project)
    else:
        project = Project()

    # Command line overrides what the project remembers.
    # Paths typed here must exist; stale stored ones only warn (see Session).
    src = project.sources
    if image_dir is not None:
        if not image_dir.is_dir():
            sys.exit(f"image folder not found: {image_dir}")
        src.image_dir = image_dir.resolve()
    if args.reconstruction is not None:
        if not args.reconstruction.is_dir():
            sys.exit(f"reconstruction folder not found: {args.reconstruction}")
        src.reconstruction = args.reconstruction.resolve()
    if args.georeferenced:
        src.georeferenced = True
    if args.drift_model is not None:
        project.drift_model = args.drift_model
    if args.drift_robust is not None:
        project.drift_robust = args.drift_robust
    if args.project_type is not None:
        project.series_mode = {"auto": None, "series": True, "block": False}[
            args.project_type
        ]

    if args.world is not None:
        print(f"imported {merge_world(project, read_world_csv(args.world))} points")
    if args.observations is not None:
        if src.image_dir is None:
            sys.exit("--observations needs the images: pass IMAGE_DIR")
        report = merge_imported(
            project,
            Imported(observations=read_observation_rows(args.observations)),
            scan_images(src.image_dir),
            args.match_regex,
            args.overwrite_observations,
        )
        print("\n".join(report.summary()))

    if args.import_file and args.import_format is None:
        sys.exit(f"--import needs --import-format ({', '.join(sorted(FORMATS))})")
    if args.export_file and args.export_format is None:
        sys.exit(f"--export needs --export-format ({', '.join(sorted(FORMATS))})")
    if args.crs:
        project.crs = args.crs
    if args.import_file is not None:
        names = scan_images(src.image_dir) if src.image_dir else []
        try:
            report = import_file(
                project,
                args.import_file,
                args.import_format,
                names,
                args.match_regex,
                args.overwrite_observations,
            )
        except (ValueError, KeyError, OSError) as err:
            sys.exit(f"cannot import {args.import_file}: {err}")
        print("\n".join(report.summary()))
    if args.export_file is not None:
        try:
            warnings = export_file(project, args.export_file, args.export_format)
        except (ValueError, OSError) as err:
            sys.exit(f"cannot export: {err}")
        print(f"written {args.export_file}")
        for w in warnings:
            logger.warning("%s", w)
        return

    if args.export_csv is not None:
        args.export_csv.write_text(export_csv(project, args.csv_style))
        print(f"written {args.export_csv}")
        return

    session = Session(project, args.project)  # logs the project and its warnings
    session.save()
    url = f"http://{args.host}:{args.port}/"
    logger.info("open %s  (Ctrl+C to stop)", url)
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, (url,)).start()
    create_app(session).run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()
