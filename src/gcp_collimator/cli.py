"""Command line entry point.

Empty session:  gcp-collimator            (import everything from the UI)
New session:    gcp-collimator IMAGE_DIR --project gcps.json [--reconstruction ...]
Resume session: gcp-collimator gcps.json
"""

from __future__ import annotations

import argparse
import logging
import sys
import threading
import webbrowser
from pathlib import Path

from . import __version__
from .api import export_file, import_file, scan_images
from .interop import FORMATS
from .project import (
    CSV_STYLES,
    Project,
    backup_project,
    export_csv,
    load_project,
    merge_observations,
    merge_world,
    read_observations_csv,
    read_world_csv,
)
from .server import Session, create_app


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
    return p


def main(argv: list[str] | None = None) -> None:
    """Run the app."""
    args = _parser().parse_args(argv)
    image_dir = args.source
    if image_dir is not None and image_dir.suffix.lower() == ".json":
        if args.project is not None:
            sys.exit("give the project either as SOURCE or --project, not both")
        args.project, image_dir = image_dir, None
    if args.project is None:
        args.project = Path("collimation.json")

    if args.project.exists():
        project = load_project(args.project)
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

    if args.world is not None:
        print(f"imported {merge_world(project, read_world_csv(args.world))} points")
    if args.observations is not None:
        if src.image_dir is None:
            sys.exit("--observations needs the images: pass IMAGE_DIR")
        obs, unmatched = read_observations_csv(
            args.observations, scan_images(src.image_dir), args.match_regex
        )
        imported, kept = merge_observations(project, obs, args.overwrite_observations)
        print(f"imported {imported} observations")
        if kept:
            print(
                f"kept {kept} observations already in the project "
                "(use --overwrite-observations to replace them)"
            )
        if unmatched:
            print(f"no image found for: {', '.join(unmatched)}")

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
        print(
            f"imported {report.world} world coordinates, "
            f"{report.imported} observations ({report.kept} kept)"
        )
        if report.unmatched:
            print(f"no image found for: {', '.join(report.unmatched)}")
        for w in report.warnings:
            print(f"warning: {w}")
    if args.export_file is not None:
        try:
            warnings = export_file(project, args.export_file, args.export_format)
        except (ValueError, OSError) as err:
            sys.exit(f"cannot export: {err}")
        print(f"written {args.export_file}")
        for w in warnings:
            print(f"warning: {w}")
        return

    if args.export_csv is not None:
        args.export_csv.write_text(export_csv(project, args.csv_style))
        print(f"written {args.export_csv}")
        return

    session = Session(project, args.project)
    for warning in session.warnings:
        print(f"warning: {warning}")
    session.save()
    n_oriented = sum(im["oriented"] for im in session.images)
    print(
        f"{len(session.images)} images ({n_oriented} oriented), "
        f"{len(project.points)} points, project: {args.project.resolve()}"
    )
    url = f"http://{args.host}:{args.port}/"
    print(f"open {url}  (Ctrl+C to stop)")
    if not args.no_browser:
        threading.Timer(1.0, webbrowser.open, (url,)).start()
    logging.getLogger("werkzeug").setLevel(logging.WARNING)
    create_app(session).run(host=args.host, port=args.port, threaded=True)


if __name__ == "__main__":
    main()
