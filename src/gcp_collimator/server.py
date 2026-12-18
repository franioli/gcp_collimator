"""Flask backend: serves the UI, the images and a small JSON API."""

from __future__ import annotations

import importlib.util
import json
import logging
import os
import shutil
import threading
from collections import Counter
from dataclasses import asdict, replace
from pathlib import Path
from typing import Any

from flask import Flask, Response, abort, jsonify, request, send_from_directory
from PIL import Image
from werkzeug.exceptions import HTTPException

from . import native_dialog
from .api import (
    IMAGE_SUFFIXES,
    ImportReport,
    copy_images,
    describe_names,
    export_text,
    formats,
    is_colmap_model,
    load_orientation,
    merge_imported,
    scan_images,
)
from .features import (
    estimate_transforms,
    estimation_status,
    load_stable_mask,
)
from .interop import Imported, import_text
from .log import MEMORY, current_level, ensure_buffer
from .orientation import ColmapOrientation, NoOrientation, Orientation
from .predict import point_stats, predict_point, summarize
from .project import (
    DRIFT_MODELS,
    DRIFT_ROBUST,
    TRANSFORM_SOURCES,
    Match,
    Project,
    backup_project,
    exclude_images,
    load_project,
    merge_observations,
    merge_world,
    parse_observation_rows,
    parse_world_csv,
    project_from_dict,
    project_subset,
    save_project,
    series_markers,
    set_match_status,
)
from .quality import compute_quality, reject_candidates, scores_for
from .refine import AcceptPolicy, match_points, params_from_preset, series_reference
from .report import report_csv
from .series import coregister, group_series, series_key
from .warp import export_warped

logger = logging.getLogger(__name__)


# Template matching needs the optional `match` extra (OpenCV).
_HAS_CV2 = importlib.util.find_spec("cv2") is not None


def json_num(v: float) -> float | None:
    """A number for JSON: NaN and infinities (not valid JSON) become None."""
    return v if v == v and abs(v) != float("inf") else None


def with_export_extension(path: Path, ext: str) -> Path:
    """`path` with the format extension `ext`; another export extension is replaced."""
    known = {Path(f.filename).suffix for f in formats()}
    if path.suffix == ext:
        return path
    if path.suffix in known:
        return path.with_suffix(ext)
    return path.with_name(path.name + ext)


def _is_number(v: Any) -> bool:
    """A JSON number (not a string, a boolean or null)."""
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def world_changes(session: Session, text: str) -> dict[str, Any]:
    """Markers of a world file that are new, changed, or unchanged in the project."""
    incoming = parse_world_csv(text)
    with session.lock:
        points = session.project.points
        new = [lb for lb in incoming if lb not in points or points[lb].world is None]
        changed = {
            lb: {"old": points[lb].world, "new": [float(v) for v in xyz]}
            for lb, xyz in incoming.items()
            if lb in points
            and points[lb].world is not None
            and points[lb].world != [float(v) for v in xyz]
        }
    return {
        "new": new,
        "changed": changed,
        "unchanged": len(incoming) - len(new) - len(changed),
    }


class Session:
    """State shared by the request handlers.

    Inputs come from `project.sources`, so they are saved with the project and
    restored when it is reopened; they can be changed at runtime.
    """

    def __init__(
        self,
        project: Project,
        project_path: Path | str,
        orientation: Orientation | None = None,
    ) -> None:
        """Load the images and orientation the project points to."""
        self.lock = threading.RLock()
        self.match_cancel = threading.Event()  # set by /api/match/cancel
        # (done, total) while a matching runs
        self.match_progress: tuple[int, int] | None = None
        # the same for an image-feature transform estimation
        self.transform_cancel = threading.Event()
        self.transform_progress: tuple[int, int] | None = None
        self.transform_report: dict[str, Any] | None = None  # of the last run
        self.native_dialog = native_dialog.available()
        self.images: list[dict[str, Any]] = []
        self.names: list[str] = []
        self.warnings = self._load(project, project_path, orientation)

    def _load(
        self,
        project: Project,
        project_path: Path | str,
        orientation: Orientation | None = None,
    ) -> list[str]:
        """Make `project` the current one; returns warnings on missing inputs.

        Missing folders do not prevent opening: the points stay usable and the
        inputs can be re-pointed with the import buttons.
        """
        warnings: list[str] = []
        src = project.sources
        if orientation is None:
            orientation, warnings = load_orientation(project)
        if src.image_dir is not None and not src.image_dir.is_dir():
            warnings.append(f"image folder not found: {src.image_dir}")
        self.project = project
        self.project_path = Path(project_path).resolve()
        self.orientation = orientation
        self._index_images()
        coregister(self.project, self.names)
        logger.info(
            "project %s: %d images (%d oriented), %d points",
            self.project_path, len(self.images),
            sum(im["oriented"] for im in self.images), len(project.points),
        )  # fmt: skip
        for warning in warnings:
            logger.warning("%s", warning)
        return warnings

    def open_project(self, path: Path | str) -> list[str]:
        """Switch to another project file (as `gcp-collimator FILE.json`)."""
        path = Path(path).expanduser().resolve()
        if not path.is_file():
            raise ValueError(f"no such file: {path}")
        try:
            project = load_project(path)
        except (json.JSONDecodeError, KeyError, TypeError) as err:
            raise ValueError(f"not a collimation project: {path} ({err})") from err
        backup_project(path)
        return self._load(project, path)

    @property
    def image_dir(self) -> Path | None:
        """Current image folder."""
        return self.project.sources.image_dir

    @property
    def use_world(self) -> bool:
        """Whether world coordinates are in the orientation's frame."""
        return self.project.sources.georeferenced

    @property
    def oriented(self) -> bool:
        """Whether any image is oriented."""
        return any(im["oriented"] for im in self.images)

    def series_mode(self) -> bool:
        """Whether this is a series project: set explicitly, else a series exists."""
        if self.project.series_mode is not None:
            return self.project.series_mode
        return bool(self.state_series())

    def series_keys(self) -> list[str]:
        """Keys of the series of the image folder, sorted."""
        return sorted(group_series(self.names))

    def series_names(self, key: str) -> list[str]:
        """Images of one series; 404 if there is none."""
        names = group_series(self.names).get(key)
        if names is None:
            abort(404, f"no series {key}")
        return names

    def state_series(self) -> dict[str, dict[str, Any]]:
        """Series of the image folder: images, master image, pending matches."""
        pending = Counter(
            series_key(name)
            for p in self.project.points.values()
            for name, m in p.matches.items()
            if m.status == "pending"
        )
        return {
            key: {
                "n": len(members),
                "master": self.project.series_masters.get(key),
                "pending": pending[key],
            }
            for key, members in group_series(im["name"] for im in self.images).items()
        }

    def series_detail(self, key: str) -> dict[str, Any] | None:
        """Images, points and pending matches of one series; None if unknown.

        Counts are for this series only. A point's `reference` is the image its
        templates would be cut from (`refine.series_reference`), None if the
        point is not measured in the series.
        """
        members = group_series(self.names).get(key)
        if members is None:
            return None
        master = self.project.series_masters.get(key)
        masters = set(self.project.series_masters.values())
        inside = set(members)
        image_quality = scores_for(self.project, self.names)
        points = list(self.project.points.values())
        # the transform of each image to the reference (master, else the first measured
        # image), image -> master, fitted from the current markers (`Session.save`)
        reference = self.project.reference_images().get(key)
        images = []
        for name in members:
            drift = self.project.transforms.get(name)
            matches = [p.matches[name] for p in points if name in p.matches]
            statuses = [m.status for m in matches]
            # the weakest of the matches of this image (accepted or waiting for review)
            used = [m for m in matches if m.status in ("accepted", "pending")]
            scores = [json_num(m.score) for m in used]
            ratios = [json_num(m.peak_ratio) for m in used]
            images.append(
                {
                    "name": name,
                    "quality": None
                    if name not in image_quality
                    else {
                        "score": round(image_quality[name].score, 2),
                        "worst": image_quality[name].worst,
                        "reason": image_quality[name].reason,
                        "components": image_quality[name].components,
                    },
                    "measured": sum(name in p.observations for p in points),
                    "pending": statuses.count("pending"),
                    "rejected": statuses.count("rejected"),
                    "score": min((v for v in scores if v is not None), default=None),
                    "ratio": min((v for v in ratios if v is not None), default=None),
                    "drift": None
                    if drift is None
                    else {
                        "kind": drift.kind,
                        "matrix": drift.matrix,
                        "rms_px": json_num(drift.rms_px),
                        "n": drift.n,
                        "n_inliers": drift.n_inliers,
                        "robust": drift.robust,
                        "loo_rms_px": None
                        if drift.loo_rms_px is None
                        else json_num(drift.loo_rms_px),
                        "warnings": drift.warnings,
                    },
                }
            )
        rows = []
        pending = []
        for p in points:
            mine = [m for n, m in p.matches.items() if n in inside]
            rows.append(
                {
                    "label": p.label,
                    "check": p.check,
                    "reference": series_reference(p, members, None, masters),
                    "measured": sum(n in inside for n in p.observations),
                    "pending": sum(m.status == "pending" for m in mine),
                    "rejected": sum(m.status == "rejected" for m in mine),
                }
            )
            pending += [
                {
                    "label": p.label,
                    "image": n,
                    "score": json_num(m.score),
                    "peak_ratio": json_num(m.peak_ratio),
                    "reason": m.reason,
                }
                for n, m in p.matches.items()
                if n in inside and m.status == "pending"
            ]
        return {
            "key": key,
            "master": master,
            "reference": reference,
            "direction": "image_to_master",
            "n": len(members),
            "images": images,
            "points": rows,
            "pending": pending,
        }

    def _index_images(self) -> None:
        self.images = []
        if self.image_dir is not None and self.image_dir.is_dir():
            for name in scan_images(self.image_dir):
                if name in self.project.excluded_images:
                    continue
                with Image.open(self.image_dir / name) as im:
                    width, height = im.size
                self.images.append(
                    {
                        "name": name,
                        "width": width,
                        "height": height,
                        "oriented": self.orientation.has_image(name),
                        "focal": self.orientation.focal(name),
                        "series": series_key(name),
                    }
                )
        self.names = [im["name"] for im in self.images]

    def set_image_dir(self, path: Path | str) -> int:
        """Switch to another image folder; returns the number of images."""
        folder = Path(path).expanduser().resolve()
        if not folder.is_dir():
            raise ValueError(f"not a folder: {folder}")
        if not scan_images(folder):
            raise ValueError(f"no JPEG/PNG/WebP images in {folder}")
        self.project.sources.image_dir = folder
        self._index_images()
        self.save()
        logger.info("image folder %s: %d images", folder, len(self.images))
        return len(self.images)

    def set_reconstruction(self, path: Path | str | None, georeferenced: bool) -> int:
        """Load (or with None, drop) a COLMAP model; returns oriented images."""
        if path is None:
            self.orientation = NoOrientation()
            self.project.sources.reconstruction = None
        else:
            folder = Path(path).expanduser().resolve()
            if not is_colmap_model(folder):
                raise ValueError(
                    f"no COLMAP model (cameras/images/points3D) in {folder}"
                )
            try:
                self.orientation = ColmapOrientation(folder)
            except ImportError as err:
                raise ValueError(
                    "pycolmap is not installed: pip install 'gcp-collimator[colmap]'"
                ) from err
            self.project.sources.reconstruction = folder
        self.project.sources.georeferenced = georeferenced
        self._index_images()
        self.save()
        oriented = int(sum(bool(im["oriented"]) for im in self.images))
        logger.info(
            "orientation %s%s: %d of %d images oriented",
            path or "removed", " (georeferenced)" if georeferenced else "",
            oriented, len(self.images),
        )  # fmt: skip
        return oriented

    def transformation_state(self) -> dict[str, Any]:
        """The transformation settings, masks and what is stored, for the GUI."""
        project = self.project
        by_source: dict[str, int] = {}
        for drift in project.transforms.values():
            by_source[drift.source or "markers"] = (
                by_source.get(drift.source or "markers", 0) + 1
            )
        return {
            "source": project.transform_source,
            "features": asdict(project.features),
            "markers": {
                "model": project.drift_model,
                "robust": project.drift_robust,
                "tolerance_px": project.drift_tolerance_px,
            },
            "masks": {
                key: str(project.series_masks[key])
                if key in project.series_masks
                else None
                for key in group_series(self.names)
            },
            "stored": by_source,
            "n_transforms": len(project.transforms),
            "status": {
                key: estimation_status(project, key, members)
                for key, members in group_series(self.names).items()
            },
            "last_run": self.transform_report,
        }

    def quality_state(self) -> dict[str, Any]:
        """Quality settings and counts for the GUI (the scores go with the images)."""
        project = self.project
        scores = scores_for(project, self.names)
        return {
            "reject_below": project.quality_reject_below,
            "measured": sum(n in set(self.names) for n in project.quality),
            "scored": len(scores),
            "candidates": sum(
                s.score < project.quality_reject_below for s in scores.values()
            ),
        }

    def coregistration_flags(self) -> dict[str, dict[str, Any]]:
        """Image -> summary of its transform to the master, for the Images table."""
        return {
            name: {
                "kind": d.kind,
                "source": d.source or "markers",
                "n": d.n,
                "n_inliers": d.n_inliers,
                "rms_px": json_num(d.rms_px),
                "warnings": d.warnings,
            }
            for name, d in self.project.transforms.items()
        }

    def cache_dirs(self) -> tuple[Path, Path]:
        """Folders for the cached feature matches and the debug figures."""
        stem = self.project_path.with_suffix("")
        return (
            stem.parent / f"{stem.name}.cache" / "features",
            stem.parent / f"{stem.name}_debug",
        )

    def save(self) -> None:
        """Fit the transforms again from the current markers and persist the project."""
        coregister(self.project, self.names)
        save_project(self.project, self.project_path)

    def point_detail(self, label: str) -> dict[str, Any]:
        """A point with its per-image status."""
        point = self.project.points[label]
        status = predict_point(
            self.orientation,
            point,
            self.names,
            self.use_world,
            self.project.drift,
            self.project.transforms,
            self.project.reference_images(),
        )
        return {
            "label": label,
            "world": point.world,
            "check": point.check,
            "pending": sum(m.status == "pending" for m in point.matches.values()),
            "status": {name: asdict(s) for name, s in status.items()},
            "matches": {n: _match_json(m) for n, m in point.matches.items()},
        }


def _match_json(m: Match) -> dict[str, Any]:
    """A match for the UI (NaN becomes null: JSON has no NaN)."""
    return {
        "x": m.uv[0],
        "y": m.uv[1],
        "status": m.status,
        "score": json_num(m.score),
        "peak_ratio": json_num(m.peak_ratio),
        "reference": m.reference,
        "method": m.method,
        "flags": m.flags,
        "reason": m.reason,
    }


def _list_folder(path: Path, with_json: bool = False) -> dict[str, Any]:
    """Sub-folders of `path` (and `.json` files) plus hints about its content."""
    dirs, files, n_images = [], [], 0
    try:
        for entry in os.scandir(path):
            if entry.name.startswith("."):
                continue
            if entry.is_dir():
                dirs.append(entry.name)
            elif Path(entry.name).suffix.lower() in IMAGE_SUFFIXES:
                n_images += 1
            elif with_json and entry.name.lower().endswith(".json"):
                files.append(entry.name)
    except PermissionError:
        pass
    return {
        "path": str(path),
        "parent": str(path.parent) if path.parent != path else None,
        "dirs": sorted(dirs, key=str.lower),
        "files": sorted(files, key=str.lower),
        "n_images": n_images,
        "is_colmap": is_colmap_model(path),
    }


def create_app(session: Session) -> Flask:
    """Build the Flask app around a session."""
    ensure_buffer()
    app = Flask(__name__, static_folder="static", static_url_path="/static")
    app.config["SESSION"] = session

    @app.errorhandler(HTTPException)
    def http_error(err: HTTPException) -> tuple[Response, int]:
        if (err.code or 500) >= 500 or err.code == 400:
            logger.warning("%s %s: %s", request.method, request.path, err.description)
        return jsonify(error=err.description), err.code or 500

    @app.errorhandler(ValueError)
    @app.errorhandler(KeyError)
    def bad_input(err: Exception) -> tuple[Response, int]:
        logger.warning("%s %s: %s", request.method, request.path, str(err).strip("'\""))
        return jsonify(error=str(err).strip("'\"")), 400

    @app.get("/")
    def index() -> Response:
        return app.send_static_file("index.html")

    @app.get("/api/report.csv")
    def report_file() -> Response:
        """The quality report (points, then control / check summary) as CSV."""
        with session.lock:
            text = report_csv(session.project, session.orientation, session.use_world)
            name = f"{session.project_path.stem}_report.csv"
        return Response(
            text,
            mimetype="text/csv",
            headers={"Content-Disposition": f'attachment; filename="{name}"'},
        )

    @app.get("/api/state")
    def state() -> Response:
        with session.lock:
            all_stats = {
                p.label: point_stats(session.orientation, p, session.use_world)
                for p in session.project.points.values()
            }
            points = [
                {
                    "label": p.label,
                    "world": p.world,
                    "check": p.check,
                    "observations": {
                        n: {"x": x, "y": y} for n, (x, y) in p.observations.items()
                    },
                    "stats": asdict(all_stats[p.label]),
                    "pending": sum(m.status == "pending" for m in p.matches.values()),
                }
                for p in session.project.points.values()
            ]
            series = session.state_series()
            summary = {
                role: asdict(
                    summarize(
                        all_stats[p.label]
                        for p in session.project.points.values()
                        if p.check == (role == "check")
                    )
                )
                for role in ("control", "check")
            }
            src = session.project.sources
            return jsonify(
                images=session.images,
                points=points,
                series=series,
                series_mode=session.series_mode(),
                series_mode_set=session.project.series_mode,
                drift_model=session.project.drift_model,
                drift_robust=session.project.drift_robust,
                transformation=session.transformation_state(),
                coregistration=session.coregistration_flags(),
                quality=session.quality_state(),
                excluded=len(session.project.excluded_images),
                summary=summary,
                oriented=session.oriented,
                sources={
                    "image_dir": str(src.image_dir) if src.image_dir else None,
                    "reconstruction": (
                        str(src.reconstruction) if src.reconstruction else None
                    ),
                    "georeferenced": src.georeferenced,
                },
                project_path=str(session.project_path.resolve()),
                crs=session.project.crs,
                native_dialog=session.native_dialog,
                matching=_HAS_CV2,
            )

    # ------------------------------------------------------------ sources
    @app.get("/api/fs")
    def list_folder() -> Response:
        default = session.image_dir or session.project_path.resolve().parent
        path = Path(request.args.get("path") or default).expanduser().resolve()
        if not path.is_dir():
            abort(400, f"not a folder: {path}")
        return jsonify(_list_folder(path, request.args.get("json") == "1"))

    @app.get("/api/places")
    def places() -> Response:
        src = session.project.sources
        candidates = [
            ("Home", Path.home()),
            ("Project", session.project_path.resolve().parent),
            ("Images", src.image_dir),
            ("Reconstruction", src.reconstruction),
        ]
        return jsonify(
            places=[
                {"name": name, "path": str(path)}
                for name, path in candidates
                if path is not None and Path(path).is_dir()
            ],
            native=session.native_dialog,
        )

    @app.post("/api/native-dialog")
    def native() -> Response:
        body = request.get_json(force=True)
        pick = (
            native_dialog.pick_project
            if body.get("mode") == "project"
            else native_dialog.pick_folder
        )
        try:
            path = pick(body.get("start"), body.get("title", ""))
        except RuntimeError as err:
            abort(400, str(err))
        return jsonify(path=str(path) if path else None)

    @app.post("/api/project/open")
    def open_project() -> Response:
        body = request.get_json(force=True)
        with session.lock:
            warnings = session.open_project(body["path"])
            return jsonify(
                warnings=warnings,
                n_images=len(session.images),
                n_points=len(session.project.points),
            )

    @app.post("/api/sources/images")
    def set_images() -> Response:
        body = request.get_json(force=True)
        with session.lock:
            n = session.set_image_dir(body["path"])
        return jsonify(n_images=n)

    @app.post("/api/sources/reconstruction")
    def set_reconstruction() -> Response:
        body = request.get_json(force=True)
        with session.lock:
            n = session.set_reconstruction(
                body.get("path"), bool(body.get("georeferenced", False))
            )
        return jsonify(n_oriented=n, n_images=len(session.images))

    @app.post("/api/import/markers")
    def import_markers() -> Response:
        overwrite = request.form.get("overwrite") == "true"
        regex = request.form.get("match_regex") or None
        report = ImportReport()

        def text(field: str) -> str | None:
            f = request.files.get(field)
            return f.read().decode("utf-8-sig") if f and f.filename else None

        world_text, obs_text, project_text, other_text = (
            text("world"),
            text("observations"),
            text("project"),
            text("other"),
        )
        if not (world_text or obs_text or project_text or other_text):
            abort(400, "choose at least one file")
        if request.form.get("preview") == "true":
            # what a world import would change, nothing is saved
            return jsonify(world_changes(session, world_text) if world_text else {})
        fmt = request.form.get("format")
        if other_text and not fmt:
            abort(400, "choose the format of the file from other software")
        with session.lock:
            project = session.project
            if project_text:
                other = project_from_dict(json.loads(project_text))
                world = {p.label: p.world for p in other.points.values() if p.world}
                report.world += merge_world(project, world)
                rows = [
                    (name, p.label, x, y)
                    for p in other.points.values()
                    for name, (x, y) in p.observations.items()
                ]
                for p in other.points.values():
                    pt = project.point(p.label)
                    pt.check = pt.check or p.check
                imported, kept = merge_observations(project, rows, overwrite)
                report.imported += imported
                report.kept += kept
                missing = sorted({r[0] for r in rows} - set(session.names))
                if missing:
                    report.warnings.append(
                        f"{len(missing)} images of that project are not loaded; "
                        f"their coordinates were added to the project anyway "
                        f"({describe_names(missing)})."
                    )
            # each file goes through the same path as the Python API
            for imported_file in (
                Imported(world=parse_world_csv(world_text)) if world_text else None,
                Imported(observations=parse_observation_rows(obs_text))
                if obs_text
                else None,
                import_text(other_text, str(fmt)) if other_text else None,
            ):
                if imported_file is not None:
                    report.add(
                        merge_imported(
                            project, imported_file, session.names, regex, overwrite
                        )
                    )
            session.save()
        logger.info("import: %s", "; ".join(report.summary()))
        return jsonify(
            asdict(report) | {"level": report.level, "summary": report.summary()}
        )

    # -------------------------------------------------------------- images
    @app.get("/api/images/<path:name>")
    def image(name: str) -> Response:
        if name not in session.names or session.image_dir is None:
            abort(404)
        return send_from_directory(session.image_dir, name, max_age=3600)

    # -------------------------------------------------------------- points
    @app.get("/api/points/<label>")
    def point(label: str) -> Response:
        with session.lock:
            if label not in session.project.points:
                abort(404)
            return jsonify(session.point_detail(label))

    @app.post("/api/points")
    def add_point() -> Response:
        body = request.get_json(force=True)
        label = str(body.get("label", "")).strip()
        if not label:
            abort(400, "empty label")
        with session.lock:
            point = session.project.point(label)
            if body.get("world") is not None:
                point.world = [float(v) for v in body["world"]]
            if body.get("check") is not None:
                point.check = bool(body["check"])
            session.save()
            return jsonify(session.point_detail(label))

    @app.patch("/api/points/<label>")
    def update_point(label: str) -> Response:
        """Change a point: `check` (bool) and/or `world` ([X, Y, Z] or null)."""
        body = request.get_json(force=True)
        with session.lock:
            if label not in session.project.points:
                abort(404)
            point = session.project.points[label]
            if "check" in body:
                point.check = bool(body["check"])
            if "world" in body:
                world = body["world"]
                if world is None:
                    point.world = None
                elif (
                    isinstance(world, list)
                    and len(world) == 3
                    and all(_is_number(v) and json_num(v) is not None for v in world)
                ):
                    point.world = [float(v) for v in world]
                else:
                    abort(400, "world must be [X, Y, Z] or null")
            session.save()
            return jsonify(session.point_detail(label))

    @app.post("/api/points/delete")
    def delete_points() -> Response:
        """Delete several points at once: `{"labels": [...]}`."""
        labels = request.get_json(force=True)["labels"]
        with session.lock:
            removed = sum(
                session.project.points.pop(str(label), None) is not None
                for label in labels
            )
            session.save()
        return jsonify(removed=removed)

    @app.post("/api/projections/remove")
    def remove_projections() -> Response:
        """Remove the projections (measurements and matches) of points in images.

        Body: `labels` and `images`, all the combinations are removed. Nothing is
        removed if a label is unknown.
        """
        body = request.get_json(force=True)
        labels = [str(label) for label in body.get("labels", [])]
        images = {str(name) for name in body.get("images", [])}
        with session.lock:
            points = session.project.points
            unknown = [label for label in labels if label not in points]
            if unknown:
                abort(404, f"no such point: {', '.join(unknown)}")
            measurements = matches = 0
            for label in labels:
                point = points[label]
                for name in images:
                    measurements += point.observations.pop(name, None) is not None
                    matches += point.matches.pop(name, None) is not None
            logger.info(
                "projections removed: %d measurement(s), %d match(es) of %d point(s) "
                "in %d image(s)",
                measurements, matches, len(labels), len(images),
            )  # fmt: skip
            session.save()
        return jsonify(measurements=measurements, matches=matches)

    @app.post("/api/images/remove")
    def remove_images() -> Response:
        """Take images out of the project, the files stay: `{"names": [...]}`."""
        names = [str(n) for n in request.get_json(force=True)["names"]]
        with session.lock:
            dropped = exclude_images(session.project, names)
            session._index_images()
            logger.info(
                "images removed from the project: %d (%d measurements)",
                len(names),
                dropped,
            )
            session.save()
        return jsonify(removed=len(names), measurements=dropped)

    @app.post("/api/images/move-excluded")
    def move_excluded() -> Response:
        """Move the files of the removed images to a folder: `{"path": "..."}`.

        The sub-folders are kept (`p2/a.jpg` -> `path/p2/a.jpg`). A file that already
        exists there is left alone and reported. The names of the images moved leave the
        list of removed images (their files are gone from the image folder), so moving
        them back brings them back into the project.
        """
        raw = request.get_json(force=True).get("path")
        if not raw:
            abort(400, "no destination folder")
        target = Path(str(raw)).expanduser().resolve()
        with session.lock:
            source = session.image_dir
            if source is None:
                abort(400, "no image folder in this project")
            root = source.resolve()
            if target == root or root in target.parents:
                abort(400, "the destination must not be the image folder or inside it")
            moved, missing, clashes = [], [], []
            for name in sorted(session.project.excluded_images):
                src = root / name
                dst = target / name
                if not src.is_file():
                    missing.append(name)
                elif dst.exists():
                    clashes.append(name)
                else:
                    try:
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        shutil.move(str(src), str(dst))
                    except OSError as err:
                        abort(400, f"cannot move {name}: {err}")
                    moved.append(name)
            session.project.excluded_images -= set(moved) | set(missing)
            session.save()
            logger.info(
                "moved %d removed image(s) to %s (%d already there, %d not found)",
                len(moved), target, len(clashes), len(missing),
            )  # fmt: skip
            return jsonify(
                moved=len(moved),
                already_there=clashes,
                not_found=len(missing),
                path=str(target),
            )

    @app.post("/api/images/export")
    def export_images() -> Response:
        """Copy the project's images to a folder: `{"path", "project": bool}`.

        With `project`, also writes a project file there (named like this one) with
        the markers of the copied images.
        """
        body = request.get_json(force=True)
        target = Path(str(body["path"])).expanduser().resolve()
        with session.lock:
            source = session.image_dir
            if source is None:
                abort(400, "no image folder in this project")
            if target == source.resolve():
                abort(400, "the target is the image folder itself")
            names = list(session.names)
            project_file = (
                target / session.project_path.name if body.get("project") else None
            )
            if project_file is not None and project_file.exists():
                abort(400, f"{project_file.name} is already in the target folder")
            copied, skipped = copy_images(source, names, target)
            if project_file is not None:
                save_project(
                    project_subset(session.project, names, target), project_file
                )
        extra = f", project {project_file.name}" if project_file else ""
        logger.info(
            "images copied to %s: %d copied, %d already there%s",
            target,
            copied,
            skipped,
            extra,
        )
        return jsonify(
            copied=copied,
            skipped=skipped,
            project=str(project_file) if project_file else None,
        )

    @app.delete("/api/points/<label>")
    def delete_point(label: str) -> Response:
        with session.lock:
            session.project.points.pop(label, None)
            session.save()
        return jsonify(ok=True)

    @app.put("/api/points/<label>/observations/<path:name>")
    def set_observation(label: str, name: str) -> Response:
        if name not in session.names:
            abort(404)
        body = request.get_json(force=True)
        with session.lock:
            point = session.project.point(label)
            point.observations[name] = (float(body["x"]), float(body["y"]))
            # a manual measurement overrides a match; its score and ratio described
            # the matched position, so they go with it (and it is marked corrected)
            if point.matches.pop(name, None) is not None:
                point.corrected.add(name)
            session.save()
            return jsonify(session.point_detail(label))

    @app.delete("/api/points/<label>/observations/<path:name>")
    def delete_observation(label: str, name: str) -> Response:
        with session.lock:
            if label not in session.project.points:
                abort(404)
            session.project.points[label].observations.pop(name, None)
            session.project.points[label].matches.pop(name, None)
            session.project.points[label].corrected.discard(name)
            session.save()
            return jsonify(session.point_detail(label))

    # ------------------------------------------------------------ matching
    @app.post("/api/match")
    def run_match() -> Response:
        """Find points in other images by template matching (extra `match`).

        Body: `labels` and `images` (default all), `mode` (`block`, default, or
        `series`), `preset` (`zncc`, `oc`, `robust`), `search_radius`,
        `series_radius`, `local_radius`, `masters` (series: images to cut the
        templates from), `warp`, `band_px`, `bank`, `masks_dir` (see `match_points`),
        `policy` (`AcceptPolicy` fields; default manual review), `transform`
        (series: `off`, `features` or `markers`: where the transformation that guides
        the tracking comes from; default the project's setting) and
        `existing` (`keep`, `rejected` or `all`: what to do with the matches already
        there) and `measurements` (also search where a point is measured), see
        `match_points`; `retry_rejected` still means `rejected`).
        Stoppable with `/api/match/cancel`; the response then
        has `cancelled` set and keeps what was matched.
        """
        body = request.get_json(force=True)
        existing = str(body.get("existing") or "keep")
        if existing not in ("keep", "rejected", "all"):
            abort(400, "existing must be keep, rejected or all")
        policy = AcceptPolicy.from_dict({"mode": "manual", **body.get("policy", {})})
        params = params_from_preset(
            str(body.get("preset", "robust")), body.get("search_radius")
        )
        logger.info(
            "match request: %s mode, %s point(s), %s image(s), preset %s, policy %s",
            body.get("mode", "block"),
            len(body["labels"]) if body.get("labels") is not None else "all",
            len(body["images"]) if body.get("images") is not None else "all",
            body.get("preset", "robust"), policy.mode,
        )  # fmt: skip
        masks_dir = body.get("masks_dir") or None
        if masks_dir is not None and not Path(masks_dir).is_dir():
            abort(400, f"masks folder not found: {masks_dir}")
        transform = body.get("transform") or None
        if transform is not None and transform not in TRANSFORM_SOURCES:
            abort(400, f"transform must be one of {', '.join(TRANSFORM_SOURCES)}")
        session.match_cancel.clear()
        session.match_progress = (0, 0)
        with session.lock:
            try:
                report = match_points(
                    session.project,
                    labels=body.get("labels"),
                    images=body.get("images"),
                    params=params,
                    policy=policy,
                    orientation=session.orientation,
                    retry_rejected=bool(body.get("retry_rejected", False)),
                    existing=existing,
                    measurements=bool(body.get("measurements", False)),
                    mode=str(body.get("mode", "block")),
                    series_radius=int(body.get("series_radius", 60)),
                    local_radius=int(body.get("local_radius", 8)),
                    masters=body.get("masters"),
                    warp=str(body.get("warp", "none")),
                    band_px=float(body.get("band_px", 4.0)),
                    bank=int(body.get("bank", 0)),
                    transform=transform,
                    masks_dir=masks_dir,
                    progress=lambda done, total: setattr(
                        session, "match_progress", (done, total)
                    ),
                    cancel=session.match_cancel.is_set,
                )
            except ImportError as err:
                logger.error("%s", err)
                abort(501, str(err))
            except Exception:
                logger.exception("matching failed")
                raise
            finally:
                session.match_progress = None
            session.save()
            return jsonify(report.to_dict())

    @app.get("/api/match/progress")
    def match_progress() -> Response:
        """Progress of the running matching (no session lock)."""
        done, total = session.match_progress or (0, 0)
        return jsonify(
            running=session.match_progress is not None, done=done, total=total
        )

    @app.post("/api/match/cancel")
    def cancel_match() -> Response:
        """Stop the running matching after the current point (no session lock)."""
        session.match_cancel.set()
        logger.info("matching: cancel requested")
        return jsonify(ok=True)

    # ------------------------------------------------- transformation (series)
    @app.put("/api/project/transformation")
    def set_transformation() -> Response:
        """Settings of the transformation between the images of a series.

        Body (all optional): `source` (`off`, `features`, `markers`), `features`
        (`FeatureSettings` fields) and `markers` (`model`, `robust`, `tolerance_px`).
        Changing the source drops the stored transforms of the other source; the
        marker-based ones are fitted again at once, the feature-based ones come from
        `/api/transform/estimate`.
        """
        body = request.get_json(force=True)
        project = session.project
        with session.lock:
            source = body.get("source", project.transform_source)
            if source not in TRANSFORM_SOURCES:
                abort(400, f"source must be one of {', '.join(TRANSFORM_SOURCES)}")
            try:
                features = replace(project.features, **(body.get("features") or {}))
            except (TypeError, ValueError) as err:
                abort(400, str(err))
            markers = body.get("markers") or {}
            model = markers.get("model", project.drift_model)
            robust = markers.get("robust", project.drift_robust)
            if model not in DRIFT_MODELS or robust not in DRIFT_ROBUST:
                abort(400, "unknown model or robust method")
            try:
                tol = float(markers.get("tolerance_px", project.drift_tolerance_px))
            except (TypeError, ValueError):
                abort(400, "tolerance_px must be a number")
            project.features = features
            project.drift_model, project.drift_robust = model, robust
            project.drift_tolerance_px = tol
            if source != project.transform_source:
                project.transform_source = source
                keep = source if source != "off" else None
                for name in [
                    n
                    for n, d in project.transforms.items()
                    if (d.source or "markers") != keep
                ]:
                    del project.transforms[name]
                if keep != "features":
                    project.feature_signature.clear()
                logger.info("transformation source: %s", source)
            session.save()
            return jsonify(session.transformation_state())

    @app.put("/api/series/<key>/mask")
    def set_series_mask(key: str) -> Response:
        """Stable-area mask of a series: `{"path": "..."}` (null removes it)."""
        raw = request.get_json(force=True).get("path")
        with session.lock:
            if key not in group_series(session.names):
                abort(404, f"unknown series {key}")
            if not raw:
                session.project.series_masks.pop(key, None)
            else:
                path = Path(str(raw)).expanduser()
                if not path.is_file():
                    abort(400, f"mask not found: {path}")
                try:
                    load_stable_mask(path)
                except Exception as err:
                    abort(400, f"cannot read the mask: {err}")
                session.project.series_masks[key] = path.resolve()
            session.save()
            return jsonify(session.transformation_state())

    @app.post("/api/transform/estimate")
    def estimate_transform() -> Response:
        """Estimate the image -> master transforms from image features.

        Body: `series` (one series key, default all) and `images` (default every
        image of the series). Stoppable with `/api/transform/cancel`. Keeps what was
        estimated when cancelled.
        """
        body = request.get_json(force=True)
        if session.project.transform_source != "features":
            abort(400, "set the transformation source to image features first")
        with session.lock:
            names = body.get("images") or session.names
            if body.get("series"):
                names = [n for n in names if series_key(n) == body["series"]]
            session.transform_cancel.clear()
            session.transform_progress = (0, 0)
            cache, debug = session.cache_dirs()
            try:
                result = estimate_transforms(
                    session.project,
                    names,
                    progress=lambda d, t: setattr(
                        session, "transform_progress", (d, t)
                    ),
                    cancel=session.transform_cancel.is_set,
                    cache_dir=cache,
                    debug_dir=debug if session.project.features.debug_every else None,
                )
            except (ImportError, ValueError) as err:
                abort(501 if isinstance(err, ImportError) else 400, str(err))
            except Exception:
                logger.exception("transform estimation failed")
                raise
            finally:
                session.transform_progress = None
            session.transform_report = {
                "estimated": len(result.estimated),
                "failed": result.failed,
                "warnings": result.warnings,
                "cached": result.cached,
                "cancelled": result.cancelled,
                "skipped_series": result.skipped_series,
                "debug_dir": str(debug)
                if session.project.features.debug_every
                else None,
            }
            session.save()
            return jsonify(session.transform_report)

    # ------------------------------------------------------- image quality
    @app.post("/api/quality/run")
    def run_quality() -> Response:
        """Measure the quality of the images (`series` and `images` as for transforms).

        With `reject` true, the images whose score is below the project's threshold are
        taken out of the project afterwards (as `/api/images/remove`). Progress and
        cancel are those of the other long jobs.
        """
        body = request.get_json(force=True)
        with session.lock:
            names = body.get("images") or session.names
            if body.get("series"):
                names = [n for n in names if series_key(n) == body["series"]]
            session.transform_cancel.clear()
            session.transform_progress = (0, 0)
            try:
                result = compute_quality(
                    session.project,
                    names,
                    progress=lambda d, t: setattr(
                        session, "transform_progress", (d, t)
                    ),
                    cancel=session.transform_cancel.is_set,
                )
            except (ImportError, ValueError) as err:
                abort(501 if isinstance(err, ImportError) else 400, str(err))
            finally:
                session.transform_progress = None
            rejected, dropped = [], 0
            if body.get("reject") and not result.cancelled:
                found = reject_candidates(
                    session.project,
                    session.project.quality_reject_below,
                    body.get("series"),
                    session.names,
                )
                rejected = [n for n, _ in found]
                if rejected:
                    dropped = exclude_images(session.project, rejected)
                    session._index_images()
            session.save()
            logger.info(
                "image quality: %d measured, %d failed, %d rejected",
                result.computed, len(result.failed), len(rejected),
            )  # fmt: skip
            return jsonify(
                computed=result.computed,
                failed=result.failed,
                cancelled=result.cancelled,
                rejected=rejected,
                measurements=dropped,
            )

    @app.put("/api/quality/settings")
    def set_quality_settings() -> Response:
        """The threshold: `{"reject_below": -1.5}` (a score; lower is worse)."""
        try:
            value = float(request.get_json(force=True)["reject_below"])
        except (KeyError, TypeError, ValueError):
            abort(400, "reject_below must be a number")
        with session.lock:
            session.project.quality_reject_below = value
            session.save()
            return jsonify(session.quality_state())

    @app.post("/api/quality/reject")
    def reject_by_quality() -> Response:
        """Images scored below a threshold: `{"below", "series", "apply": bool}`.

        Lists them (worst first); with `apply`, takes them out of the project (the files
        stay, as in `/api/images/remove`).
        """
        body = request.get_json(force=True)
        with session.lock:
            below = float(body.get("below", session.project.quality_reject_below))
            found = reject_candidates(
                session.project, below, body.get("series"), session.names
            )
            dropped = 0
            if body.get("apply") and found:
                dropped = exclude_images(session.project, [n for n, _ in found])
                session._index_images()
                session.save()
            return jsonify(
                below=below,
                images=[
                    {"name": n, "score": round(s.score, 2), "reason": s.reason}
                    for n, s in found
                ],
                applied=bool(body.get("apply")),
                measurements=dropped,
            )

    @app.post("/api/transform/clear")
    def clear_transforms() -> Response:
        """Remove the stored image-feature transforms: `{"series": "p2"}` or all.

        Measurements are not touched. The marker-based transforms are refitted at
        every edit, so there is nothing to clear for that source.
        """
        key = request.get_json(force=True).get("series") or None
        project = session.project
        with session.lock:
            if project.transform_source == "markers":
                abort(
                    400,
                    "marker-based transforms are refitted at every edit; "
                    "set the source to Nothing to have none",
                )
            if key is not None and key not in group_series(session.names):
                abort(404, f"unknown series {key}")
            gone = [
                n for n in project.transforms if key is None or series_key(n) == key
            ]
            for name in gone:
                del project.transforms[name]
            for k in [key] if key else list(project.feature_signature):
                project.feature_signature.pop(k, None)
            session.transform_report = None
            session.save()
            logger.info("cleared %d transform(s) of %s", len(gone), key or "all series")
            return jsonify(cleared=len(gone), series=key)

    @app.post("/api/transform/warp")
    def warp_images() -> Response:
        """Write the images warped onto their series master (needs transforms).

        Body: `path` (output folder, not the image folder), `series` (default all)
        and `images`. Progress and cancel are those of the estimation. With the
        debug option on, a figure of the warped image over the master is written to
        `path/_debug/` for every N-th image.
        """
        body = request.get_json(force=True)
        raw = body.get("path")
        if not raw:
            abort(400, "no output folder")
        out = Path(str(raw)).expanduser()
        with session.lock:
            if not session.project.transforms:
                abort(
                    400, "no transforms yet: set a source in Settings, Coregistration"
                )
            names = body.get("images") or session.names
            if body.get("series"):
                names = [n for n in names if series_key(n) == body["series"]]
            session.transform_cancel.clear()
            session.transform_progress = (0, 0)
            try:
                result = export_warped(
                    session.project,
                    names,
                    out,
                    progress=lambda d, t: setattr(
                        session, "transform_progress", (d, t)
                    ),
                    cancel=session.transform_cancel.is_set,
                    debug_dir=out / "_debug"
                    if session.project.features.debug_every
                    else None,
                )
            except (ImportError, ValueError, OSError) as err:
                abort(501 if isinstance(err, ImportError) else 400, str(err))
            finally:
                session.transform_progress = None
            logger.info(
                "warped images: %d written to %s, %d skipped",
                len(result.written),
                out,
                len(result.skipped),
            )
            return jsonify(
                written=len(result.written),
                skipped=result.skipped,
                figures=result.figures,
                cancelled=result.cancelled,
                path=str(out),
            )

    @app.get("/api/transform/progress")
    def transform_progress() -> Response:
        """Progress of the running estimation (no session lock)."""
        done, total = session.transform_progress or (0, 0)
        return jsonify(
            running=session.transform_progress is not None, done=done, total=total
        )

    @app.post("/api/transform/cancel")
    def cancel_transform() -> Response:
        """Stop the running estimation after the current image (no session lock)."""
        session.transform_cancel.set()
        return jsonify(ok=True)

    @app.post("/api/project/drift-model")
    def set_drift_model() -> Response:
        """The model fitted to the motion between images: `{"model": "auto" | ...}`.

        The transforms are fitted again from the current markers with it.
        """
        model = str(request.get_json(force=True).get("model", ""))
        if model not in DRIFT_MODELS:
            abort(400, f"model must be one of {', '.join(DRIFT_MODELS)}")
        with session.lock:
            session.project.drift_model = model
            logger.info("drift model: %s", model)
            session.save()
            return jsonify(drift_model=model)

    @app.post("/api/project/drift-robust")
    def set_drift_robust() -> Response:
        """How the fit resists wrong markers: `{"robust": "exhaustive" | ...}`."""
        robust = str(request.get_json(force=True).get("robust", ""))
        if robust not in DRIFT_ROBUST:
            abort(400, f"robust must be one of {', '.join(DRIFT_ROBUST)}")
        with session.lock:
            session.project.drift_robust = robust
            logger.info("drift robust fit: %s", robust)
            session.save()
            return jsonify(drift_robust=robust)

    @app.post("/api/project/series")
    def set_series_mode() -> Response:
        """Project type: `{"enabled": true}` series, `false` block, `null` auto."""
        body = request.get_json(force=True)
        value = body.get("enabled")
        if value is not None and not isinstance(value, bool):
            abort(400, "enabled must be true, false or null")
        with session.lock:
            session.project.series_mode = value
            logger.info(
                "project type: %s",
                "auto" if value is None else "series" if value else "block",
            )
            session.save()
            return jsonify(series_mode=session.series_mode(), series_mode_set=value)

    # ----------------------------------------------------------------- log
    @app.get("/api/log")
    def get_log() -> Response:
        """Records of the log after id `after` (the app's log panel polls this).

        No session lock: the log must stay readable during a long matching.
        """
        after = request.args.get("after", default=0, type=int)
        limit = min(request.args.get("limit", default=1000, type=int), 5000)
        records, last = MEMORY.since(after, limit)
        return jsonify(records=records, last=last, level=current_level())

    @app.post("/api/log/clear")
    def clear_log() -> Response:
        MEMORY.clear()
        return jsonify(ok=True)

    @app.get("/api/series/<path:key>")
    def series_info(key: str) -> Response:
        """Images, points and pending matches of one series (counts per series)."""
        with session.lock:
            detail = session.series_detail(key)
        if detail is None:
            abort(404, f"no series {key}")
        return jsonify(detail)

    @app.post("/api/series/master")
    def set_master() -> Response:
        """Set or clear the master image of a series.

        Body: `{"image": name}` makes `name` the master of its series; `{"series":
        key, "clear": true}` removes the master of a series.
        """
        body = request.get_json(force=True)
        with session.lock:
            if body.get("image"):
                image = str(body["image"])
                key = series_key(image)
                if key is None or image not in session.names:
                    abort(400, f"{image} is not in a series folder")
                session.project.series_masters[key] = image
                logger.info("series %s: master is %s", key, image)
            elif body.get("clear") and body.get("series"):
                session.project.series_masters.pop(str(body["series"]), None)
                logger.info("series %s: master cleared", body["series"])
            else:
                abort(400, "give an image, or a series with clear")
            session.save()
            return jsonify(series=session.state_series())

    @app.post("/api/match/review")
    def review_match() -> Response:
        """Accept, reject or reset matches of a point.

        Body: `label`, `status`, and `image` (one name) or `images` (several);
        or `items`, a list of `{"label", "image"}` for several points at once
        (the epoch review). Nothing changes if one of them has no match.
        """
        body = request.get_json(force=True)
        status = str(body["status"])
        if "items" in body:
            items = [(str(i["label"]), str(i["image"])) for i in body["items"]]
        else:
            names = [str(n) for n in body.get("images") or [body["image"]]]
            items = [(str(body["label"]), n) for n in names]
        with session.lock:
            points = session.project.points
            if any(lb not in points or n not in points[lb].matches for lb, n in items):
                abort(404, "no match of a point in some of the images")
            for label, name in items:
                set_match_status(points[label], name, status)
            logger.info("review: %d match(es) %s", len(items), status)
            session.save()
            return jsonify(session.point_detail(items[0][0]) if items else {})

    def export_format(body: Any) -> str:
        """The format of an export request (the old CSV `style` still works)."""
        style = body.get("style")  # old CSV-only parameter
        return body.get("format") or {
            "markers": "markers-csv",
            "world": "world-csv",
        }.get(style, "markers-csv")

    def export_name(fmt: str, stem: str) -> str:
        """File name of format `fmt` for a project named `stem`."""
        return next(f.filename for f in formats() if f.name == fmt).format(stem=stem)

    def export_request(
        body: Any, series: str | None = None
    ) -> tuple[str, str, str, list[str]]:
        """Format name, file name, text and warnings; `series`: only its images."""
        fmt = export_format(body)
        options = dict(body.get("options") or {})  # a POST body; a GET has `?sort=...`
        for opt in next((f.options for f in formats() if f.name == fmt), ()):
            if opt.name in body and opt.name not in options:
                options[opt.name] = body[opt.name]
        with session.lock:
            project = session.project
            stem = session.project_path.stem
            images = None
            if series:
                images = session.series_names(series)
                project = series_markers(project, images)
                stem += f"_{series}"
            try:
                out = export_text(project, fmt, options, images)  # validates the format
            except ValueError as err:
                abort(400, str(err))
        return fmt, export_name(fmt, stem), out.text, out.warnings

    @app.get("/api/formats")
    def list_formats() -> Response:
        return jsonify(
            [
                {
                    "name": f.name,
                    "label": f.label or f.name,
                    "coords": f.coords,
                    "software": f.software,
                    "options": [
                        {
                            "name": o.name,
                            "label": o.label,
                            "choices": [list(c) for c in o.choices],
                            "default": o.default,
                            "kind": o.kind,
                            "help": o.help,
                        }
                        for o in f.options
                    ],
                    "needs_crs": f.needs_crs,
                    "filename": f.filename,
                    "extension": Path(f.filename).suffix,
                    "description": f.description,
                    "can_export": f.write is not None,
                    "can_import": f.read is not None,
                }
                for f in formats()
            ]
        )

    @app.put("/api/crs")
    def set_crs() -> Response:
        """Set (or with an empty value, clear) the CRS of the world coordinates."""
        crs = str(request.get_json(force=True).get("crs") or "").strip()
        with session.lock:
            session.project.crs = crs or None
            session.save()
        return jsonify(crs=session.project.crs)

    @app.post("/api/export/save")
    def export_save() -> Response:
        """Ask where to save on the server's desktop, then write the file there.

        `series`: absent: all images; a series key: its images; `each`: one file
        per series, named after the chosen file with the series key added.
        """
        body = request.get_json(force=True)
        fmt = export_format(body)
        series = body.get("series") or None
        stem = session.project_path.stem
        if series == "each":
            keys: list[str | None] = list(session.series_keys())
            if not keys:
                abort(400, "this project has no series")
            default = export_name(fmt, stem)
        else:
            keys = [series]
            default = export_name(fmt, stem + (f"_{series}" if series else ""))
        start = body.get("start") or session.project_path.parent
        try:
            path = native_dialog.pick_save(start, default, f"Export {fmt}")
        except RuntimeError as err:
            abort(400, str(err))
        if path is None:
            logger.info("export %s cancelled", fmt)
            return jsonify(path=None)
        path = with_export_extension(path, Path(default).suffix)
        outputs = []
        for key in keys:
            _fmt, _name, text, warnings = export_request(body, key)
            target = (
                path.with_name(f"{path.stem}_{key}{path.suffix}")
                if series == "each"
                else path
            )
            outputs.append((target, text, warnings))
        for target, text, _ in outputs:
            try:
                target.write_text(text, encoding="utf-8")
            except OSError as err:
                logger.error("cannot write %s: %s", target, err.strerror)
                abort(400, f"cannot write {target}: {err.strerror}")
            logger.info("exported %s to %s", fmt, target)
        warnings = [w for _, _, ws in outputs for w in ws]
        for w in warnings:
            logger.warning("export %s: %s", fmt, w)
        result = {
            "path": str(outputs[0][0]),
            "folder": str(path.parent),
            "warnings": warnings,
        }
        if series == "each":
            result["files"] = [str(t) for t, _, _ in outputs]
        return jsonify(result)

    @app.get("/api/export")
    @app.get("/api/export.csv")  # old CSV-only route, `?style=markers|world`
    def export() -> Response:
        series = request.args.get("series") or None
        _fmt, name, text, warnings = export_request(request.args, series)
        logger.info("export %s (%s, %d bytes)", _fmt, name, len(text))
        for w in warnings:
            logger.warning("export %s: %s", _fmt, w)
        return Response(
            text,
            mimetype="application/xml" if name.endswith(".xml") else "text/plain",
            headers={
                "Content-Disposition": f"attachment; filename={name}",
                "X-Export-Warnings": " | ".join(warnings),
            },
        )

    return app
