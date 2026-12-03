"""Flask backend: serves the UI, the images and a small JSON API."""

from __future__ import annotations

import json
import os
import threading
from dataclasses import asdict
from pathlib import Path
from typing import Any

from flask import Flask, Response, abort, jsonify, request, send_from_directory
from PIL import Image
from werkzeug.exceptions import HTTPException

from . import native_dialog
from .orientation import ColmapOrientation, NoOrientation, Orientation
from .predict import point_stats, predict_point, summarize
from .project import (
    Project,
    backup_project,
    export_csv,
    load_project,
    merge_observations,
    merge_world,
    parse_observations_csv,
    parse_world_csv,
    project_from_dict,
    save_project,
)

# Formats every browser decodes natively.
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
COLMAP_FILES = ("cameras", "images", "points3D")


def scan_images(image_dir: Path) -> list[str]:
    """Browser-readable images below `image_dir`, as relative POSIX paths."""
    return sorted(
        p.relative_to(image_dir).as_posix()
        for p in image_dir.rglob("*")
        if p.suffix.lower() in IMAGE_SUFFIXES
    )


def is_colmap_model(folder: Path) -> bool:
    """Whether the folder holds a COLMAP sparse model (.bin or .txt)."""
    return all(
        (folder / f"{n}.bin").is_file() or (folder / f"{n}.txt").is_file()
        for n in COLMAP_FILES
    )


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
        warnings = []
        src = project.sources
        if orientation is None:
            orientation = NoOrientation()
            if src.reconstruction is not None:
                if is_colmap_model(src.reconstruction):
                    orientation = ColmapOrientation(src.reconstruction)
                else:
                    warnings.append(f"reconstruction not found: {src.reconstruction}")
        if src.image_dir is not None and not src.image_dir.is_dir():
            warnings.append(f"image folder not found: {src.image_dir}")
        self.project = project
        self.project_path = Path(project_path).resolve()
        self.orientation = orientation
        self._index_images()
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

    def _index_images(self) -> None:
        self.images = []
        if self.image_dir is not None and self.image_dir.is_dir():
            for name in scan_images(self.image_dir):
                with Image.open(self.image_dir / name) as im:
                    width, height = im.size
                self.images.append(
                    {
                        "name": name,
                        "width": width,
                        "height": height,
                        "oriented": self.orientation.has_image(name),
                        "focal": self.orientation.focal(name),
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
        return sum(im["oriented"] for im in self.images)

    def save(self) -> None:
        """Persist the project."""
        save_project(self.project, self.project_path)

    def point_detail(self, label: str) -> dict[str, Any]:
        """A point with its per-image status."""
        point = self.project.points[label]
        status = predict_point(self.orientation, point, self.names, self.use_world)
        return {
            "label": label,
            "world": point.world,
            "check": point.check,
            "status": {name: asdict(s) for name, s in status.items()},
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
    app = Flask(__name__, static_folder="static", static_url_path="/static")
    app.config["SESSION"] = session

    @app.errorhandler(HTTPException)
    def http_error(err: HTTPException) -> tuple[Response, int]:
        return jsonify(error=err.description), err.code or 500

    @app.errorhandler(ValueError)
    @app.errorhandler(KeyError)
    def bad_input(err: Exception) -> tuple[Response, int]:
        return jsonify(error=str(err).strip("'\"")), 400

    @app.get("/")
    def index() -> Response:
        return app.send_static_file("index.html")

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
                }
                for p in session.project.points.values()
            ]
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
                native_dialog=session.native_dialog,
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
        report: dict[str, Any] = {"world": 0, "imported": 0, "kept": 0, "unmatched": []}

        def text(field: str) -> str | None:
            f = request.files.get(field)
            return f.read().decode("utf-8-sig") if f and f.filename else None

        world_text, obs_text, project_text = (
            text("world"),
            text("observations"),
            text("project"),
        )
        if not (world_text or obs_text or project_text):
            abort(400, "choose at least one file")
        with session.lock:
            project = session.project
            if project_text:
                other = project_from_dict(json.loads(project_text))
                world = {p.label: p.world for p in other.points.values() if p.world}
                report["world"] += merge_world(project, world)
                rows = [
                    (name, p.label, x, y)
                    for p in other.points.values()
                    for name, (x, y) in p.observations.items()
                ]
                for p in other.points.values():
                    pt = project.point(p.label)
                    pt.check = pt.check or p.check
                imported, kept = merge_observations(project, rows, overwrite)
                report["imported"] += imported
                report["kept"] += kept
                report["unmatched"] += sorted({r[0] for r in rows} - set(session.names))
            if world_text:
                report["world"] += merge_world(project, parse_world_csv(world_text))
            if obs_text:
                if not session.names:
                    abort(
                        400,
                        "import the images first: observations are matched "
                        "to image names",
                    )
                rows, unmatched = parse_observations_csv(obs_text, session.names, regex)
                imported, kept = merge_observations(project, rows, overwrite)
                report["imported"] += imported
                report["kept"] += kept
                report["unmatched"] += unmatched
            session.save()
        return jsonify(report)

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
        """Change the check-point flag of an existing point."""
        body = request.get_json(force=True)
        with session.lock:
            if label not in session.project.points:
                abort(404)
            session.project.points[label].check = bool(body["check"])
            session.save()
            return jsonify(session.point_detail(label))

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
            session.save()
            return jsonify(session.point_detail(label))

    @app.delete("/api/points/<label>/observations/<path:name>")
    def delete_observation(label: str, name: str) -> Response:
        with session.lock:
            if label not in session.project.points:
                abort(404)
            session.project.points[label].observations.pop(name, None)
            session.save()
            return jsonify(session.point_detail(label))

    @app.post("/api/export/save")
    def export_save() -> Response:
        """Ask where to save on the server's desktop, then write the CSV there."""
        body = request.get_json(force=True)
        style = body.get("style", "markers")
        with session.lock:
            text = export_csv(session.project, style)  # validates the style
            start = body.get("start") or session.project_path.parent
        name = f"{session.project_path.stem}_{style}.csv"
        try:
            path = native_dialog.pick_save(start, name, f"Export {style} CSV")
        except RuntimeError as err:
            abort(400, str(err))
        if path is None:
            return jsonify(path=None)
        try:
            path.write_text(text)
        except OSError as err:
            abort(400, f"cannot write {path}: {err.strerror}")
        return jsonify(path=str(path), folder=str(path.parent))

    @app.get("/api/export.csv")
    def export() -> Response:
        style = request.args.get("style", "markers")
        with session.lock:
            text = export_csv(session.project, style)
        filename = f"{session.project_path.stem}_{style}.csv"
        return Response(
            text,
            mimetype="text/csv",
            headers={"Content-Disposition": f"attachment; filename={filename}"},
        )

    return app
