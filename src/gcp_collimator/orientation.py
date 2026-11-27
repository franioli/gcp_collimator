"""Orientation backends: plain images, or images oriented by a COLMAP model.

A backend only has to project world points to pixels and back-project pixels
to rays; prediction logic (`predict.py`) is written against this protocol, so
other sources (Metashape, OpenCV calibration + poses, ...) only need a new
class.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol

import numpy as np


class Orientation(Protocol):
    """Interior + exterior orientation of a set of images."""

    def has_image(self, name: str) -> bool:
        """Whether the image is oriented."""
        ...

    def project(self, name: str, xyz: np.ndarray) -> np.ndarray | None:
        """World point to pixel (COLMAP convention); None if not visible."""
        ...

    def ray(self, name: str, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:
        """Pixel to world ray `(centre, unit direction)`."""
        ...

    def depth_range(self, name: str) -> tuple[float, float] | None:
        """Plausible distance range of scene points from the camera centre."""
        ...

    def depth_hint(self, name: str, uv: np.ndarray) -> float | None:
        """Distance from the centre of the scene seen around pixel `uv`."""
        ...

    def focal(self, name: str) -> float | None:
        """Mean focal length in pixels."""
        ...


class NoOrientation:
    """Plain images: no predictions."""

    def has_image(self, name: str) -> bool:  # noqa: D102
        return False

    def project(self, name: str, xyz: np.ndarray) -> np.ndarray | None:  # noqa: D102
        return None

    def ray(self, name: str, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:  # noqa: D102
        return None

    def depth_range(self, name: str) -> tuple[float, float] | None:  # noqa: D102
        return None

    def depth_hint(self, name: str, uv: np.ndarray) -> float | None:  # noqa: D102
        return None

    def focal(self, name: str) -> float | None:  # noqa: D102
        return None


def _pose(image: Any) -> Any:
    """`cam_from_world` across pycolmap versions (property < 3.13 <= method)."""
    pose = image.cam_from_world
    return pose() if callable(pose) else pose


class ColmapOrientation:
    """Orientation from a COLMAP sparse reconstruction (pycolmap).

    Projection goes through the COLMAP camera model, so lens distortion is
    handled. Distances of the sparse points from each camera give the depth
    range (epipolar curve extent) and the local depth hint.
    """

    def __init__(self, reconstruction: Any, hint_neighbours: int = 15) -> None:
        """Wrap a `pycolmap.Reconstruction` or load one from a folder path."""
        if isinstance(reconstruction, (str, Path)):
            import pycolmap

            reconstruction = pycolmap.Reconstruction(str(reconstruction))
        self.reconstruction = reconstruction
        self.hint_neighbours = hint_neighbours
        self._images: dict[str, Any] = {}
        self._poses: dict[str, Any] = {}
        self._tie: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for image in reconstruction.images.values():
            if not image.has_pose:
                continue
            name = image.name
            self._images[name] = image
            self._poses[name] = _pose(image)
            centre = np.asarray(image.projection_center())
            obs = [p for p in image.points2D if p.has_point3D()]
            uv = np.array([p.xy for p in obs]).reshape(-1, 2)
            xyz = np.array([reconstruction.points3D[p.point3D_id].xyz for p in obs])
            dist = np.linalg.norm(xyz.reshape(-1, 3) - centre, axis=1)
            self._tie[name] = (uv, dist)

    def _camera(self, name: str) -> Any:
        return self.reconstruction.cameras[self._images[name].camera_id]

    def has_image(self, name: str) -> bool:  # noqa: D102
        return name in self._images

    def project(self, name: str, xyz: np.ndarray) -> np.ndarray | None:  # noqa: D102
        if name not in self._images:
            return None
        p_cam = self._poses[name] * np.asarray(xyz, float)
        if p_cam[2] <= 0:
            return None
        camera = self._camera(name)
        uv = camera.img_from_cam(p_cam)
        if uv is None:
            return None
        uv = np.asarray(uv, float).ravel()
        inside = 0 <= uv[0] < camera.width and 0 <= uv[1] < camera.height
        return uv if inside else None

    def ray(self, name: str, uv: np.ndarray) -> tuple[np.ndarray, np.ndarray] | None:  # noqa: D102
        if name not in self._images:
            return None
        ray_cam = self._camera(name).cam_ray_from_img(np.asarray(uv, float))
        if ray_cam is None:
            return None
        rotation = self._poses[name].rotation.matrix()
        direction = rotation.T @ np.asarray(ray_cam, float).ravel()
        centre = np.asarray(self._images[name].projection_center(), float)
        return centre, direction / np.linalg.norm(direction)

    def depth_range(self, name: str) -> tuple[float, float] | None:  # noqa: D102
        dist = self._tie.get(name, (None, np.empty(0)))[1]
        if len(dist) < 2:
            return None
        return 0.5 * float(np.percentile(dist, 1)), 2.0 * float(np.percentile(dist, 99))

    def depth_hint(self, name: str, uv: np.ndarray) -> float | None:  # noqa: D102
        if name not in self._tie or len(self._tie[name][1]) == 0:
            return None
        tie_uv, dist = self._tie[name]
        nearest = np.argsort(np.linalg.norm(tie_uv - np.asarray(uv), axis=1))
        return float(np.median(dist[nearest[: self.hint_neighbours]]))

    def focal(self, name: str) -> float | None:  # noqa: D102
        if name not in self._images:
            return None
        return float(self._camera(name).mean_focal_length())
