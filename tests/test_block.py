"""Block mode with a single measurement: epipolar search and template warp.

Synthetic scene: a textured plane z = 0 seen by pinhole cameras that look at its
origin from different directions; the images are the exact plane homographies of
the texture, so the true position of every point is known.
"""

import math

import numpy as np
import pytest
from PIL import Image

from gcp_collimator import AcceptPolicy, Point, Project, match_points

cv2 = pytest.importorskip("cv2")

F, W, H = 800.0, 640, 480
RES = 160.0  # texture px per metre, about the ground sampling of the images
TEX = 900


def _texture(seed: int = 7) -> np.ndarray:
    rng = np.random.default_rng(seed)
    f = np.fft.fft2(rng.normal(size=(TEX, TEX)))
    fy, fx = np.meshgrid(np.fft.fftfreq(TEX), np.fft.fftfreq(TEX), indexing="ij")
    img = np.fft.ifft2(f * np.exp(-2 * (np.pi * 1.5) ** 2 * (fx**2 + fy**2))).real
    return (255 * (img - img.min()) / np.ptp(img)).astype(np.float32)


def _look_at(centre: np.ndarray) -> np.ndarray:
    """World-to-camera rotation of a camera at `centre` looking at the origin."""
    z = -centre / np.linalg.norm(centre)
    x = np.cross(z, [0.0, 1.0, 0.0])  # image x to the right, y down
    x /= np.linalg.norm(x)
    return np.stack([x, np.cross(z, x), z])


class PlaneCameras:
    """Orientation protocol for pinhole cameras; the depth hint is deliberately off."""

    def __init__(self, centres: dict[str, tuple[float, float, float]], hint=1.0):
        self.c = {n: np.array(c, float) for n, c in centres.items()}
        self.r = {n: _look_at(c) for n, c in self.c.items()}
        self.hint = hint  # factor applied to the true distance

    def has_image(self, name):
        return name in self.c

    def project(self, name, xyz):
        p = self.r[name] @ (np.asarray(xyz, float) - self.c[name])
        if p[2] <= 0:
            return None
        uv = F * p[:2] / p[2] + [W / 2, H / 2]
        return uv if 0 <= uv[0] < W and 0 <= uv[1] < H else None

    def ray(self, name, uv):
        d = self.r[name].T @ [(uv[0] - W / 2) / F, (uv[1] - H / 2) / F, 1.0]
        return self.c[name], d / np.linalg.norm(d)

    def depth_range(self, name):
        d = np.linalg.norm(self.c[name])
        return 0.5 * d, 2.0 * d

    def depth_hint(self, name, uv):
        return self.hint * float(np.linalg.norm(self.c[name]))

    def focal(self, name):
        return F

    def image(self, name, texture) -> np.ndarray:
        """Render the plane: texture index -> image index homography."""
        r = self.r[name]
        t = -r @ self.c[name]
        k = np.array([[F, 0, W / 2 - 0.5], [0, F, H / 2 - 0.5], [0, 0, 1.0]])
        s = np.array([[RES, 0, TEX / 2], [0, RES, TEX / 2], [0, 0, 1.0]])
        plane = np.stack([r[:, 0], r[:, 1], t], axis=1)
        m = k @ plane @ np.linalg.inv(s)
        # k above takes the projection to index coordinates already
        return cv2.warpPerspective(texture, m, (W, H), flags=cv2.INTER_LINEAR)


CENTRES = {
    "a.png": (0.0, -1.0, 5.0),
    "b.png": (2.5, 0.5, 4.5),
    "c.png": (-3.0, 1.5, 4.0),
}
POINT = np.array([0.15, 0.1, 0.0])


def _scene(tmp_path, hint=1.0, centres=None):
    cams = PlaneCameras(centres or CENTRES, hint)
    texture = _texture()
    for name in cams.c:
        img = np.clip(cams.image(name, texture), 0, 255).astype(np.uint8)
        Image.fromarray(img).save(tmp_path / name)
    project = Project()
    project.sources.image_dir = tmp_path
    uv = cams.project("a.png", POINT)
    project.points["P"] = Point(
        "P", observations={"a.png": (float(uv[0]), float(uv[1]))}
    )
    return project, cams


def _error(project, cams, name):
    got = project.points["P"].matches[name].uv
    return math.dist(got, cams.project(name, POINT))


def test_single_measurement_is_searched_along_the_epipolar_curve(tmp_path):
    # The depth hint is 40 % too far: the prediction is hundreds of px off, far
    # beyond any search window, but the point is on the epipolar curve.
    project, cams = _scene(tmp_path, hint=1.4)
    report = match_points(project, orientation=cams, band_px=3.0)
    assert report.count("accepted") == 2, report.summary()
    for name in ("b.png", "c.png"):
        assert _error(project, cams, name) < 0.5
    window = match_points(
        project,
        orientation=cams,
        images=["b.png"],
        retry_rejected=True,
        policy=AcceptPolicy(mode="auto"),
        band_px=3.0,
    )  # already accepted: nothing left to do
    assert window.outcomes == []


OBLIQUE = {"a.png": (0.0, -1.0, 5.0), "c.png": (-4.5, 1.5, 3.0)}  # 70 deg apart


def test_template_warp_recovers_a_strongly_oblique_view(tmp_path):
    # World z is up and the plane is horizontal: the `vertical` warp is exact.
    project, cams = _scene(tmp_path, hint=1.2, centres=OBLIQUE)
    project.sources.georeferenced = True
    warped = match_points(project, orientation=cams, warp="vertical")
    assert warped.count("accepted") == 1, warped.summary()
    assert _error(project, cams, "c.png") < 0.3
    assert project.points["P"].matches["c.png"].method.endswith("+warp")

    plain_project, _ = _scene(tmp_path, hint=1.2, centres=OBLIQUE)
    match_points(plain_project, orientation=cams)
    assert _error(plain_project, cams, "c.png") > 5  # the unwarped template is lost


def test_back_check_is_a_criterion_of_the_policy(tmp_path):
    project, cams = _scene(tmp_path, hint=1.2)
    policy = AcceptPolicy(mode="auto", max_back_px=1.0)
    report = match_points(project, orientation=cams, warp="bisector", policy=policy)
    assert report.count("accepted") == 2, report.summary()
    strict = AcceptPolicy(mode="auto", max_back_px=1e-6)
    project, cams = _scene(tmp_path, hint=1.2)
    report = match_points(project, orientation=cams, warp="bisector", policy=strict)
    assert all("back match" in o.reason for o in report.outcomes)


def test_progress_and_cancel(tmp_path):
    project, cams = _scene(tmp_path)
    seen: list[tuple[int, int]] = []
    report = match_points(
        project,
        orientation=cams,
        progress=lambda done, total: seen.append((done, total)),
    )
    assert seen[-1] == (3, 3) and not report.cancelled
    project, cams = _scene(tmp_path)
    report = match_points(project, orientation=cams, cancel=lambda: True)
    assert report.cancelled and report.outcomes == []
    assert "cancelled" in " ".join(report.summary())


def test_epipolar_curve_is_sampled_densely_in_pixels(tmp_path):
    """Close to the target's image plane the curve sweeps the frame in a depth step."""
    from gcp_collimator.predict import _epipolar

    cams = PlaneCameras({"a.png": (0.0, -1.0, 5.0), "b.png": (0.5, -1.0, 4.9)})
    centre, direction = cams.ray("a.png", np.array([W / 2, H / 2]))
    lines = _epipolar(cams, "b.png", centre, direction, cams.depth_range("a.png"))
    gaps = [
        math.dist(p, q) for line in lines for p, q in zip(line, line[1:], strict=False)
    ]
    assert gaps and max(gaps) <= 20.0 + 1e-6
