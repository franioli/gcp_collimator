import math

import numpy as np
import pytest
from PIL import Image

from gcp_collimator import (
    AcceptPolicy,
    Point,
    Project,
    load_project,
    match_points,
    save_project,
)
from gcp_collimator.project import project_from_dict, project_to_dict, set_match_status
from gcp_collimator.server import Session, create_app

pytest.importorskip("cv2")

F, Z0, SIZE, C = 1000.0, 50.0, 320, 160.0  # focal [px], plane depth [m], image, centre
SHIFT_PER_M = F / Z0  # px of disparity per metre of baseline
POINT_S = (170.0, 150.0)  # point on the plane, in texture pixels


def _texture(seed: int = 3) -> np.ndarray:
    rng = np.random.default_rng(seed)
    f = np.fft.fft2(rng.normal(size=(SIZE, SIZE)))
    fy, fx = np.meshgrid(np.fft.fftfreq(SIZE), np.fft.fftfreq(SIZE), indexing="ij")
    img = np.fft.ifft2(f * np.exp(-2 * (np.pi * 2.0) ** 2 * (fx**2 + fy**2))).real
    return 255 * (img - img.min()) / np.ptp(img)


class PlaneCameras:
    """Pinhole cameras shifted along x, all looking at the plane z = Z0."""

    def __init__(self, baselines: dict[str, float], bias=(0.0, 0.0)) -> None:
        self.b = baselines
        self.bias = np.array(bias)  # error of the prediction, as of a bad calibration

    def has_image(self, name: str) -> bool:
        return name in self.b

    def project(self, name, xyz):
        p = np.asarray(xyz, float) - [self.b[name], 0, 0]
        if p[2] <= 0:
            return None
        return F * p[:2] / p[2] + C + self.bias

    def ray(self, name, uv):
        d = np.array([(uv[0] - C) / F, (uv[1] - C) / F, 1.0])
        return np.array([self.b[name], 0.0, 0.0]), d / np.linalg.norm(d)

    def depth_range(self, name):
        return Z0 / 2, 2 * Z0

    def depth_hint(self, name, uv):
        return float(Z0 * np.linalg.norm([(uv[0] - C) / F, (uv[1] - C) / F, 1.0]))

    def focal(self, name):
        return F


def _true_uv(baseline: float) -> tuple[float, float]:
    return (POINT_S[0] - SHIFT_PER_M * baseline, POINT_S[1])


def _scene(tmp_path, bias=(0.0, 0.0)):
    """Four images of a textured plane, a point measured in the first two."""
    base = _texture()
    baselines = {f"cam{i}.png": 0.5 * i for i in range(4)}
    for name, b in baselines.items():
        ramp = np.exp(
            -2j * np.pi * np.fft.fftfreq(SIZE)[None, :] * (-SHIFT_PER_M * b)
        )  # image(u) = texture(u + d)
        img = np.fft.ifft2(np.fft.fft2(base) * ramp).real
        Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(tmp_path / name)
    project = Project()
    project.sources.image_dir = tmp_path
    project.points["P"] = Point(
        "P", observations={n: _true_uv(b) for n, b in list(baselines.items())[:2]}
    )
    return project, PlaneCameras(baselines, bias)


def test_matches_are_found_and_accepted_automatically(tmp_path):
    project, cameras = _scene(tmp_path, bias=(3.0, -2.0))  # predictions 3.6 px off
    report = match_points(project, orientation=cameras)
    assert report.count("accepted") == 2 and "2 accepted" in report.summary()[0]
    point = project.points["P"]
    for name, b in (("cam2.png", 1.0), ("cam3.png", 1.5)):
        assert point.matches[name].status == "accepted"
        assert np.allclose(point.observations[name], _true_uv(b), atol=0.25)
        assert point.matches[name].reference in ("cam0.png", "cam1.png")


def test_manual_policy_keeps_matches_pending_until_reviewed(tmp_path):
    project, cameras = _scene(tmp_path)
    policy = AcceptPolicy(mode="manual")
    match_points(project, policy=policy, orientation=cameras)
    point = project.points["P"]
    assert set(point.observations) == {"cam0.png", "cam1.png"}  # nothing added
    assert {m.status for m in point.matches.values()} == {"pending"}

    set_match_status(point, "cam2.png", "accepted")
    assert np.allclose(point.observations["cam2.png"], _true_uv(1.0), atol=0.25)
    set_match_status(point, "cam3.png", "rejected")
    assert "cam3.png" not in point.observations

    again = match_points(project, policy=policy, orientation=cameras)
    assert ("P", "cam3.png", "rejected before") in again.skipped
    retry = match_points(
        project, policy=policy, orientation=cameras, retry_rejected=True
    )
    assert [o.image for o in retry.outcomes] == ["cam3.png"]


def test_far_from_the_prediction_goes_to_review(tmp_path):
    project, cameras = _scene(tmp_path, bias=(8.0, 0.0))
    report = match_points(project, orientation=cameras)  # auto, limit 5 px
    assert report.count("pending") == 2
    assert all("from the prediction" in o.reason for o in report.outcomes)
    rejected = match_points(
        project,
        policy=AcceptPolicy(mode="auto", on_fail="rejected"),
        orientation=cameras,
    )
    assert rejected.count("rejected") == 2


def test_nothing_to_match_is_reported_not_raised(tmp_path):
    project, cameras = _scene(tmp_path)
    project.points["EMPTY"] = Point("EMPTY")
    report = match_points(project, labels=["EMPTY"], orientation=cameras)
    assert report.skipped == [("EMPTY", "", "no measurement")]
    with pytest.raises(ValueError):
        match_points(project, mode="sideways", orientation=cameras)


def test_matches_survive_saving_and_old_files_load(tmp_path):
    project, cameras = _scene(tmp_path)
    match_points(project, policy=AcceptPolicy(mode="manual"), orientation=cameras)
    path = tmp_path / "p.json"
    save_project(project, path)
    loaded = load_project(path).points["P"]
    assert loaded.matches["cam2.png"].status == "pending"
    assert math.isclose(
        loaded.matches["cam2.png"].peak_ratio,
        project.points["P"].matches["cam2.png"].peak_ratio,
        abs_tol=1e-4,  # stored with 4 decimals
    )
    data = project_to_dict(project)
    del data["points"]["P"]["candidates"]  # a file written before matching existed
    assert project_from_dict(data).points["P"].matches == {}


def test_server_runs_matching_and_review(tmp_path):
    project, cameras = _scene(tmp_path)
    client = create_app(Session(project, tmp_path / "p.json", cameras)).test_client()
    r = client.post("/api/match", json={"labels": ["P"]})  # manual by default
    assert r.status_code == 200
    assert {o["status"] for o in r.get_json()["outcomes"]} == {"pending"}
    detail = client.get("/api/points/P").get_json()
    assert detail["matches"]["cam2.png"]["status"] == "pending"
    r = client.post(
        "/api/match/review",
        json={"label": "P", "image": "cam2.png", "status": "accepted"},
    )
    assert r.get_json()["matches"]["cam2.png"]["status"] == "accepted"
    assert "cam2.png" in load_project(tmp_path / "p.json").points["P"].observations
    # a manual measurement overrides the match
    client.put("/api/points/P/observations/cam2.png", json={"x": 5.0, "y": 6.0})
    assert "cam2.png" not in client.get("/api/points/P").get_json()["matches"]


def test_match_command_runs_and_reports_missing_predictions(tmp_path, capsys):
    from gcp_collimator.cli import main

    project, _ = _scene(tmp_path)  # no reconstruction in the project: no prediction
    path = tmp_path / "p.json"
    save_project(project, path)
    main(["match", str(path), "--labels", "P"])
    out = capsys.readouterr().out
    assert "0 matches" in out and "no prediction" in out
    assert (tmp_path / "p.json.bak").exists()
    with pytest.raises(SystemExit):
        main(["match", str(tmp_path / "missing.json")])


def test_server_matching_can_be_cancelled(tmp_path):
    project, cameras = _scene(tmp_path)
    app = create_app(Session(project, tmp_path / "p.json", cameras))
    client = app.test_client()
    assert client.post("/api/match/cancel").status_code == 200
    # the next run clears the flag, so a stale cancel does not stop it
    r = client.post("/api/match", json={"labels": ["P"]})
    assert r.get_json()["cancelled"] is False and len(r.get_json()["outcomes"]) == 2


def test_server_matching_options_and_progress(tmp_path):
    project, cameras = _scene(tmp_path)
    client = create_app(Session(project, tmp_path / "p.json", cameras)).test_client()
    assert client.get("/api/match/progress").get_json()["running"] is False
    body = {"labels": ["P"], "warp": "facing", "band_px": 6, "preset": "zncc"}
    r = client.post("/api/match", json={**body, "policy": {"max_back_px": 1.0}})
    assert r.status_code == 200 and len(r.get_json()["outcomes"]) == 2
    assert client.get("/api/match/progress").get_json()["running"] is False
    missing = client.post("/api/match", json={"masks_dir": str(tmp_path / "nope")})
    assert missing.status_code == 400


def test_existing_option_in_block_mode(tmp_path):
    project, cameras = _scene(tmp_path)
    first = match_points(project, orientation=cameras)
    assert first.count("accepted") == 2
    assert match_points(project, orientation=cameras).outcomes == []  # keep
    again = match_points(project, orientation=cameras, existing="all")
    assert sorted(o.image for o in again.outcomes) == ["cam2.png", "cam3.png"]

    everything = match_points(project, orientation=cameras, measurements=True)
    reference = project.points["P"].matches["cam2.png"].reference
    assert reference not in {o.image for o in everything.outcomes}  # never matched
    with pytest.raises(ValueError, match="existing"):
        match_points(project, orientation=cameras, existing="nope")
