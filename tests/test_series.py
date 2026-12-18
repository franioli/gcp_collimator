import logging

import cv2
import numpy as np
import pytest
from PIL import Image

from gcp_collimator import AcceptPolicy, NoOrientation, Point, Project, match_points
from gcp_collimator.predict import predict_point
from gcp_collimator.project import load_project, save_project
from gcp_collimator.series import coregister, fit_drift, group_series, series_key
from gcp_collimator.server import Session, create_app

SIZE = 400
POINTS = {  # label -> position in the reference image (COLMAP convention)
    "P0": (110.5, 120.5),
    "P1": (290.5, 110.5),
    "P2": (120.5, 290.5),
    "P3": (280.5, 280.5),
    "P4": (200.5, 200.5),
    "P5": (160.5, 250.5),
}


def _texture(seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    f = np.fft.fft2(rng.normal(size=(SIZE, SIZE)))
    fy, fx = np.meshgrid(np.fft.fftfreq(SIZE), np.fft.fftfreq(SIZE), indexing="ij")
    img = np.fft.ifft2(f * np.exp(-2 * (np.pi * 2.0) ** 2 * (fx**2 + fy**2))).real
    return 255 * (img - img.min()) / np.ptp(img)


def _motion(dx: float, dy: float, angle: float = 0.0) -> np.ndarray:
    """2x3 matrix (pixel-index coordinates) of a small camera drift."""
    m = cv2.getRotationMatrix2D((SIZE / 2, SIZE / 2), angle, 1.0)
    m[:, 2] += (dx, dy)
    return m


def _moved(uv: tuple[float, float], m: np.ndarray) -> tuple[float, float]:
    """Where a COLMAP-convention position goes under `m`."""
    x, y = m @ np.array([uv[0] - 0.5, uv[1] - 0.5, 1.0])
    return float(x + 0.5), float(y + 0.5)


def _epoch(base: np.ndarray, m: np.ndarray, gain=1.0, shadow=False) -> Image.Image:
    img = cv2.warpAffine(
        base.astype(np.float32),
        m,
        (SIZE, SIZE),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT,
    )
    img = img * gain + (1 - gain) * 100
    if shadow:
        img[:, 250:] *= 0.5  # a shadow over the right part
    return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))


MOTIONS = {
    "epoch1.png": _motion(8.3, -5.6, 0.6),
    "epoch2.png": _motion(-12.7, 9.1, -1.0),
}


@pytest.fixture()
def scene(tmp_path):
    """Two cameras with three epochs each, a top-level image, points in epoch 0."""
    for cam, seed in (("camA", 1), ("camB", 2)):
        (tmp_path / cam).mkdir()
        base = _texture(seed)
        _epoch(base, _motion(0, 0)).save(tmp_path / cam / "epoch0.png")
        _epoch(base, MOTIONS["epoch1.png"]).save(tmp_path / cam / "epoch1.png")
        _epoch(base, MOTIONS["epoch2.png"], gain=0.8, shadow=True).save(
            tmp_path / cam / "epoch2.png"
        )
    Image.fromarray(np.zeros((40, 40), np.uint8)).save(tmp_path / "top.png")
    project = Project(transform_source="markers")
    project.sources.image_dir = tmp_path
    for label, uv in POINTS.items():
        project.points[label] = Point(label, observations={"camA/epoch0.png": uv})
    return project


def _error(project, label, image) -> float:
    uv = project.points[label].observations[image]
    true = _moved(POINTS[label], MOTIONS[image.split("/")[1]])
    return float(np.hypot(uv[0] - true[0], uv[1] - true[1]))


def test_series_key_and_grouping():
    assert series_key("p2/a.jpg") == "p2" and series_key("a.jpg") is None
    names = ["p3/b.jpg", "p2/z.jpg", "p2/a.jpg", "top.jpg", "alone/x.jpg"]
    assert group_series(names) == {"p2": ["p2/a.jpg", "p2/z.jpg"]}


def test_series_matching_finds_points_and_fits_a_drift(scene):
    report = match_points(scene, mode="series")
    assert report.count("accepted") == 12  # 6 points x 2 epochs
    for image in ("camA/epoch1.png", "camA/epoch2.png"):
        for label in POINTS:
            assert _error(scene, label, image) < 0.4
    drift = scene.drift["camA/epoch1.png"]["camA/epoch0.png"]
    # the motion is a rotation and a shift: the simpler model is kept
    assert drift.kind == "similarity" and drift.n == drift.n_inliers == 6
    assert drift.rms_px < 0.5
    assert all(o.image.startswith("camA/") for o in report.outcomes)  # camB untouched
    assert any("homography" in line for line in report.summary())


def test_a_single_point_gives_a_translation(scene):
    report = match_points(scene, mode="series", labels=["P4"])
    assert report.count("accepted") == 2
    assert scene.drift["camA/epoch1.png"]["camA/epoch0.png"].kind == "translation"


def test_known_pairs_count_in_the_drift(scene):
    true = _moved(POINTS["P0"], MOTIONS["epoch1.png"])
    scene.points["P0"].observations["camA/epoch1.png"] = true  # measured by hand
    match_points(scene, mode="series", labels=["P0", "P1"], images=["camA/epoch1.png"])
    drift = scene.drift["camA/epoch1.png"]["camA/epoch0.png"]
    assert drift.n == 2 and drift.n_inliers == 2


def test_consensus_criteria_send_matches_to_review(scene):
    strict = AcceptPolicy(mode="auto", max_consensus_px=0.02)  # absurdly tight
    report = match_points(
        scene, mode="series", policy=strict, images=["camA/epoch1.png"]
    )
    far = [o for o in report.outcomes if o.status == "pending"]
    assert far and all("of the other points" in o.reason for o in far)


def test_a_drift_from_too_few_points_goes_to_review(scene):
    few = AcceptPolicy(
        mode="advanced",
        checks=("quality", "geometry"),
        min_drift_points=3,
        geo_min_markers=1,
    )
    report = match_points(scene, mode="series", labels=["P5"], policy=few)
    assert report.count("pending") == 2
    assert all("drift agrees with 1 points" in o.reason for o in report.outcomes)


def test_series_prediction_survives_saving(scene, tmp_path):
    match_points(scene, mode="series")
    for name in ("camA/epoch1.png", "camA/epoch2.png"):  # P2 only at the reference
        scene.points["P2"].observations.pop(name, None)
    names = ["camA/epoch0.png", "camA/epoch1.png", "camA/epoch2.png"]
    coregister(scene, names)  # the other five markers give the transforms
    save_project(scene, tmp_path / "p.json")
    loaded = load_project(tmp_path / "p.json")
    status = predict_point(
        NoOrientation(),
        loaded.points["P2"],
        names,
        transforms=loaded.transforms,
        references=loaded.reference_images(),
    )
    assert status["camA/epoch0.png"].source is None  # measured there
    for name in names[1:]:
        s = status[name]
        assert s.source == "series"
        true = _moved(POINTS["P2"], MOTIONS[name.split("/")[1]])
        assert np.hypot(s.predicted[0] - true[0], s.predicted[1] - true[1]) < 1.0


def test_points_without_a_measurement_are_reported(scene):
    scene.points["NEW"] = Point("NEW")
    report = match_points(scene, mode="series", labels=["NEW"])
    assert (
        report.skipped == [("NEW", "", "no measurement in series camA")]
        or (
            "NEW",
            "",
            "no measurement in series camB",
        )
        in report.skipped
    )


def test_fit_drift_rejects_an_outlier_and_grows_with_the_pairs():
    ref = [(100.0, 100.0), (300.0, 120.0), (150.0, 300.0), (320.0, 310.0)]

    def move(r):  # a shift and a 0.6 degree rotation
        return (r[0] + 5.0 - 0.01 * r[1], r[1] - 3.0 + 0.01 * r[0])

    pairs = [(r, move(r)) for r in ref]
    one = fit_drift(pairs[:1])
    assert one.kind == "translation" and one.matrix[2] == pytest.approx(4.0)
    assert fit_drift(pairs).kind == "similarity"
    # a pure shift needs no richer model
    assert fit_drift([(r, (r[0] + 5.0, r[1] - 3.0)) for r in ref]).kind == "translation"
    bad = [*pairs, ((200.0, 200.0), (260.0, 240.0))]  # a wrong match
    drift = fit_drift(bad, tol=3.0)
    assert drift.n == 5 and drift.n_inliers == 4
    assert drift.apply((250.0, 250.0)) == pytest.approx(move((250.0, 250.0)), abs=0.5)
    assert fit_drift([]) is None


def test_server_runs_series_matching(scene, tmp_path):
    client = create_app(Session(scene, tmp_path / "p.json")).test_client()
    r = client.post("/api/match", json={"mode": "series", "labels": ["P4"]})
    assert r.status_code == 200
    body = r.get_json()
    assert {o["status"] for o in body["outcomes"]} == {"pending"}  # manual by default
    assert body["drifts"][0]["kind"] == "translation"
    detail = client.get("/api/points/P4").get_json()
    assert detail["matches"]["camA/epoch1.png"]["status"] == "pending"


def test_correcting_a_proposed_match_makes_it_a_measurement(scene, tmp_path):
    client = create_app(Session(scene, tmp_path / "p.json")).test_client()
    client.post("/api/match", json={"mode": "series", "labels": ["P4"]})
    image = "camA/epoch1.png"
    r = client.put(f"/api/points/P4/observations/{image}", json={"x": 50.5, "y": 60.5})
    assert image not in r.get_json()["matches"]  # the proposal is gone from the review
    assert scene.points["P4"].observations[image] == (50.5, 60.5)


def test_match_command_series_mode(scene, tmp_path, capsys):
    from gcp_collimator.cli import main

    path = tmp_path / "p.json"
    save_project(scene, path)
    main(
        [
            "match",
            str(path),
            "--mode",
            "series",
            "--labels",
            "P4,P5",
            "--policy",
            "auto",
        ]
    )
    out = capsys.readouterr().out
    assert "4 accepted" in out and "drift camA/epoch0.png" in out
    assert "camA/epoch1.png" in load_project(path).points["P4"].observations


def test_master_image_chooses_the_reference(scene):
    for name in ("camA/epoch1.png",):  # the points are also measured at epoch 1
        for label, uv in POINTS.items():
            scene.points[label].observations[name] = _moved(uv, MOTIONS["epoch1.png"])
    default = match_points(scene, mode="series", images=["camA/epoch2.png"])
    assert {o.reference for o in default.outcomes} == {"camA/epoch0.png"}  # earliest
    for point in scene.points.values():
        point.matches.clear()
        point.observations.pop("camA/epoch2.png", None)
    master = match_points(
        scene, mode="series", images=["camA/epoch2.png"], masters=["camA/epoch1.png"]
    )
    assert {o.reference for o in master.outcomes} == {"camA/epoch1.png"}
    assert "camA/epoch1.png" in scene.drift["camA/epoch2.png"]
    assert master.count("accepted") == 6


def test_match_command_master_and_image_patterns(scene, tmp_path, capsys):
    from gcp_collimator.cli import main

    path = tmp_path / "p.json"
    for label, uv in POINTS.items():  # measured at epoch 1 too
        scene.points[label].observations["camA/epoch1.png"] = _moved(
            uv, MOTIONS["epoch1.png"]
        )
    save_project(scene, path)
    args = ["match", str(path), "--mode", "series", "--master", "*epoch1*"]
    main([*args, "--images", "camA/*epoch2*", "--policy", "auto"])
    out = capsys.readouterr().out
    assert "6 accepted" in out and "camA/epoch1.png -> camA/epoch2.png" in out
    with pytest.raises(SystemExit, match="no image matches"):
        main([*args, "--images", "nothing*"])


def test_series_master_endpoint_and_state(scene, tmp_path):
    client = create_app(Session(scene, tmp_path / "p.json")).test_client()
    state = client.get("/api/state").get_json()
    assert state["series"] == {
        "camA": {"n": 3, "master": None, "pending": 0},
        "camB": {"n": 3, "master": None, "pending": 0},
    }
    assert {im["name"]: im["series"] for im in state["images"]}[
        "camA/epoch1.png"
    ] == "camA"
    r = client.post("/api/series/master", json={"image": "camA/epoch1.png"})
    assert r.get_json()["series"]["camA"]["master"] == "camA/epoch1.png"
    assert load_project(tmp_path / "p.json").series_masters == {
        "camA": "camA/epoch1.png"
    }
    r = client.post("/api/series/master", json={"image": "top.png"})  # no series
    assert r.status_code == 400
    r = client.post("/api/series/master", json={"series": "camA", "clear": True})
    assert r.get_json()["series"]["camA"]["master"] is None


def test_master_is_used_by_default_once_set(scene):
    scene.series_masters = {"camA": "camA/epoch1.png"}
    for label, uv in POINTS.items():
        scene.points[label].observations["camA/epoch1.png"] = _moved(
            uv, MOTIONS["epoch1.png"]
        )
    report = match_points(scene, mode="series", images=["camA/epoch2.png"])
    assert {o.reference for o in report.outcomes} == {"camA/epoch1.png"}


def test_pending_count_is_in_the_state(scene, tmp_path):
    match_points(
        scene, mode="series", labels=["P4"], policy=AcceptPolicy(mode="manual")
    )
    client = create_app(Session(scene, tmp_path / "p.json")).test_client()
    points = {
        p["label"]: p["pending"] for p in client.get("/api/state").get_json()["points"]
    }
    assert points["P4"] == 2 and points["P0"] == 0


def test_project_type_is_auto_from_the_folders_unless_set(scene, tmp_path):
    client = create_app(Session(scene, tmp_path / "p.json")).test_client()
    state = client.get("/api/state").get_json()
    assert state["series_mode"] is True and state["series_mode_set"] is None
    r = client.post("/api/project/series", json={"enabled": False})
    assert r.get_json() == {"series_mode": False, "series_mode_set": False}
    assert (
        load_project(tmp_path / "p.json").series_mode is False
    )  # saved in the project
    assert client.get("/api/state").get_json()["series_mode"] is False
    client.post("/api/project/series", json={"enabled": None})  # back to auto
    assert load_project(tmp_path / "p.json").series_mode is None
    assert (
        client.post("/api/project/series", json={"enabled": "yes"}).status_code == 400
    )


def test_a_flat_folder_is_a_block_project_by_default(tmp_path):
    Image.new("RGB", (40, 30)).save(tmp_path / "a.jpg")
    Image.new("RGB", (40, 30)).save(tmp_path / "b.jpg")
    project = Project(transform_source="markers")
    project.sources.image_dir = tmp_path
    client = create_app(Session(project, tmp_path / "p.json")).test_client()
    state = client.get("/api/state").get_json()
    assert state["series"] == {} and state["series_mode"] is False


def test_series_matching_logs_progress_and_details(scene, caplog):
    caplog.set_level(logging.DEBUG, logger="gcp_collimator")
    match_points(scene, mode="series", labels=["P0", "P4"])
    info = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    debug = [r.getMessage() for r in caplog.records if r.levelno == logging.DEBUG]
    assert any(m.startswith("matching, series mode: 2 point(s)") for m in info)
    assert any("series camA: 3 image(s), 3 selected" in m for m in info)
    assert any(m.startswith("done in") for m in info)
    assert any("4 matches: 4 accepted" in m for m in info)
    assert any("drift camA/epoch0.png -> camA/epoch1.png" in m for m in debug)
    assert any(m.startswith("P0 in camA/epoch1.png: accepted") for m in debug)
    assert not [r for r in caplog.records if r.levelno >= logging.WARNING]


def test_series_rematch_after_rejecting_all(scene):
    from gcp_collimator.project import set_match_status

    policy = AcceptPolicy(mode="manual")
    first = match_points(scene, mode="series", labels=["P0"], policy=policy)
    assert first.count("pending") == 2
    for image in list(scene.points["P0"].matches):
        set_match_status(scene.points["P0"], image, "rejected")
    same = match_points(scene, mode="series", labels=["P0"], policy=policy)
    assert same.count("pending") == 0
    assert [r for _, _, r in same.skipped].count("rejected before") == 2
    again = match_points(
        scene, mode="series", labels=["P0"], policy=policy, retry_rejected=True
    )
    assert again.count("pending") == 2
    assert {m.status for m in scene.points["P0"].matches.values()} == {"pending"}


def test_removed_images_leave_the_project_and_survive_saving(scene, tmp_path):
    from gcp_collimator.api import list_images
    from gcp_collimator.project import exclude_images

    measured = sum("camA/epoch0.png" in p.observations for p in scene.points.values())
    assert exclude_images(scene, ["camA/epoch0.png"]) == measured > 0
    names = [im.name for im in list_images(scene)]
    assert "camA/epoch0.png" not in names and "camA/epoch1.png" in names
    assert "camA/epoch0.png" not in scene.points["P0"].observations
    path = tmp_path / "p.json"
    save_project(scene, path)
    assert load_project(path).excluded_images == {"camA/epoch0.png"}


def test_export_copies_the_project_images_and_their_markers(scene, tmp_path):
    client = create_app(Session(scene, tmp_path / "p.json")).test_client()
    client.post("/api/images/remove", json={"names": ["camA/epoch2.png"]})
    target = tmp_path / "new"
    r = client.post("/api/images/export", json={"path": str(target), "project": True})
    assert r.status_code == 200 and r.get_json()["copied"] == 6
    assert (target / "camA" / "epoch0.png").is_file()
    assert not (target / "camA" / "epoch2.png").exists()  # removed from the project
    assert (target / "top.png").is_file()
    new = load_project(target / "p.json")
    assert new.sources.image_dir == target
    assert "camA/epoch2.png" not in new.excluded_images
    assert all(
        set(p.observations) <= set(new.points[p.label].observations)
        for p in new.points.values()
    )
    assert new.points["P0"].observations == {"camA/epoch0.png": POINTS["P0"]}
    again = client.post(
        "/api/images/export", json={"path": str(target), "project": True}
    )
    assert (
        again.status_code == 400
    )  # the project file is already there: nothing copied twice


def test_points_not_found_give_a_single_warning(scene, caplog):
    caplog.set_level(logging.INFO, logger="gcp_collimator")
    scene.points["EDGE"] = Point("EDGE", observations={"camA/epoch0.png": (10.5, 10.5)})
    match_points(scene, mode="series", labels=["EDGE"])
    warnings_ = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert (
        len(warnings_) == 1 and "not found" in warnings_[0] and "EDGE" in warnings_[0]
    )


def test_match_command_logs_to_stderr_and_prints_the_result_to_stdout(
    scene, tmp_path, capsys
):
    from gcp_collimator.cli import main

    path = tmp_path / "p.json"
    save_project(scene, path)
    main(["match", str(path), "--mode", "series", "--labels", "P4", "--policy", "auto"])
    out = capsys.readouterr()
    assert "2 accepted" in out.out and "matching, series mode" not in out.out
    assert "INFO" in out.err and "matching, series mode: 1 point(s)" in out.err
    assert "DEBUG" not in out.err  # the default level is INFO
    main(
        [
            "match",
            str(path),
            "--mode",
            "series",
            "--labels",
            "P4",
            "--log-level",
            "debug",
        ]
    )
    assert "DEBUG" in capsys.readouterr().err
    main(
        [
            "match",
            str(path),
            "--mode",
            "series",
            "--labels",
            "P4",
            "--log-level",
            "ERROR",
        ]
    )
    assert capsys.readouterr().err == ""


def test_template_bank_uses_the_epoch_that_looks_most_like_the_target(tmp_path):
    from gcp_collimator.matching import MatchParams

    (tmp_path / "cam").mkdir()
    base = _texture(1)

    def epoch(m: np.ndarray, shadow: bool) -> Image.Image:
        img = cv2.warpAffine(
            base.astype(np.float32), m, (SIZE, SIZE), flags=cv2.INTER_CUBIC,
            borderMode=cv2.BORDER_REFLECT,
        )  # fmt: skip
        if shadow:
            img[:, 290:] *= 0.3  # the shadow edge crosses the template
        return Image.fromarray(np.clip(img, 0, 255).astype(np.uint8))

    m1, m2 = _motion(6, -4, 0.3), _motion(6.8, -3.6, 0.3)
    epoch(_motion(0, 0), False).save(tmp_path / "cam/e0.png")
    epoch(m1, True).save(tmp_path / "cam/e1.png")
    epoch(m2, True).save(tmp_path / "cam/e2.png")
    uv = (290.5, 110.5)

    def run(bank: int):
        project = Project(transform_source="markers")
        project.sources.image_dir = tmp_path
        project.points["P"] = Point(
            "P", observations={"cam/e0.png": uv, "cam/e1.png": _moved(uv, m1)}
        )
        match_points(
            project, mode="series", images=["cam/e2.png"], bank=bank,
            params=MatchParams(),  # plain ZNCC: the shadow edge matters
            policy=AcceptPolicy(mode="manual"),
        )  # fmt: skip
        return project.points["P"].matches["cam/e2.png"]

    alone, banked = run(0), run(1)
    assert alone.reference == "cam/e0.png" and banked.reference == "cam/e1.png"
    assert banked.score > alone.score


def test_a_second_run_says_that_everything_is_already_measured(scene):
    first = match_points(scene, mode="series")
    assert first.count("accepted") == 12
    again = match_points(scene, mode="series")
    assert again.outcomes == []  # nothing to match: the points are all there
    assert any("12 already measured" in line for line in again.summary())


def _accepted(project) -> int:
    return sum(
        m.status == "accepted"
        for p in project.points.values()
        for m in p.matches.values()
    )


def test_existing_matches_keep_redo_rejected_or_redo_all(scene):
    manual = AcceptPolicy(mode="manual")
    match_points(scene, mode="series")
    assert _accepted(scene) == 12

    # keep (the default): the images that have a match are left alone
    assert match_points(scene, mode="series", existing="keep").outcomes == []

    # redo the rejected only: with none rejected, the accepted ones stay
    assert match_points(scene, mode="series", existing="rejected").outcomes == []
    scene.points["P0"].matches["camA/epoch1.png"].status = "rejected"
    del scene.points["P0"].observations["camA/epoch1.png"]
    assert match_points(scene, mode="series", existing="keep").outcomes == []
    again = match_points(scene, mode="series", existing="rejected")
    assert [(o.label, o.image) for o in again.outcomes] == [("P0", "camA/epoch1.png")]
    assert _accepted(scene) == 12  # the rejected one is accepted now

    # redo all: every match is searched again and replaced
    done = match_points(scene, mode="series", existing="all")
    assert len(done.outcomes) == 12 and _accepted(scene) == 12

    # a replacement that is not accepted gives its measurement back
    pending = match_points(scene, mode="series", existing="all", policy=manual)
    assert len(pending.outcomes) == 12 and _accepted(scene) == 0
    assert "camA/epoch1.png" not in scene.points["P1"].observations
    assert scene.points["P1"].matches["camA/epoch1.png"].status == "pending"


def test_redo_all_never_replaces_a_manual_measurement(scene):
    true = _moved(POINTS["P0"], MOTIONS["epoch1.png"])
    scene.points["P0"].observations["camA/epoch1.png"] = true  # measured by hand
    report = match_points(scene, mode="series", labels=["P0"], existing="all")
    assert scene.points["P0"].observations["camA/epoch1.png"] == true
    assert ("P0", "camA/epoch1.png", "already measured") in report.skipped


def test_measurements_are_replaced_only_by_an_accepted_match(scene):
    from gcp_collimator.project import set_match_status

    true = _moved(POINTS["P0"], MOTIONS["epoch1.png"])
    near = (true[0] + 1.5, true[1] - 1.0)  # measured by hand, a little off
    point = scene.points["P0"]
    point.observations["camA/epoch1.png"] = near
    manual = AcceptPolicy(mode="manual")

    # the new match waits for review and the measurement stays; it has a score now
    run = match_points(
        scene, mode="series", labels=["P0"], measurements=True, policy=manual
    )
    assert ("P0", "camA/epoch1.png") in {(o.label, o.image) for o in run.outcomes}
    assert point.observations["camA/epoch1.png"] == near
    match = point.matches["camA/epoch1.png"]
    assert match.status == "pending" and match.score > 0.5

    # rejecting it does not remove the measurement that was there before
    set_match_status(point, "camA/epoch1.png", "rejected")
    assert point.observations["camA/epoch1.png"] == near

    # the rejected match is kept as "keep" says; retried, the policy accepts it and the
    # measurement is replaced by the match
    kept = match_points(
        scene,
        mode="series",
        labels=["P0"],
        measurements=True,
        images=["camA/epoch1.png"],
    )
    assert kept.outcomes == [] and point.observations["camA/epoch1.png"] == near
    match_points(
        scene,
        mode="series",
        labels=["P0"],
        measurements=True,
        existing="rejected",
        images=["camA/epoch1.png"],
    )
    assert _error(scene, "P0", "camA/epoch1.png") < 0.4
    assert point.observations["camA/epoch1.png"] != near

    # the reference (epoch0) is never matched, and "all" leaves plain measurements alone
    run = match_points(scene, mode="series", labels=["P1"], measurements=True)
    assert "camA/epoch0.png" not in {o.image for o in run.outcomes}
    scene.points["P2"].observations["camA/epoch2.png"] = (
        1.0,
        1.0,
    )  # a bogus measurement
    run = match_points(scene, mode="series", labels=["P2"], existing="all")
    assert scene.points["P2"].observations["camA/epoch2.png"] == (1.0, 1.0)


def _rotated_pairs():
    """Four markers seen again after a 4 degree rotation and a shift."""
    m = _motion(5.0, -3.0, angle=4.0)
    src = [(100.0, 100.0), (400.0, 120.0), (250.0, 300.0), (120.0, 380.0)]
    return [(uv, _moved(uv, m)) for uv in src]


def test_a_chosen_model_is_fitted_whatever_the_number_of_markers():
    pairs = _rotated_pairs()
    assert fit_drift(pairs, model="translation").kind == "translation"
    similarity = fit_drift(pairs, model="similarity")
    assert similarity.kind == "similarity" and similarity.rms_px < 0.05
    # the translation cannot follow the rotation: at most one marker agrees with it
    assert fit_drift(pairs, model="translation").n_inliers <= 1
    assert similarity.n_inliers == 4
    assert fit_drift(pairs, model="homography").kind == "homography"
    # a similarity from 2 markers, where auto would only fit a translation
    assert fit_drift(pairs[:2]).kind == "translation"
    assert fit_drift(pairs[:2], model="similarity").kind == "similarity"
    # too few markers for the model: the next simpler one, and the kind says so
    assert fit_drift(pairs[:3], model="homography").kind == "similarity"
    assert fit_drift(pairs[:1], model="homography").kind == "translation"
    assert fit_drift([], model="similarity") is None
    with pytest.raises(ValueError, match="unknown drift model"):
        fit_drift(pairs, model="affine")


def test_the_model_is_saved_in_the_project_and_used_by_matching(scene, tmp_path):
    import json

    assert scene.drift_model == "auto"
    path = tmp_path / "p.json"
    save_project(scene, path)
    assert "drift_model" not in json.loads(
        path.read_text()
    )  # the default is not written
    scene.drift_model = "translation"
    save_project(scene, path)
    assert load_project(path).drift_model == "translation"

    match_points(scene, mode="series", labels=["P0", "P1", "P2"])
    assert scene.drift["camA/epoch1.png"]["camA/epoch0.png"].kind == "translation"
    scene.drift_model = "auto"
    scene.drift.clear()
    match_points(scene, mode="series", labels=["P0", "P1", "P2"], existing="all")
    assert scene.drift["camA/epoch1.png"]["camA/epoch0.png"].kind == "similarity"


def test_the_model_and_robust_fit_can_be_set_and_refit_the_transforms(scene, tmp_path):
    match_points(scene, mode="series")  # six markers: auto fits a similarity
    session = Session(scene, tmp_path / "p.json")
    client = create_app(session).test_client()
    assert scene.transforms["camA/epoch1.png"].kind == "similarity"
    state = client.get("/api/state").get_json()
    assert (state["drift_model"], state["drift_robust"]) == ("auto", "exhaustive")

    r = client.post("/api/project/drift-model", json={"model": "translation"})
    assert r.get_json() == {"drift_model": "translation"}
    assert scene.transforms["camA/epoch1.png"].kind == "translation"
    saved = load_project(tmp_path / "p.json")
    assert saved.drift_model == "translation"
    assert saved.transforms["camA/epoch1.png"].kind == "translation"
    assert (
        client.post("/api/project/drift-model", json={"model": "x"}).status_code == 400
    )

    r = client.post("/api/project/drift-robust", json={"robust": "lmeds"})
    assert r.get_json() == {"drift_robust": "lmeds"}
    assert scene.transforms["camA/epoch1.png"].robust == "lmeds"
    assert load_project(tmp_path / "p.json").drift_robust == "lmeds"
    assert (
        client.post("/api/project/drift-robust", json={"robust": "x"}).status_code
        == 400
    )

    # the table of the series follows: its transforms are fitted with the model too
    detail = client.get("/api/series/camA").get_json()
    kinds = {i["drift"]["kind"] for i in detail["images"] if i["drift"]}
    assert kinds == {"translation"} and detail["direction"] == "image_to_master"


def test_tracking_uses_the_stored_feature_transforms(scene):
    from gcp_collimator import AcceptPolicy
    from gcp_collimator.features import estimate_transforms

    scene.transform_source = "features"
    scene.series_masters["camA"] = "camA/epoch0.png"
    scene.features.min_inliers, scene.features.clahe = 8, False
    names = ["camA/epoch0.png", "camA/epoch1.png", "camA/epoch2.png"]
    assert not estimate_transforms(scene, names).failed
    report = match_points(
        scene, mode="series", transform="features", policy=AcceptPolicy(mode="auto")
    )
    assert report.count("accepted") == 12
    for image in names[1:]:
        for label in POINTS:
            assert _error(scene, label, image) < 0.4
    # a point seen only in the master is predicted elsewhere through the transforms
    scene.points["P2"].observations = {"camA/epoch0.png": POINTS["P2"]}
    from gcp_collimator.predict import predict_point

    status = predict_point(
        NoOrientation(), scene.points["P2"], names, transforms=scene.transforms,
        references=scene.reference_images(),
    )  # fmt: skip
    for name in names[1:]:
        true = _moved(POINTS["P2"], MOTIONS[name.split("/")[1]])
        assert status[name].source == "series"
        assert np.hypot(*(np.array(status[name].predicted) - true)) < 1.0
    # the prediction came from the features: the stored drift is that transform
    assert scene.drift["camA/epoch1.png"]["camA/epoch0.png"].source == "features"
    # the marker-based fit is not run: the feature transforms are still there
    assert scene.transforms["camA/epoch1.png"].source == "features"


def test_an_image_without_a_feature_transform_is_tracked_alone(scene):
    from gcp_collimator import AcceptPolicy

    scene.transform_source = "features"
    scene.series_masters["camA"] = "camA/epoch0.png"  # no transform estimated
    report = match_points(
        scene, mode="series", transform="features", policy=AcceptPolicy(mode="auto")
    )
    assert report.count("accepted") == 12 and not report.drifts
    assert not scene.transforms  # nothing is fitted from markers in this mode
