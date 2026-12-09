import numpy as np
import pytest

from gcp_collimator.matching import (
    ROBUST_PARAMS,
    MatchParams,
    apply_homography,
    match_band,
    match_point,
)

pytest.importorskip("cv2")


def texture(size: int = 300, sigma: float = 2.0, seed: int = 0) -> np.ndarray:
    """Band-limited random texture (periodic), so Fourier shifts are exact."""
    rng = np.random.default_rng(seed)
    f = np.fft.fft2(rng.normal(size=(size, size)))
    fy, fx = np.meshgrid(np.fft.fftfreq(size), np.fft.fftfreq(size), indexing="ij")
    f *= np.exp(-2 * (np.pi * sigma) ** 2 * (fx**2 + fy**2))
    img = np.fft.ifft2(f).real
    return (255 * (img - img.min()) / np.ptp(img)).astype(np.float32)


def shifted(img: np.ndarray, sx: float, sy: float) -> np.ndarray:
    """`out(x) = img(x - s)` for a sub-pixel `s`."""
    fy, fx = np.meshgrid(
        np.fft.fftfreq(img.shape[0]), np.fft.fftfreq(img.shape[1]), indexing="ij"
    )
    ramp = np.exp(-2j * np.pi * (fx * sx + fy * sy))
    return np.fft.ifft2(np.fft.fft2(img) * ramp).real.astype(np.float32)


@pytest.fixture(scope="module")
def ref() -> np.ndarray:
    return texture()


@pytest.mark.parametrize("subpixel", ["parabola", "ecc_translation", "ecc_affine"])
def test_recovers_subpixel_shift_under_gain_and_noise(ref, subpixel):
    shift = (7.3, -4.6)
    rng = np.random.default_rng(1)
    target = 1.3 * shifted(ref, *shift) + 20 + rng.normal(0, 1.0, ref.shape)
    uv = (150.4, 140.7)
    guess = (uv[0] + 5, uv[1] - 2)  # guess off by ~2 px in x, 2 in y
    params = MatchParams(half_template=15, search_radius=12, subpixel=subpixel)
    result = match_point(ref, uv, target.astype(np.float32), guess, params)
    assert result.ok and result.score > 0.95
    tol = 0.15 if subpixel == "parabola" else 0.08
    assert np.allclose(result.uv, (uv[0] + shift[0], uv[1] + shift[1]), atol=tol)


def test_integer_shift_is_exact_without_subpixel(ref):
    target = shifted(ref, 3, 2)
    result = match_point(
        ref, (100.5, 100.5), target, (100.5, 100.5), MatchParams(subpixel="none")
    )
    assert result.uv == (103.5, 102.5)


def test_failures_are_flagged(ref):
    # Window beyond the image.
    assert "outside" in match_point(ref, (5.0, 5.0), ref, (5.0, 5.0)).flags
    # Template without texture.
    flat = np.full_like(ref, 100.0)
    assert "flat" in match_point(flat, (150.0, 150.0), ref, (150.0, 150.0)).flags
    # True position outside the search range: peak on the window border or low score.
    target = shifted(ref, 30, 0)
    result = match_point(
        ref, (150.0, 150.0), target, (150.0, 150.0), MatchParams(search_radius=10)
    )
    assert not result.ok or result.score < 0.5


def test_uniqueness_is_reported(ref):
    ok = match_point(ref, (150.0, 150.0), ref, (150.0, 150.0))
    assert ok.peak_ratio > 1.5 and ok.snr > 5


def test_rejects_color_images(ref):
    with pytest.raises(ValueError):
        match_point(np.stack([ref] * 3, -1), (50.0, 50.0), ref, (50.0, 50.0))


def test_shadow_across_the_template_lowers_score_and_keeps_position_within_1px(ref):
    shift = (4.4, 2.2)
    uv = (150.0, 150.0)
    target = shifted(ref, *shift)
    clean = match_point(ref, uv, target, uv)
    xx = np.arange(ref.shape[1])[None, :]
    shadowed = np.where(xx > uv[0] + shift[0], 0.5 * target, target)
    result = match_point(ref, uv, shadowed, uv)
    assert result.ok and result.score < clean.score - 0.1
    assert np.allclose(result.uv, (uv[0] + shift[0], uv[1] + shift[1]), atol=1.0)


def _shadow_pair(ref: np.ndarray, shift: tuple[float, float], uv: tuple[float, float]):
    """Target with a dark half-plane through the point, and the true position."""
    target = shifted(ref, *shift)
    shadow = np.where(
        np.arange(ref.shape[1])[None, :] > uv[0] + shift[0], 0.4 * target, target
    )
    return shadow, (uv[0] + shift[0], uv[1] + shift[1])


def _err(result, truth) -> float:
    return float(np.hypot(result.uv[0] - truth[0], result.uv[1] - truth[1]))


def test_orientation_correlation_ignores_a_shadow(ref):
    uv = (150.0, 150.0)
    target, truth = _shadow_pair(ref, (4.4, 2.2), uv)
    zncc = _err(match_point(ref, uv, target, uv), truth)
    oc = _err(match_point(ref, uv, target, uv, MatchParams(similarity="oc")), truth)
    assert oc < 0.15 and oc < zncc / 3


def test_auto_and_robust_presets_handle_clean_and_shadowed_pairs(ref):
    uv = (150.0, 150.0)
    clean = shifted(ref, 4.4, 2.2)
    shadow, truth = _shadow_pair(ref, (4.4, 2.2), uv)
    for params, tol in ((MatchParams(similarity="auto"), 0.15), (ROBUST_PARAMS, 0.5)):
        assert _err(match_point(ref, uv, clean, uv, params), truth) < 0.15
        assert _err(match_point(ref, uv, shadow, uv, params), truth) < tol


def test_failed_refine_stage_keeps_the_first_stage_position(ref):
    uv = (20.5, 150.5)  # too close to the border for the Wallis context window
    target = shifted(ref, 3.0, 0.0)
    params = MatchParams(
        search_radius=5,
        refine=MatchParams(search_radius=3, preprocess="wallis"),
    )
    result = match_point(ref, uv, target, uv, params)
    assert "refine_failed" in result.flags
    assert np.allclose(result.uv, (23.5, 150.5), atol=0.3)


def test_invalid_options_are_rejected():
    for kwargs in ({"similarity": "x"}, {"preprocess": "x"}):
        with pytest.raises(ValueError):
            MatchParams(**kwargs)


def test_warped_template_follows_a_rotation_and_scale(ref):
    import cv2

    uv = (150.5, 140.5)
    m = cv2.getRotationMatrix2D((uv[0] - 0.5, uv[1] - 0.5), 35.0, 1.25)  # index coords
    m[:, 2] += (6.0, -4.0)
    target = cv2.warpAffine(ref, m, ref.shape[::-1], flags=cv2.INTER_CUBIC)
    h = np.vstack([m, [0, 0, 1]])  # index -> index; as colmap coords add 0.5 each side
    shift = np.array([[1, 0, 0.5], [0, 1, 0.5], [0, 0, 1.0]])
    h = shift @ h @ np.linalg.inv(shift)
    true = apply_homography(h, uv)
    guess = (true[0] + 3, true[1] - 2)
    params = MatchParams(search_radius=8)
    plain = match_point(ref, uv, target, guess, params)
    warped = match_point(ref, uv, target, guess, params, warp=h)
    assert warped.ok and warped.score > 0.9
    assert np.allclose(warped.uv, true, atol=0.2)
    assert not plain.ok or np.hypot(*(np.array(plain.uv) - true)) > 1.0


def test_mask_leaves_out_an_occluded_part_of_the_template(ref):
    uv = (150.5, 160.5)
    target = shifted(ref, 5.0, -3.0)
    true = (uv[0] + 5.0, uv[1] - 3.0)
    target[140:181, 160:185] = 255.0  # something bright covers the right of the point
    mask = np.ones(ref.shape, bool)
    mask[:, 155:] = False  # reference pixels at the same place ignored
    params = MatchParams(search_radius=10, subpixel="none")
    plain = match_point(ref, uv, target, uv, params)
    masked = match_point(ref, uv, target, uv, params, mask=mask)
    assert masked.uv == pytest.approx(true, abs=1.0)
    assert not plain.ok or np.hypot(*(np.array(plain.uv) - true)) > 3.0


def test_band_search_finds_a_far_point_only_along_the_curve(ref):
    uv = (120.5, 150.5)
    target = shifted(ref, 61.0, 23.0)
    true = (uv[0] + 61.0, uv[1] + 23.0)
    curve = [[(x, true[1] + 0.05 * (x - true[0]) + 1.0) for x in range(10, 290, 7)]]
    found = match_band(ref, uv, target, curve, band_px=3.0)
    assert found.ok and np.allclose(found.uv, true, atol=0.2)
    assert found.peak_ratio > 1.3
    off_curve = [[(x, true[1] + 40.0) for x in range(10, 290, 7)]]  # misses the point
    assert match_band(ref, uv, target, off_curve, band_px=3.0).peak_ratio < 1.3
    assert match_band(
        ref, uv, target, [[(5000.0, 5000.0), (5100.0, 5000.0)]]
    ).flags == ("outside",)
