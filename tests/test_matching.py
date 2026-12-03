import numpy as np
import pytest

from gcp_collimator.matching import MatchParams, match_point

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


@pytest.mark.parametrize("subpixel", ["parabola", "ecc"])
def test_recovers_subpixel_shift_under_gain_and_noise(ref, subpixel):
    shift = (7.3, -4.6)
    rng = np.random.default_rng(1)
    target = 1.3 * shifted(ref, *shift) + 20 + rng.normal(0, 1.0, ref.shape)
    uv = (150.4, 140.7)
    guess = (uv[0] + 5, uv[1] - 2)  # guess off by ~2 px in x, 2 in y
    params = MatchParams(half_template=15, search_radius=12, subpixel=subpixel)
    result = match_point(ref, uv, target.astype(np.float32), guess, params)
    assert result.ok and result.score > 0.95
    tol = {"parabola": 0.15, "ecc": 0.08}[subpixel]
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
