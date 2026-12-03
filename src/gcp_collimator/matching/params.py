"""Parameters and result of a template match."""

from __future__ import annotations

from dataclasses import dataclass

SUBPIXEL_METHODS = ("none", "parabola", "ecc")
ECC_MOTIONS = ("translation", "affine")

# Flags that make a match unusable (no offset is returned).
FATAL_FLAGS = frozenset({"outside", "flat", "border"})


@dataclass(frozen=True)
class MatchParams:
    """How to match a template.

    Attributes:
        half_template: Template half size [px]; the template is
            `2 * half_template + 1` pixels wide.
        search_radius: Search half range [px] around the guess.
        subpixel: Refinement of the integer correlation peak: `none`;
            `parabola` (3x3 fit per axis, fast, biased towards integers);
            `ecc` (iterative alignment of the template on the image,
            Evangelidis & Psarakis 2008, starting from the integer peak).
            Synthetic textures (gain, noise): rms error 0.03-0.04 px for
            `ecc`, 0.04-0.09 px for `parabola`, 0.4 px for `none`. With a
            shadow edge across the template `ecc` is not better (affine: ~10%
            of the matches off by > 1 px at a good score), hence `parabola`
            by default.
        ecc_motion: Warp model of the `ecc` refinement.
    """

    half_template: int = 15
    search_radius: int = 40
    subpixel: str = "parabola"
    ecc_motion: str = "translation"

    def __post_init__(self) -> None:
        """Validate the values."""
        if self.half_template < 2 or self.search_radius < 1:
            raise ValueError("half_template must be >= 2 and search_radius >= 1")
        if self.subpixel not in SUBPIXEL_METHODS:
            raise ValueError(f"subpixel must be one of {SUBPIXEL_METHODS}")
        if self.ecc_motion not in ECC_MOTIONS:
            raise ValueError(f"ecc_motion must be one of {ECC_MOTIONS}")


DEFAULT_PARAMS = MatchParams()


@dataclass(frozen=True)
class MatchResult:
    """Outcome of one match.

    Attributes:
        uv: Matched point in the target image, COLMAP pixel convention (pixel
            centres at +0.5); `None` when the match failed or when the result
            comes from `match_chip`, which knows no image coordinates.
        offset: Matched position relative to the centre of the search window
            [px] (x, y); `None` when the match failed.
        score: Zero-mean normalised cross-correlation at the peak, in [-1, 1].
        peak_ratio: Peak over the highest value outside the peak's
            neighbourhood (`inf` if that one is not positive): how unique the
            match is.
        snr: Peak over the mean absolute value of the surface (ImGRAFT).
        flags: `outside` (window beyond the image), `flat` (no texture),
            `border` (peak on the edge of the search window: the true peak may
            lie outside it), `ecc_failed` (the ECC refinement did not
            converge; the parabola estimate is returned instead).
    """

    uv: tuple[float, float] | None = None
    offset: tuple[float, float] | None = None
    score: float = float("nan")
    peak_ratio: float = float("nan")
    snr: float = float("nan")
    flags: tuple[str, ...] = ()

    @property
    def ok(self) -> bool:
        """Whether a position was found."""
        return self.offset is not None
