"""Parameters and result of a template match."""

from __future__ import annotations

from dataclasses import dataclass

SUBPIXEL_METHODS = ("none", "parabola", "ecc_translation", "ecc_affine")
SIMILARITIES = ("zncc", "oc", "auto")
PREPROCESSING = ("none", "wallis", "clahe")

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
            `ecc_translation` / `ecc_affine` (iterative alignment of the
            template on the image with a translation / affine warp, Evangelidis
            & Psarakis 2008, starting from the integer peak). On clean synthetic
            images ECC is the most precise, but with a shadow edge across the
            template it is not better than the parabola and the affine model can
            add outliers, hence `parabola` by default (docs/matching_methods.md).
            With a template mask ECC is skipped (the parabola is used).
        similarity: Measure evaluated at every integer position: `zncc`
            (zero-mean normalised cross-correlation of the intensities) or
            `oc` (orientation correlation: mean cosine of the gradient
            orientation difference, Fitch et al. 2002; insensitive to contrast
            and illumination, more sensitive to noise) or `auto` (both, keeping
            the one whose peak is more unique, i.e. has the larger peak ratio).
        preprocess: Applied to the chips before matching (8-bit grey levels
            assumed): `none`, `wallis` (local mean / standard deviation
            normalisation) or `clahe` (contrast limited adaptive histogram
            equalisation).
        refine: Optional second stage: a match with these parameters (usually a
            small `search_radius` and another `similarity` / `preprocess` /
            `subpixel`) around the position found by the first stage. If it
            fails the first-stage position is kept, flagged `refine_failed`.
            The quality values stay those of the first stage.
    """

    half_template: int = 15
    search_radius: int = 40
    subpixel: str = "parabola"
    similarity: str = "zncc"
    preprocess: str = "none"
    refine: MatchParams | None = None

    def __post_init__(self) -> None:
        """Validate the values."""
        if self.half_template < 2 or self.search_radius < 1:
            raise ValueError("half_template must be >= 2 and search_radius >= 1")
        if self.subpixel not in SUBPIXEL_METHODS:
            raise ValueError(f"subpixel must be one of {SUBPIXEL_METHODS}")
        if self.similarity not in SIMILARITIES:
            raise ValueError(f"similarity must be one of {SIMILARITIES}")
        if self.preprocess not in PREPROCESSING:
            raise ValueError(f"preprocess must be one of {PREPROCESSING}")


DEFAULT_PARAMS = MatchParams()

# Robust to shadows and contrast changes, as precise as ZNCC otherwise: locate
# with the better of ZNCC / orientation correlation, then refine on
# Wallis-normalised intensities in a 3 px window (docs/matching_methods.md, sec 7).
ROBUST_PARAMS = MatchParams(
    similarity="auto", refine=MatchParams(search_radius=3, preprocess="wallis")
)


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
            converge; the parabola estimate is returned instead),
            `refine_failed` (the second stage found no position).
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
