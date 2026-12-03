# gcp-collimator: template matching (independent feature plan)

Developed on its own branch; `PLAN.md` 3.1 only points here.

Goal: one matching engine for

1. **Series** - multi-temporal images of the same fixed camera, no orientation
   between epochs: find the point near its position in a reference epoch,
   after a small camera drift, with shadows and illumination changing.
2. **Oriented block** - one manual measurement, find the point in every other
   image that sees it, starting from the prediction, optionally warping the
   template with the local plane homography.

Not in this plan (sec. 9): sub-pixel refinement of a manual click against a
target model, and the GPU backend (torch + kornia).

Decisions taken:
- Subpackage `gcp_collimator.matching` inside the app.
- Backend: **OpenCV headless only**, optional extra `[match]`; the core install
  stays light.
- GPU (`[match-gpu]`, kornia) is kept as a possible future upgrade, not
  implemented.
- Series key: the first folder of the image name.
- Acceptance of matches is chosen by the user: manual or automatic by criteria.

## 0. What to keep from the old code

- `sandbox/icepy4d/.../templatematch.py`: ImGRAFT port (Messerli & Grinsted
  2015, GI 4:23-34), orientation correlation (OC) with pyfftw. Built for DIC
  grids: meshgrid inputs, mutates `pu/pv`, centroid sub-pixel (biased), pyfftw
  + matplotlib dependencies. **Deprecated.** Keep: OC as the
  illumination-robust method, the SNR = peak / mean|C| quality index.
- `sandbox/pylamma`: LAMMA DIC (Dematteis & Giordan 2021, Remote Sens.
  13(2):327). ZNCC as a pure-Python double loop (slow), multiscale adaptive
  search for dense fields. **Deprecated for this use.** Its sub-pixel step,
  bicubic oversampling of the correlation surface (Debella-Gilo & Kaab 2011,
  RSE 115(1):130-142), was re-implemented and measured: worse than a plain
  parabola here (sec. 2), so not kept. Keep: the check of a vector against its
  neighbours (here: against the consensus drift of the epoch).

## 1. Layout and dependencies

`gcp_collimator.matching` is a pure library: arrays and pixel coordinates in,
results out. It imports neither Flask, `Project` nor `Orientation`, so it can
become its own package later without changes. The glue module
(`gcp_collimator/refine.py`) reads chips, builds guesses from predictions /
series, applies the acceptance policy and writes the project.

Dependencies: core install unchanged (Flask, NumPy, Pillow); extra
`[match]` = `opencv-python-headless` (abi3 wheels, so every Python the app
supports). `cv2` is imported lazily; without it the match endpoints and the
Python API answer "install gcp-collimator[match]", as for pycolmap.

What OpenCV provides:
- `matchTemplate`: ZNCC (`TM_CCOEFF_NORMED`) with masks.
- `warpPerspective`, CLAHE, `findHomography` / `estimateAffinePartial2D`
  (RANSAC) for the epoch drift.
- `findTransformECC` (Evangelidis & Psarakis 2008, IEEE TPAMI 30(10)):
  iterative area-based alignment maximising the correlation coefficient with
  a translation / affine / homography warp. It is the sub-pixel refinement
  step with an affine model, and absorbs residual shape change after the warp
  of sec. 4. The criterion is zero-mean and normalised, hence invariant to
  gain/offset; its behaviour with shadow edges is to be tested.

A chip match costs well under a millisecond on CPU (template 31-61 px, search
up to ~200 px), which is why no GPU is needed for point-by-point work.

Orientation correlation needs complex arrays, so it is plain NumPy FFT code
(no extra dependency).

No backend abstraction: the engine calls `cv2` directly through a small
`_cv2()` helper that raises the friendly error. If a GPU backend is added
later (sec. 9), the `cv2` calls are few enough to move behind an interface
then.

## 2. Engine (`matching/`)

```
matching/
  core.py      match_chip(template, search, params) -> MatchResult
  methods.py   ZNCC, orientation correlation, preprocessing (CLAHE, Wallis)
  subpixel.py  parabola 3x3, ECC refinement
  warp.py      plane homography from point correspondences (DLT)
  params.py    MatchParams, presets SERIES / BLOCK, AcceptPolicy
```

`MatchParams` (dataclass): method, half_template, search_radius, preprocess,
subpixel (`none | parabola | ecc`), warp, mask.
`MatchResult`: uv, score, peak_ratio, snr, flags (border peak, no
convergence).

Methods:
- **ZNCC** (Lewis 1995): invariant to `I' = aI + b` over the whole template,
  not to a shadow edge crossing it.
- **Orientation correlation** (Fitch et al. 2002, BMVC; glaciers: Heid & Kaab
  2012, RSE 118:339-355): correlation of unit gradient orientations
  `(gx + i gy)/|g|`, much less sensitive to shadows and illumination. Default
  for series.
- Preprocessing before ZNCC: none, CLAHE, Wallis.
- Optional mask (sky, snow, the moving glacier).

Sub-pixel methods are compared by two scripts: `scripts/synth_matching.py`
generates a deterministic synthetic dataset (4 scenes x 10 conditions with
displacements up to 50 px, guess errors up to 25 px, rotations up to 60 degrees,
noise, low contrast, haze, blur, shadows, affine / perspective warps; degradations
after the augmentations of Blanch et al., AI_GCP) and `scripts/eval_matching.py`
evaluates any dataset of the same format (real pairs with manual measurements
too). Errors above 1 px are *inaccurate*, above 5 px (option) or no match are
*outliers*; robust statistics (median, NMAD, inlier RMSE, ...) and box plots are
in the report. Details and results: `docs/matching_methods.md`, section 7.
Summary:

- `parabola` is the default: robust, about 0.2 ms. Cubic oversampling (pylamma)
  was measured on an earlier dataset and **dropped** (worse than the parabola).
- Whether the point is found (outliers) is decided by the integer ZNCC peak and is
  the same for all three sub-pixel methods; they differ only in the precision of
  the successful matches: ECC translation slightly better on clean images
  (inlier NMAD 0.016 vs 0.024 px), worse under shadows; ECC **affine** 7x more
  precise when the target is rotated / scaled (0.029 vs 0.216 px).
- Outliers: 8-18 % under extreme noise / low contrast / haze, 37 % under shadows,
  44 % under large geometric change, 44 % (`hard`) and 84 % (`extreme`) in the
  combined conditions: the benchmark for the more robust methods to come.

Quality: peak score; peak ratio (first / second peak outside the main lobe);
SNR (ImGRAFT); peak on the window border = failure.

## 3. Series (fixed camera, multi-temporal)

Series key: **the first folder of the image name** (`p2/...`, `p3/...` on
Belvedere; `scan_images` already returns relative paths). Images at the top
level form no series. Order within a series: by name (timestamps in the
names). A regex or EXIF time can be added later if a dataset needs it.

Reference per point and series: the earliest *manual* measurement, or one
pinned by the user.

Two stages with consensus, per target epoch:
1. Match every point measured in the reference, large radius (default 60 px),
   OC.
2. Robust drift of the epoch from the good matches: median translation with
   1 point, similarity with >= 2, homography with >= 4 (RANSAC with many
   points). A pure rotation of a fixed camera maps the image by the conjugate
   rotation `H = K R K^-1` at any depth (Hartley & Zisserman 2nd ed., ch. 8;
   section to cite exactly). A small translation `t` adds parallax `f t / Z`
   (f = 4000 px, t = 1 cm, Z = 20 m -> 2 px), so the drift is a guess and each
   point keeps a local search.
3. Re-match each point from the drift prediction, small radius (~8 px).
   Distance from the consensus is a rejection criterion (shadow mismatch).

**Template bank**: when several epochs are accepted, match with the templates
of all of them (or the nearest in time) and keep the best score (snow / no
snow, shadows at another time of day).

The drift alone also gives a **prediction source `series`** in
`predict_point`, so the UI shows predictions on non-oriented series even
before matching.

Belvedere has both: p2 and p3 are series across epochs, and each epoch is a
stereo pair with its own reconstruction. A project holds one reconstruction,
so the oriented mode covers one epoch and the series mode the others.

## 4. Oriented block

Guess: the existing prediction (`triangulated` > `world` > `depth`). Search
radius from the source: small (~10 px) when triangulated, larger with one
measurement only, where the match must also lie within a tolerance of the
epipolar curve.

Warping (`warp: none | homography`), only through the `Orientation` protocol,
so lens distortion is handled locally and any backend (COLMAP, later Metashape)
works:
1. 3D point X: triangulated, or the ray at `depth_hint`.
2. Local plane through X with normal n: `vertical` (world up; for a
   non-georeferenced aerial block, minus the mean optical axis), `facing`
   (towards the reference camera) or `bisector`.
3. A 5x5 grid of plane points over the template footprint, projected into the
   reference and target images -> homography by DLT; without distortion it is
   the plane-induced `H = K'(R - t n^T / d) K^-1` (H&Z 2nd ed., sec. 13.1).
4. Resample the reference chip into target geometry, ZNCC, ECC refinement.

Verification: re-triangulate with all matches, drop the largest residual over
k px and repeat; optional forward-backward check (match back into the
reference, within 0.5 px).

## 5. Acceptance policy and data model

Matched observations carry their provenance:
`Point.meta: dict[image, ObsMeta]` with `source: manual | matched`,
`status: pending | accepted | rejected`, `score`, `ref_image`, and the
quality values. Optional JSON key, written only when present: old files load
unchanged. `rejected` is kept so that propagation does not propose the same
match again (a new manual measurement overrides it).

Only `accepted` (and manual) observations enter triangulation, statistics and
exports; pending ones are drawn in another colour.

```python
@dataclass
class AcceptPolicy:
    mode: str = "manual"            # "manual" | "auto"
    min_score: float = 0.7
    min_peak_ratio: float = 1.2
    max_consensus_px: float = 3.0   # series: distance from the drift model
    max_reproj_px: float = 2.0      # block: residual after re-triangulation
    max_epipolar_px: float = 3.0    # block, one measurement only
    on_fail: str = "pending"        # auto mode: "pending" | "reject"
```

- `manual`: every match is `pending`; the review list (sorted by score; Space
  accept, Esc reject, N next) decides. The criteria still flag the doubtful
  ones in the list.
- `auto`: matches passing every criterion are `accepted`; the others become
  `pending` (so they can be reviewed later in the app) or `rejected`.
- The policy is saved in the project (key `matching`) and can be overridden per
  call. Defaults: `manual` in the app; the Python API takes the policy as an
  argument with `auto` as default, for headless use.

The thresholds above are initial values and **too strict on their own**: on the
synthetic dataset they flag every outlier but reject 24-100 % of the good matches
(24 % `easy`, 92 % `noisy`), and under shadows the score is inverted (AUC 0.22).
The peak ratio discriminates best (AUC 0.93-0.98 for noise, low contrast, haze,
perspective, shadow) but not for large geometric change (0.79). The policy needs
the consistency criteria (drift consensus, epipolar / re-triangulation residual,
forward-backward) as primary rules, with thresholds calibrated on data like this
and on Belvedere / enrich (`docs/matching_methods.md`, section 7).

## 6. API, UI, CLI

- Python API (`api.py`):
  `match_points(project, labels=None, mode="series" | "block",
  params=None, policy=AcceptPolicy(mode="auto"), orientation=None)
  -> MatchReport` (per point-image: result, status, reason of rejection),
  working on the project in place.
- `POST /api/match` `{labels, mode, image?, params?, policy?}`: one image (key
  `R` on the current image) or all (button "Propagate" on the selected
  points). Synchronous: ms per point-image; a job with progress (as 3.9) only
  if large blocks need it.
- `POST /api/match/review` `{label, image, status}` for accept / reject.
- Parameter panel: preset, method, sizes, policy.
- CLI `gcp-collimator match PROJECT --mode series|block [--labels ...]
  [--policy auto|manual] [--min-score ...]`.

## 7. Tests

- Synthetic: chip shifted by a known sub-pixel amount (Fourier shift), with
  gain / offset / a shadow mask: error < 0.1 px (parabola) and lower with ECC;
  OC succeeds with the shadow where ZNCC fails.
- Warp: synthetic reconstruction (existing test helpers) seeing a textured
  plane from two oblique views; within 0.2 px with warping, lower score or
  failure without.
- Policy: auto accepts / leaves pending as specified; rejected are not
  proposed again; old JSON without `meta` loads.
- Without `cv2` installed the core tests still pass and the match API reports
  the missing extra (matching tests skipped via `importorskip`).
- Real data (manual, not in CI): Belvedere p2 16/10 -> 24/10 (known ~10 px
  drift), enrich aerial demo against the manual measurements.

## 8. Phases

1. Engine: ZNCC, sub-pixel (parabola, ECC), quality; `ObsMeta`,
   policy, review; `R` and the Python API (block without warping).
2. Series: folder key, reference, drift consensus, `series` predictions,
   propagate; evaluated on Belvedere.
3. Illumination: OC, CLAHE / Wallis, masks, template bank. **Partly done**
   (branch `templatematch`): orientation correlation, Wallis, CLAHE, the `auto`
   selector, the `refine` second stage and `ROBUST_PARAMS`, evaluated on the
   synthetic dataset (`docs/matching_methods.md`, sec. 3, 5.4, 7): shadow outliers
   37.5 -> 2.5 %, mean outlier rate over the conditions 27.0 -> 21.1 %. Masks and
   the template bank are still to do.
4. Block: warping, epipolar band, re-triangulation check; evaluated on enrich.

## 9. Future (not implemented now)

**GPU backend, extra `[match-gpu]` (torch + kornia).** Worth it only for
thousands of point-image pairs (large blocks, long series) or for learned
matchers. Notes from the survey:
- Kornia has no template-matching function (none found in its docs; not
  confirmed exhaustively). Batched ZNCC on torch is ~40 lines (FFT correlation
  + integral-image normalisation, Lewis 1995); small repos exist
  (FastCrossCorr-PyTorch, pytorch-cross-correlation), but writing our own is
  preferable to depending on them.
- Kornia adds `warp_perspective`, CLAHE (`kornia.enhance`) and learned
  matchers (LoFTR, LightGlue in `kornia.feature`) for viewpoint changes that
  template matching cannot handle.
- Cost: torch ~200 MB CPU-only, ~2+ GB with CUDA; wheel support for the app's
  Python versions to be checked.
- Then: introduce a `Backend` interface (`correlate`, `warp`, `equalize`,
  `refine`) over the existing `cv2` calls and select it with
  `backend="auto" | "opencv" | "torch"`.

**Sub-pixel refinement of a click.** A single click has no second image as
reference, so it matches a model of the target: synthetic template
(checkerboard, circle, cross) with ECC / LSM (Gruen 1985, S. Afr. J.
Photogramm. 14(3):175-187; LSM also gives a precision `sigma0^2 (A^T A)^-1`
for the per-point accuracy of 3.7), saddle point (`cornerSubPix`, Forstner &
Gulch 1987) for checkerboards, ellipse fit for circles. It reuses `core` and
`subpixel`; new: `targets.py`, a target type per project or point, and a front
end (key + preview of the fitted model).
