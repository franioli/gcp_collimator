# gcp-collimator: template matching (independent feature plan)

Developed on its own branch; [ROADMAP.md](../ROADMAP.md) only points here.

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

**Implemented** (`series.py`, `refine.py`; `match_points(mode="series")`, CLI
`--mode series`, server `mode`). Reference per point and series: the earliest
*manual* measurement, or one pinned with `references=`. Differences from the text
below: the drift model needs redundancy to be checked, so it is a median
translation for 1-2 point pairs, a similarity from 3 and a homography from 6; a
more complex model replaces the simpler one only if it agrees with more pairs or
with a clearly smaller residual (rms below 0.8) and, for the similarity, a
plausible scale (within 10 %) and rotation (within 10 degrees); points measured by
hand in both images count as exact drift samples; the drift is stored in
`Project.drift` (JSON key `drift`, by target then reference image) and is what
feeds the `series` prediction; the policy has `max_consensus_px` (3 px, also the
RANSAC tolerance) and `min_drift_points` (1).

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

Matches are stored apart from the measurements (implemented, `project.py`):
`Point.matches: dict[image, Match]`, with the position, `status: pending |
accepted | rejected`, `score`, `peak_ratio`, `snr`, `reference` image, `method`,
`flags` and the `reason` it was not accepted automatically. `observations` keeps
only the manual and the accepted measurements (an accepted match is in both), so
triangulation, statistics and every export ignore pending and rejected matches
without any change. Optional JSON key `matches`, written only when present: old
files load unchanged. `rejected` is kept so that matching again does not propose
the same match (`retry_rejected=True` does); a manual measurement or its deletion
removes the match of that image. (This replaces the earlier idea of a `meta` dict
next to the observations.)

```python
@dataclass
class AcceptPolicy:  # implemented in refine.py
    mode: str = "manual"  # "manual" | "auto"
    min_peak_ratio: float = 1.3  # calibrated on the synthetic dataset, see below
    min_score: float = 0.0  # off: inverted under shadows
    max_pred_px: float = 5.0  # distance from the triangulated / world prediction
    max_epipolar_px: float = 5.0  # distance from the epipolar curve (one measurement)
    on_fail: str = "pending"  # auto mode: "pending" | "rejected"
    # to come: re-triangulation residual (max_consensus_px, max_back_px: in refine.py)
```

- `manual`: every match is `pending`; the review list (sorted by score; Space
  accept, Esc reject, N next) decides. The criteria still flag the doubtful
  ones in the list.
- `auto`: matches passing every criterion are `accepted`; the others become
  `pending` (so they can be reviewed later in the app) or `rejected`.
- The policy is saved in the project (key `matching`) and can be overridden per
  call. Defaults: `manual` in the app; the Python API takes the policy as an
  argument with `auto` as default, for headless use.

Calibration of `min_peak_ratio` on the synthetic dataset (`robust` method, 1600
pairs, outlier = error above 5 px): a threshold of 1.2 flags 83 % of the outliers
and sends 14 % of the good matches to review, leaving 4.9 outliers per 100 accepted
matches; 1.3 flags 95 %, sends 24 % to review and leaves 1.6 per 100 (the default:
a wrong control point costs more than a review); 1.5 flags 99 % and sends 38 %.
The absolute score is off by default because it falls with noise even for good
matches (the initial 0.7 rejected 24-100 % of them) and is inverted under shadows
(AUC 0.22). The peak ratio does not detect all geometric failures (AUC 0.79), so
the consistency criteria (distance from the prediction or the epipolar curve now;
drift consensus for series and the re-triangulation residual later) are primary
rules. All thresholds are uncalibrated on real images
(`docs/matching_methods.md`, section 7).

## 6. API, UI, CLI

Status: the Python API (`match_points`, block mode), the `POST /api/match` and
`POST /api/match/review` endpoints and the `gcp-collimator match` command are
implemented and tested (`tests/test_refine.py`); the **UI** (key `R`, review list,
parameter panel) is not.

- Python API (`api.py`):
  `match_points(project, labels=None, mode="series" | "block",
  params=None, policy=AcceptPolicy(mode="auto"), orientation=None)
  -> MatchReport` (per point-image: result, status, reason of rejection),
  working on the project in place.
- `POST /api/match` `{labels, mode, image?, params?, policy?}`: one image (key
  `R` on the current image) or all (button "Propagate" on the selected
  points). Synchronous: ms per point-image; a job with progress (as the bundle adjustment in `PLAN_ADJUSTMENT.md`) only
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

1. Engine: ZNCC, sub-pixel (parabola, ECC), quality; `Match` model, policy,
   review; `R` and the Python API (block without warping). **Done except the UI**
   (`R` key, review list); the engine, `Match`, `AcceptPolicy`, `match_points`,
   the server endpoints and the `match` command are in. Real-data check
   (Belvedere 16/10 stereo pair, one of the two manual measurements hidden, 14
   attempts): the point was never found (errors 2 to 2600 px; the guess from the
   median depth of the tie points was already 20-2600 px off, the views are 10 m
   apart and the peak ratios were 1.0-1.27), and none would have been accepted
   automatically. A single measurement with a wide baseline needs the epipolar
   search and the template warp (phase 4); the fixed-camera series (phase 2) is
   the case the engine is built for.
2. Series: folder key, reference, drift consensus, `series` predictions,
   propagate; evaluated on Belvedere. **Done except the UI** (and the template
   bank of phase 3). Real data, Belvedere 16/10 -> 24/10, the 7-8 points measured
   at 16/10 per camera, no ground truth for 24/10: p2 drift 8-16 px varying across
   the image, homography from 7 of 7 points, rms 0.26 px; p3 drift 1.5-4 px,
   similarity from 8 of 8, rms 0.54 px; all 15 matches have peak ratio 1.6-5.3 and
   agree with the drift, so `auto` would accept them all. By eye (side-by-side
   crops) 13 of 15 show the same structure under the position; the two
   doubtful ones are point 16 in both cameras, on nearly featureless gravel with
   different light (scores 0.42 and 0.47). Sub-pixel accuracy cannot be judged by
   eye: it needs manual measurements at 24/10.
3. Illumination: OC, CLAHE / Wallis, masks, template bank. **Partly done**
   (branch `templatematch`): orientation correlation, Wallis, CLAHE, the `auto`
   selector, the `refine` second stage and `ROBUST_PARAMS`, evaluated on the
   synthetic dataset (`docs/matching_methods.md`, sec. 3, 5.4, 7): shadow outliers
   37.5 -> 2.5 %, mean outlier rate over the conditions 27.0 -> 21.1 %. Masks and
   the template bank are still to do.
4. Block: warping, epipolar band, back check; evaluated on enrich and Belvedere.
   **Done** (`block.py`, `matching.match_band`, `matching.warp`): with a single
   measurement the point is searched along the epipolar curve (band of `band_px`,
   correlation computed per piece of the curve, best peak over the band, peak ratio
   against the best peak elsewhere), the template is warped with the homography of a
   local plane (`warp = facing | bisector | vertical`; one warp per depth interval of
   the curve, then a second pass with the plane through the point the two rays now
   intersect in), and `AcceptPolicy.max_back_px` adds the forward-backward check.
   Re-triangulation with all matches is not done. Real data
   (`scripts/eval_block_real.py`, one measurement kept, the others hidden and
   compared with the manual clicks):
   - enrich nadir-2 (39 aerial images, nearly pure translation; world coordinates
     ignored, so one click means the depth guess + band, two or more the
     triangulated prediction; `eval_out/enrich_block_refs`, band 8 px): within 5 px
     with 1 / 2 / 3 clicks kept: 76 / 83 / 80 % without warp, 90 / 96 / 95 % with
     `vertical`; median error 0.06-0.08 px; wrong accepted: 0 except 1 with a single
     click (the true point on the image edge, a wrong peak along the curve with
     ratio 1.58; `max_back_px=1` does not catch it). An easy case: it shows the
     machinery works, not its limits. (Earlier figures for this project, 74 vs
     86-89 %, came from the georeferenced world coordinates used as prediction
     instead of the band search; the script now ignores them unless `--use-world`.)
   - Belvedere 16/10 stereo pair (7 points, two different cameras 10 m apart): **fails**,
     0-2 of 7 within 5 px for every warp, band (4-45 px), template (31-101 px) and
     direction tried; with narrow bands or large templates some wrong matches pass
     the automatic policy (1-3 of 7). Causes measured: the true point is up to 41 px
     from the epipolar curve of the reference click (orientation / click error, so
     `band_px` must be 15+), and even with the exact depth the score at the true
     position is 0.0-0.2 for 4 of 7 points (different viewpoint and sensor, rock
     texture), 0.4-0.9 for the others, which are then lost among the thousands of
     candidate positions of a long curve. Single-click wide-baseline matching needs
     more than a template (several measurements, or a feature matcher: section 9).
   Synthetic oblique views (70 degrees apart, `tests/test_block.py`): the unwarped
   template misses by hundreds of px; with the right plane (`vertical`, world up) the
   error is 0.01-0.05 px; a wrong plane assumption fails as the unwarped one does.
   **`border`** was investigated on the synthetic dataset: 3 % of the pairs, and the
   true point is well inside the window (median guess error 6 px, radius 40); taking
   the best interior peak instead recovers 1 of 48. It is a spurious peak on the
   edge of an unmatchable case, not a window too small, so it stays a failure.
   Masks (`masks_dir`, template mask, parabola only: OpenCV's ECC mask did not fit)
   and the series template bank (`bank`, best score) are implemented; progress and
   cancel (`progress`, `cancel`, `/api/match/cancel`, Ctrl-C in the CLI) as well.
   The review UI, the options panel (method, policy, warp, band, bank, back check,
   masks folder), progress and the cancel button are in the app.

### Status and what is still to do (state of 2026-12-14)

**Done, in the app, on the command line and in Python, tested (94 tests) and
documented (`docs/matching_guide.md`):** series and block engines, epipolar band
search, template warp, masks, template bank, back check, acceptance policy, review
UI (`R`, `Y` / `X`, `]` / `[`, review list), options panel (method, policy, warp,
band, bank, back check, masks folder), progress and cancel, `--masks` / `--bank` /
`--band-px` / `--max-back-px` documented. The static demo has no matching.

**Still to do** (all of it can be done after the first merge to `main`; nothing here
breaks what is merged):

| # | What | Kind | Notes |
|---|---|---|---|
| 1 | **Check the options panel in a real browser** | check | Written and covered by a server test (`test_server_matching_options_and_progress`), but never clicked through: layout, the progress line, Cancel during a long series run, the options reaching `/api/match`. Add a browser test if one is wanted. |
| 2 | **Choose the plane per point** | feature | `warp` is global; a wrong plane fails like no warp. Per-point choice in the UI, or try several planes and keep the best peak. |
| 3 | **Re-triangulation with all matches** | feature | `AcceptPolicy` residual check: after matching in several images, triangulate and reject the matches that disagree. Also the series `max_consensus_px` refinements of section 5. |
| 4 | **Wide-baseline single click** | open problem | Belvedere stereo pair: 0-2 of 7 within 5 px for every warp, band and template size. Needs several measurements or a feature matcher (section 9). Decide whether to attempt it or to document it as a limit (the guide already does). |
| 5 | **Validation on real data** | measurement | `bank` and masks were only tested on synthetic data; `max_back_px` has no calibrated default (off); `max_epipolar_px` and the 1.3 peak ratio are initial values from synthetic images; sub-pixel accuracy needs manual measurements at a second epoch as ground truth. Real data so far: one aerial block (enrich nadir 2) and one stereo pair. |
| 6 | **"not found (border)"** | investigate | Belvedere p2 series: 9-14 of 248 images give no match (3 % of synthetic pairs). Synthetic study says a spurious peak on an unmatchable case, not a small window; not yet checked on the real series. |
| 7 | **Review aid** | idea | Show the template and the match crops side by side in the review list. |
| 8 | **Long-run job model** | later | Progress is a poll of `/api/match/progress` and Cancel a flag; a proper job model shared with the bundle adjustment (`PLAN_ADJUSTMENT.md`) is not built. |
| 9 | **Docs: API section** | docs | `docs/matching_guide.md` section 7 (Python API, HTTP endpoints) is still a placeholder. |

**Known limits, not planned to change:** the masks folder is a path on the machine
running the app (no upload from the browser); `border` failures stay failures.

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
for the per-point accuracy in `PLAN_ACCURACY.md`), saddle point (`cornerSubPix`, Forstner &
Gulch 1987) for checkerboards, ellipse fit for circles. It reuses `core` and
`subpixel`; new: `targets.py`, a target type per project or point, and a front
end (key + preview of the fitted model).
