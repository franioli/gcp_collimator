# Context: the image coregistration model ("drift") in gcp-collimator

Handoff note for a new conversation, written on 2026-12-17. It covers one thread of work:
the **model fitted to the motion between images of a series** (translation / similarity /
homography), what it is for, how it is chosen, where it lives in the code, what was built, and
what is still open. Everything below was checked in the code or in the running app unless it is
marked *unverified*.

## 1. The project and where things are

- **gcp-collimator**: a browser tool (Flask server + one-page JS app) to measure markers (GCPs)
  in images, with template matching to track them across images. Repo:
  `/home/francesco/dev/gcp_collimator` (Python, `uv`; tests `uv run pytest -q`, lint
  `uv run ruff check src tests`, format `uv run ruff format src tests`; 116 tests pass).
- It is used from `/home/francesco/data/polimi/belvedere/cameras/stereosfm` with
  `gcp-collimator data/images --project data/belvedere.json` (the command is a `uv tool`
  install, **editable** since 2026-12-16, so it follows the repo). The user runs the server on
  **port 8765**; do not stop it. Test on another port (e.g. 8792).
- The data: glacier (Belvedere) fixed cameras. Series `p2` and `p3` (first folder of the image
  name is the series). Three markers: D63, D66, D68. Masters: `p2/p2_2026-10-24_115932.jpg`,
  `p3/p3_2026-10-16_130000.jpg`. World coordinates are UTM, project CRS EPSG:7791. D66 is
  measured only in p2. No reconstruction (images not oriented), so "block mode" does not apply.
- Key files: `src/gcp_collimator/series.py` (the fit), `project.py` (`Drift`, `Project`,
  `DRIFT_MODELS`), `refine.py` (matching), `server.py` (API), `predict.py` (predictions),
  `cli.py`, `static/app.js` + `static/index.html` + `static/style.css` (UI), docs in
  `docs/matching_guide.md` and `docs/usage.md`.

## 2. What the model is

A fixed camera still moves a little between epochs (wind, ground, temperature), so a marker is
at a different pixel in each image. The **coregistration model** (internally "drift") is a 3x3
matrix that maps pixels of the *reference* image to pixels of the *target* image (COLMAP pixel
convention: pixel centres at +0.5). It is fitted to the markers measured in both images.

`Drift` (in `project.py`): `kind` (`translation` | `similarity` | `homography`), `matrix` (9
floats, row-major, reference -> target), `n` (marker pairs used), `n_inliers` (pairs within the
tolerance, 3 px, `AcceptPolicy.max_consensus_px`), `rms_px` (RMS of the **inliers only**; NaN
when none agrees, sent as `null` in JSON).

Models (OpenCV): translation = median shift; similarity = `estimateAffinePartial2D` (shift,
rotation, one uniform scale, RANSAC); homography = `findHomography` (RANSAC). A homography is
exact for a pure camera rotation or a flat scene; a camera shift adds parallax that one model
cannot describe (Hartley & Zisserman ch. 8 is cited in a docstring, *section not checked*).

## 3. How the model is chosen

`series.fit_drift(pairs, tol=3.0, model="auto")`, `model` in `project.DRIFT_MODELS =
("auto", "translation", "similarity", "homography")`.

- **auto** (default): translation for 1-2 pairs, similarity from 3, homography from 6 (the extra
  pairs give redundancy to check the fit). A richer model replaces the simpler one only if it has
  more inliers, or as many with RMS <= 0.8 of the simpler one; the similarity is also refused if
  the scale changes by more than 10 % or the rotation exceeds 10 degrees (not plausible for a
  fixed camera).
- **A chosen model**: translation from 1 pair, similarity from 2, homography from 4, **without**
  the plausibility limits. With fewer pairs than needed the next simpler model is used and
  `Drift.kind` says which. Not enough inliers for a homography falls back to a similarity, then a
  translation. With 3 markers a homography can never be fitted.
- `safe_fit_drift(pairs, model)`: falls back to translation if OpenCV is missing.
- `refit_drifts(project)`: fits every *stored* drift again from the current markers (used when the
  model changes); drops a drift no marker supports.

The user chooses it: **Settings -> Matching -> "Series projects" group -> "Image coregistration
model"** (`#match-model`; the group is grayed out in non-series projects). The help text next to
it has three paragraphs: what it is, what it is used for, the choices. It is saved in the project
file as `"drift_model"` (written only when not `auto`), exposed as `drift_model` in `/api/state`,
set with `POST /api/project/drift-model {"model": ...}` (validates, refits stored drifts, saves),
and with the CLI option `--drift-model`.

## 4. Where the model is used

1. **Matching** (`refine._match_series`): per target image, the points are matched in a wide
   window, the drift is fitted (`fit_drift(pairs, policy.max_consensus_px, project.drift_model)`)
   from those matches plus markers already measured in both images, then each point is matched
   again in a small window (default 8 px) around the position the drift predicts, which must agree
   within 3 px. The drift is stored in `Project.drift[target][reference]` (saved in the project
   JSON under `"drift"`).
2. **Predictions**: `predict.predict_point` uses the stored drift as the `series` prediction source
   for images where a point is not measured.
3. **Epochs table / difference view** (live, not stored): `Session.series_detail(key)` in
   `server.py` computes, for every image of a series, the drift from the **current** markers
   (`_drift_from` -> `safe_fit_drift`), against `reference` = the master, or else the first image
   with a marker. Returned per image as `drift {kind, matrix, rms_px, n, n_inliers}`, with `score`,
   `ratio` and the series `reference`.
4. **Difference view** (key **D** in the viewer, `differenceCanvas` / `refreshDifference` in
   `app.js`): warps the master onto the image with the inverse of that matrix, at <= 2000 px, and
   shows red where the image is brighter, blue where darker (each image normalised by its own
   brightness).

## 5. The Epochs table columns (Series tab)

Image, Markers, Pend., Score, Ratio (lowest match score / peak ratio of the tracked points in that
image; empty for plain measurements), then:

- **Pt dx, Pt dy**: displacement of the **selected point** from the reference image (mean if
  several are selected). `pointShift` in `app.js`.
- **Mean dx, Mean dy, Mean shift, Spread**: displacement of **all markers** measured in both
  images; Spread = RMS of the individual displacements about their mean. Model-free. `markerStats`.
- **Model, Model dx, Model dy, Pts, RMS**: the fitted model. **Model dx/dy are the shift of the
  image centre under the model** (`driftShift`), *not* a marker displacement: for a translation it
  is the shift of every pixel, for a similarity or homography it depends on where in the image you
  look. They do not change with the point selection. Pts = inliers / pairs used.

Interpretation traps found in this conversation: with a minimal set (e.g. a similarity from 2
inliers) the RMS is 0.00 and says nothing about quality; a similarity from 3 markers is only
trustworthy near the markers (it extrapolates elsewhere); different rows may use different models,
so their Model dx/dy are not strictly comparable. An example from the user's p2 series: a row
"similarity, 2/3 points" means one of three markers disagrees by more than 3 px, which the Spread
column also reveals.

## 6. What was done in this thread (uncommitted)

All of section 3 and 4 as described, plus tests in `tests/test_series.py` (chosen models and
fallbacks, saving in the project, refit via the endpoint, matching with a chosen model) and docs
(`docs/matching_guide.md` section "The coregistration model", the options table, `docs/usage.md`).
Checked in headless Chrome on scratch projects: choosing the model changes the Model column
(auto -> translation with 2 markers; similarity when chosen; homography falls back to similarity
with 2 markers) and the choice persists in the project file. **Not run on a real Belvedere
matching with a forced model.**

The 12 modified files are **not committed** (`git status`): `docs/matching_guide.md`,
`docs/usage.md`, `cli.py`, `project.py`, `refine.py`, `series.py`, `server.py`,
`static/app.js`, `static/index.html`, `tests/test_refine.py`, `tests/test_series.py`,
`tests/test_server.py`. The user's running server (port 8765) needs a restart to pick them up.

## 7. Open idea (not built): export the per-image transforms

The user wants to be able to **export the transformation matrix of each image** so that points of
the coregistered images can be mapped to the original (master) ones automatically. Sketch agreed
as a direction, not yet confirmed in detail:

- A CSV (maybe JSON too) with one row per image: `image_name, reference_name, model, h11..h33
  (row-major), n_points, n_inliers, rms_px`, computed **live** from the current markers with the
  chosen model (not from the stored drifts, which only update when matching runs).
- Direction option: reference -> image (what is stored) or image -> master frame (the matrix
  inverted, `numpy.linalg.inv`).
- Natural place: the Export tab. Formats are registered in `interop/__init__.py` (`Format(...,
  software="gcp-collimator")`, options via `FormatOption`); the Export tab builds one block per
  `software` automatically and shows `FormatOption`s in its Settings panel. The per-series export
  ("one file per series" checkbox) already exists.
- Open questions to ask the user: default direction; one file per project or per series; whether
  to include images with fewer markers than the model needs (the fallback `kind` is reported).
- Caveat to keep in the docs: valid only near the markers and for a camera that moved little; a
  homography needs >= 4 markers (the user has 3).

## 8. Working conventions with this user

- Concise answers that lead with the outcome; explain what a setting *is* and *why* next to the
  control, not only in docs. UI texts in English.
- Verify UI changes in a browser (headless Chrome driven over CDP with small node scripts, kept in
  the session scratchpad; it may be gone) and say honestly what was not tested.
- **Never commit unless asked**; no "Generated with Claude" / `Co-Authored-By` lines in commits or
  PRs; never delete branches or tags or force-push (give the user the commands).
- Do not stop or write to the user's running server or its project file
  (`data/belvedere.json`); use scratch copies and other ports.
- Project files from a **newer** app version are refused by an older one (`app_version` check,
  added after an old stale install silently dropped fields from `belvedere.json` on 2026-12-16;
  the masters and CRS were restored, the match records (so Score/Ratio) were not recoverable).
