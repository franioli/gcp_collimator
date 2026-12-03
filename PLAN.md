# gcp-collimator: phase 3 plan

Phases 1 (plain images: viewer, points, JSON/CSV) and 2 (COLMAP orientation,
predictions, residuals, epipolar curves, same-zoom navigation) are
implemented, as are the check points (control vs check, filter, per-group
statistics), the side-by-side windows, the pick-before-move rule for placed
markers and the Metashape import / export with the Python API. This file plans
the next steps, in priority order.

## 3.1 Template-matching refinement (highest value)

Goal: measure a target once by hand, then let the tool locate it in other
images or epochs - this also fixes fixed-camera drift (e.g. the ~10 px shift of
camera p2 between 16/10 and 24/10).

- Backend `refine.py`:
  - `refine(reference_image, ref_uv, target_image, guess_uv, half_template=15,
    search_radius=40) -> (uv, score)`.
  - Normalised cross-correlation (`cv2.matchTemplate`, `TM_CCOEFF_NORMED`)
    on grey images; sub-pixel peak by fitting a 2D quadratic to the 3x3
    neighbourhood of the maximum.
  - Optional: warp the template by the local homography/affinity between
    the two views (oriented mode) when viewing angles differ a lot; plain
    translation is fine for the same camera across epochs.
- API: `POST /api/points/<label>/refine/<image>` with the reference image
  (default: the measurement with the lowest residual).
- UI: key `R` refines in the current image starting from the prediction (or
  current measurement); show the score; accept with Space, reject with Esc.
- Batch CLI: `gcp-collimator transfer --from-epoch obs_20261024.csv
  --images new_epoch/ --match-regex ...` to transfer all points from one epoch
  to another for fixed cameras, writing scores for review.
- Adds `opencv-python-headless` as an optional extra (`[refine]`).


## 3.2 Small fixes (todo)

- **Ctrl+A in the Images table**: today it only selects all points in the
  Points table (`selectAllShown`). It should select all the images shown by the
  list (respecting the "only images that may see the point" filter) and open
  them in the windows, like Ctrl+click does, so the Images table behaves like the
  Points table.

## 3.3 Display aids

- Brightness / contrast / gamma sliders (CSS filter on the canvas, no server
  work), histogram stretch per chip.
- Magnifier loupe at the cursor (x4 nearest neighbour), so placing the point
  does not require zooming the whole view.
- Toggle labels of other points; marker size setting.
- **Link zoom around the mouse: experimental, to improve.** Today the option
  "around the mouse" zooms the other windows around the same offset from the
  selected point as the mouse has in the zoomed window. It is right only near
  that point: it does **not** move the other windows to the true position of
  the mouse in their images, which is what is wanted. The default is "around
  selected point". What was tried, on the 16/10 model (two cameras 10 m apart,
  scene 12-36 m deep), and why it was dropped:
  - the ray through the cursor cut at a depth (tie points around the cursor, or
    the selected point's depth), projected into the other image: wrong by
    100-3000 px away from the point, and not visible in the other image for
    ~40% of positions;
  - a local affine fit through the tie points both images see: good where they
    are (median 16 px, 90% < 58 px over 769 tie points), but it needs them on
    all sides of the cursor and declined for all four targets and ~85% of a
    coarse grid.
  Next step: find the real position by local image matching (normalised
  cross-correlation of the patch around the cursor, searched in a window around
  the affine / offset guess), the same engine as the template-matching
  refinement (3.1); it then also works where the sparse model has no tie points.
  Make "around the mouse" the default only once it does.

## 3.4 More orientation sources

Each is one class implementing the `Orientation` protocol:

- Metashape camera XML (frame model, Brown distortion).
- OpenCV calibration (K, dist) + poses CSV (omega/phi/kappa or quaternion).
- Optional Sim3 from the reconstruction to the world frame (`--sim3 file`),
  so world-coordinate predictions work on non-georeferenced models; or
  estimate it on the fly from the points measured in >= 2 images with world
  coordinates (Umeyama) once 3 are available.

## 3.5 Large images and formats

- TIFF / RAW support: server-side conversion to cached JPEG/PNG with Pillow
  (16-bit -> 8-bit stretch), keeping the original pixel grid.
- Tiled pyramid (Deep Zoom-style tiles generated on first open) if full-image
  loading becomes slow (> ~50 MP or slow networks).

## 3.6 Quality report and robustness

- Per-point summary: number of images, residual RMS, max residual, intersection
  angle; flag points with angle < 10 deg.
- Export the report as CSV, including the control / check summary table
  (`predict.summarize`); colour-code points in the list.
- Undo (last N edits) and a read-only mode.
- Packaging: publish to PyPI, optional `pycolmap_ba[collimate]` extra pulling
  this package.

## 3.7 Per-point accuracy

Why: surveyed points rarely share one accuracy (GNSS fix vs total station,
height vs plan). The bundle adjustment, the check statistics and the exports
should be able to weight each point; today the accuracy is stored nowhere and
every consumer uses its own default.

- Model: `Point.sigma: float | list[float] | None`, the 1-sigma accuracy of the
  world coordinates in metres, a scalar or `(sx, sy, sz)`; `None` = unknown,
  the consumer's default applies. Optional `"sigma"` key in the project JSON,
  written only when set (as for `check`), so old files load unchanged.
- UI: an editable column in the Points table (one value or `sx, sy, sz`).
- Import / export where the format has it:
  - Metashape XML: `sxyz` (or `sx`, `sy`, `sz`) on `<reference>`; verified to set
    the marker's world accuracy. Write it when set, read it back.
  - ASP: the three sigmas of each GCP line (constants until this exists).
  - World CSV: optional `sigma` or `sx,sy,sz` columns.
  - ODM has none.
- Bundle adjustment (3.8): per-marker `sigma_m`. `MarkerConstraints.sigma_m` is
  one value for all markers today, so this needs a small extension in
  `pycolmap_ba` or one call per group.
- Not now: accuracy of the image measurements per observation (Metashape keeps
  it global; ASP has it per observation).
- Test: JSON round trip; files without it load as `None`.

## 3.8 More formats of other software

Round 1 (Metashape) is done. Round 2, in `PLAN_FORMATS.md`: OpenDroneMap
`gcp_list.txt`, Ames Stereo Pipeline `.gcp`, MicMac v2 (MMVII). Not started.
Each decides what to do with check points when implemented (same file).

## 3.9 Re-run the bundle adjustment with control points (real check statistics)

Why: the control / check summary table of the app only groups the same
numbers. The check points are triangulated against a reconstruction that was
adjusted without them *or* with them, and the app cannot tell which. A real
accuracy estimate needs the adjustment to be run with the control points as
constraints and without the check points, then the check points compared with
their surveyed coordinates. Until then the guide says: "check statistics are
independent only if the reconstruction was adjusted without these points".

Feasible with little new code: the sibling project `pycolmap_ba` already
provides it.
- `run_bundle_adjustment(reconstruction, markers=MarkerConstraints(...))`
  (`pycolmap_ba/core/bundle.py`, `core/gcp.py`).
- `MarkerConstraints`: `observations` (`image_name, marker_name, u, v`), `xyz`
  (world coordinates), `control_names` (markers **not** listed become check
  points: triangulated by the bundle, never constrained), `sigma_px`, `sigma_m`.
  These are exactly what the collimator's two CSV exports contain (same pixel
  convention), so no conversion is needed.
- Result: `BundleResult.marker_xyz` = adjusted coordinates of every marker.
  Check error = `marker_xyz[p] - p.world`; control residual likewise.

Design:
- **Optional extra** `[ba]` pulling `pycolmap-ba` (not on PyPI, so a git/path
  source in `pyproject`; only resolvable for Python >= 3.12 and < 3.15 and with
  numpy >= 2, pandas, pyceres, pycolmap >= 4.2, opencv). The core install and
  the Python 3.10 support stay unchanged: import it lazily, and say so when
  missing, as is done for pycolmap.
- **Run in a subprocess** (`python -m gcp_collimator.adjust`), not in the Flask
  process: it takes seconds to minutes, can crash in native code, and must be
  cancellable. Input: project JSON + reconstruction folder + options as a JSON
  file; output: a JSON file with the per-point results. The server starts it
  from `POST /api/adjust`, the UI polls `GET /api/adjust` (idle / running /
  done / failed, with the log tail), `DELETE` cancels.
- **Never touch the user's reconstruction.** Work on an in-memory copy; saving
  the adjusted model (to `<project>_adjusted/`) is an explicit option.
- **Inputs from the project:** control = points with world coordinates and
  `check == False`; check = points with `check == True` (and world
  coordinates); sigmas from the points (3.6), else from options (defaults of
  `MarkerConstraints`, the measurement sigma in px being the one that matters
  for hand-placed targets).
  Refuse with a clear message with fewer than 3 control points (datum) or no
  check point.
- **Results:** per point: 3D, horizontal and vertical error [m] and reprojection
  error; per group: RMS and max (extends `GroupStats`). Shown in the existing
  summary table with a switch "current model / adjusted", marked stale when
  points change after the run. The adjusted values are cached in the session,
  not in the project JSON.
- **Tests:** `adjust` with a tiny synthetic reconstruction (the existing test
  helpers) and a stub for the solver, so the suite does not need pyceres.

Risks to check first: pyceres wheels on the target machines; run time on large
reconstructions (needs progress and cancel); the result depends on the chosen
sigmas, so they are shown next to the numbers.
