# gcp-collimator: phase 3 plan

Phases 1 (plain images: viewer, points, JSON/CSV) and 2 (COLMAP orientation,
predictions, residuals, epipolar curves, same-zoom navigation) are
implemented. This file plans the next steps, in priority order.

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

## 3.2 Side-by-side view

- Split the main area into 2 (or N) synchronised viewers: left the reference
  measurement, right the current image centred on the prediction.
- Optional link of zoom (with the focal-length scaling already used by N/P).

## 3.3 Display aids

- Brightness / contrast / gamma sliders (CSS filter on the canvas, no server
  work), histogram stretch per chip.
- Magnifier loupe at the cursor (x4 nearest neighbour), so placing the point
  does not require zooming the whole view.
- Toggle labels of other points; marker size setting.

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
- Export the report as CSV; colour-code points in the list.
- Undo (last N edits) and a read-only mode.
- Packaging: publish to PyPI, optional `pycolmap_ba[collimate]` extra pulling
  this package.
