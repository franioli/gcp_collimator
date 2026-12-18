# Transformation from image features (and a Transformation settings tab)

**Status:** plan, nothing implemented (2026-12-18). Builds on
[PLAN_COREGISTRATION.md](PLAN_COREGISTRATION.md) (the transform per image, image → master) and
the acceptance policies in `docs/matching_guide.md`. Roadmap: [ROADMAP.md](../ROADMAP.md).

## 1. Why

On the reviewed Belvedere p2 series, the transformation estimated from 3 markers is poor:
a translation leaves 3.6 px RMS at the markers, a similarity 2.9 px (3 markers, 85 images), and the
geometry and temporal checks cannot tell your accepted matches from your rejected ones. A
homography fitted to **image features over the whole frame** (SIFT, MAGSAC, no mask, 2400 px wide,
14 images) predicts your reviewed D63 / D66 / D68 positions with median error **1.6 px** (p90 3.6),
against 5 to 7.6 px for a translation from D63 alone at D66 and D68. It takes 0.4 s per image.
From mid-October the error is 1 px or less; in early October (hazy, 140 to 840 inliers) it stays
2.5 to 4 px: the markers do not follow the background there (or the features sit on moving parts,
not examined). So a dense, **masked** transformation should help most, and the temporal check still
has a role.

Not tested: ORB / AKAZE, optical flow, ECC, the effect of a mask, other series (p3).

## 2. Decisions

- **One setting says where the transformation comes from** (`source`): `off` (**default**:
  nothing is estimated; tracking searches each point around its old position and accepts on
  quality only, as `--no-transform` does today), `features` (from the image content, with a
  stable-area mask), or `markers` (from the measured points, as now, on request).
- **Features are the recommended source.** Choosing it asks for a (even rough) **stable-area
  mask** of the master of each series (white = stable). Without a mask it works on the whole
  frame, with a warning.
- **A dedicated *Transformation* tab in Settings** takes everything about it: the source, the
  method and its parameters, the model, the robust fit, the tolerance. The *Image coregistration
  model*, *Robust fit* and *Estimate a transformation while tracking* move there from *Series
  projects*; the last one becomes the **Source** menu.
- **Feature estimation is an explicit job** (progress, cancel), not part of autosave: minutes for a
  series, cached. The marker-based transform stays automatic and cheap (refitted on every save).
- Measurements stay in raw image coordinates, and the transform stays image → master (see
  PLAN_COREGISTRATION.md section 1).

## 3. Settings (tab *Transformation*)

| Setting | Values (default) | Notes |
|---|---|---|
| **Source** | off · image features · markers (**off**) | replaces the checkbox |
| *Features* | | shown for the source *features* |
| Method | **SIFT** · AKAZE · ORB · optical flow (LK) | SIFT: slow, robust to light and haze; AKAZE / ORB: faster, binary, weaker; optical flow: fast, needs small motion and similar light |
| Stable-area mask | a PNG per series (master), none | white = use, black = ignore; any size, resized to the master. Phase 2 adds *Draw…* in the viewer |
| Working width | 2400 px | detection resolution; the result is in full-resolution pixels |
| Max features | 6000 | |
| Ratio test | 0.8 | descriptor methods |
| Preprocessing | CLAHE on | contrast in haze |
| Start each image from its neighbour in time | on | optical flow initial guess; also narrows descriptor matching |
| *Model and fit* (features and markers) | | |
| Model | **homography** · similarity · translation · auto | auto by inlier count |
| Robust fit | **MAGSAC** · RANSAC · LMedS (features); the existing list (markers) | *exhaustive* only for few points |
| Tolerance | 3 px (full resolution) | inlier distance |
| *Quality* | | warnings, never silent |
| Minimum inliers | 30 | below: no transform, reason given |
| Minimum coverage | 25 % | inliers' spread over the image; low: warning "concentrated" |
| *Actions* | **Estimate now** (all series / selected series / selected images), progress, Cancel, status ("up to date", "stale: settings or mask changed") | |

## 4. Algorithm (`src/gcp_collimator/features.py`, OpenCV, the `match` extra)

1. Read the image as grey, resize to the working width, optional CLAHE; the series mask is resized
   and used as the detector mask. Keypoints and descriptors of the **master** are computed once per
   series; each image once (cache, section 7).
2. Correspondences, image → master (so the fit is directly in the stored direction):
   - SIFT / AKAZE / ORB: brute-force matching with Lowe's ratio test (and mutual check).
   - Optical flow: Shi–Tomasi corners in the master inside the mask, pyramidal Lucas–Kanade into the
     image, forward-backward check (1 px), start from the neighbour's transform if enabled.
3. Back to full-resolution COLMAP pixels: `uv = (x_work + 0.5) / s` (OpenCV keypoints have the
   pixel centre at integer coordinates).
4. Robust fit with `cv2.findHomography` (MAGSAC / RANSAC / LMedS) or the similarity / translation
   estimators; `series.fit_drift` is reused where the model is not a homography. Statistics:
   matches, inliers, RMS of the inliers (full resolution), coverage, warnings. Result: a `Drift`
   (kind, matrix, n, n_inliers, rms, warnings) plus `source`, `method`, `coverage`.
5. A failed image (too few inliers) has no transform and says why; tracking then falls back to the
   wide window without a transformation for that image.

## 5. Integration with the current code

| Place | Today | With the source |
|---|---|---|
| `series.coregister` (stored transforms, run on save) | from the markers | `markers`: as now. `features`: leaves the stored feature transforms alone (they come from the job). `off`: none |
| Tracking (`refine._match_series`) | first pass in a wide window, drift fit, local window; leave-one-out check | `features`: the stored transform gives the predicted position directly: **no first pass**, small window at once (faster); `markers`: as now; `off`: wide window, quality only |
| Geometry check | against the transform of the other points (needs 4 markers in auto) | `features`: against the **feature transform** (hundreds of inliers): needs no marker count, usable with a single tracked point. `markers`: as now |
| Temporal check | offset from the other points' prediction | `features`: offset from the feature prediction, so it also works with one marker |
| Policy *auto* | geometry only with 4 or more markers | geometry whenever a trustworthy transform exists: features (ok inliers and coverage), or markers (4 or more) |
| Prediction in the viewer, difference view, export | stored transforms | same; the export gains `source`, `method`, matches, inliers, coverage, the mask used |
| Epochs table | Model, Pts, RMS, LOO | Model shows the source; *Pts* is inliers / matches; LOO empty for features |

The leave-one-out and "markers needed" logic is unchanged for the `markers` source.

## 6. Project file (format 2, additive)

```jsonc
"settings": {
  "series_mode": true,
  "transformation": {
    "source": "off",                      // off | features | markers
    "features": {"method": "sift", "work_width": 2400, "max_features": 6000, "ratio": 0.8,
                 "clahe": true, "chain": true, "min_inliers": 30, "min_coverage": 0.25},
    "model": "homography", "robust": "magsac", "tolerance_px": 3.0,
    "markers": {"model": "translation", "robust": "exhaustive", "tolerance_px": 3.0}
  }
},
"series": {"p2": {"master": "...", "mask": "masks/p2_stable.png", "reference": null,
                  "transforms": {"p2/…jpg": {"model": "homography", "matrix": [[…]], "source": "features",
                    "method": "sift", "n": 690, "n_inliers": 663, "rms_px": 1.1, "coverage": 0.62,
                    "warnings": []}}}}
```

- The old keys `coregistration_model`, `coregistration_robust`, `coregistration_tolerance_px` are
  read as the `markers` values and no longer written.
- **Migration:** a v2 file without `settings.transformation` that has transforms gets
  `source = "markers"` (keeps what it did); a new project gets `off`. An older app already refuses
  a newer file.
- The mask path is relative to the project like the image folder.

## 7. Cache and staleness

`<project>.cache/features/<hash>.npz` per image: keypoints, descriptors, work width, method; the hash
covers the image path, size, mtime, the method and the parameters, and the mask hash for the master.
Changing the master, the mask or any feature parameter marks the series *stale* (shown in the
tab), and *Estimate now* recomputes only what changed. The cache is disposable.

## 8. Interfaces

- **GUI:** the new tab; in the Series tab a status line "Transformation: image features (SIFT), p2:
  up to date" and an *Estimate transformations…* button; the master mask preview as an overlay
  (D-key-style toggle).
- **Server:** `POST /api/transform/estimate` (series, images), `GET /api/transform/progress`,
  `POST /api/transform/cancel`, `PUT /api/series/<key>/mask` (path; upload later), the settings in
  `/api/state` and a `PUT /api/project/transformation`.
- **CLI:** `gcp-collimator transform PROJECT --source features --method sift --mask p2=masks/p2.png
  [--series p2] [--width 2400]` computes and saves; `match --transform off|features|markers`
  (`--no-transform` stays as an alias of `off`); `--drift-model` / `--drift-robust` keep working for
  the markers.
- **Python:** `gc.estimate_transforms(project, series=None, images=None, progress=None, cancel=None)`.

## 9. Phases and tests

1. **`features.py`**: detection, matching, optical flow, fit, statistics, cache. Tests: a synthetic
   textured image warped by a known homography, with noise, a moving distractor region and a
   mask, is recovered within 0.3 px; coverage and min-inlier warnings; the cache is reused and
   invalidated.
2. **Settings and project model**: `transformation` block, migration, `coregister` source switch,
   export fields.
3. **Tracking integration** (`_match_series`, `_decide`): prediction and geometry/temporal checks
   from the feature transform; the *auto* rule; fallback per image. Tests on the synthetic series
   where the markers move differently from the background.
4. **Server job, GUI tab, moving the settings, docs.** Browser check on a scratch copy of the real
   project.
5. **Mask drawing tool** in the viewer (polygon, include / exclude), then optional ECC, and a
   suggestion of masks.
6. **Validation on Belvedere**: errors against the reviewed markers per method (the 1.6 px baseline
   above), with and without a mask, p2 and p3; tune the defaults; the early-October question.

## 10. Risks

- Haze (early October): few features; CLAHE and a larger feature budget help, not proven.
- Parallax from a camera pivot that is off the lens: the homography is exact for rotation only;
  distant, stable areas (the mask) matter.
- Vegetation, snow, the moving slope in the frame: why the mask is asked for.
- Time and memory: decoding 6000 × 4000 images is most of the 0.4 s per image; a few minutes per
  series, once.
- A transform fitted from the background can differ from the markers' own motion by several
  pixels: the geometry check's *disagrees from* (3 px) may need raising for such points, or the
  temporal check, and the reason texts say which.

## 11. Open questions

1. **Default for new projects: *off* (as written above) or *features* with a mask prompt?**
2. **Existing projects** (like `belvedere.json`): keep `markers` (proposed) or switch to `off`.
3. **Mask:** a PNG path first and the drawing tool in phase 5, one mask per series (its master).
4. **Feature estimation as an explicit job** (minutes, cached), not on every edit.
5. **Optical flow** in the first release, or after SIFT / AKAZE / ORB (same pipeline)?


## Implementation notes (2026-12-18)

Built: `features.py` (SIFT and ORB; the mask; matches cached per image; MAGSAC / RANSAC / LMedS;
debug figures), the *Transformation* settings tab, `transform_source` (`off` default for new
projects, `markers` for older files), tracking from the stored transforms, the export, `gcp-collimator
transform`, `gc.estimate_transforms`. Decisions on the open questions: SIFT and ORB only (**AKAZE is
missing from the OpenCV 5.1 build**); no optical flow yet; a mask path per series (no drawing tool
yet); estimation is an explicit job (*Estimate now*), the marker-based transform stays automatic.

Real data (Belvedere, 3 markers, your masks, SIFT 2400 px, MAGSAC homography, 0.4 s per image):

| | p2 | p3 |
|---|---|---|
| with the mask: images with a transform | 46 of 171 | 229 of 266 |
| without a mask | 132 of 171 | 254 of 266 |
| p2 markers vs your reviewed ones, same 46 images, mask | median 0.5 px, p90 2.3 | – |
| same images, no mask | median 0.9 px, p90 3.3 | – |

- The mask makes the transform better but covers fewer p2 images: it keeps the snow ridge, the left
  slope and the foreground grass, and the hazy early-October images have too few reliable features there.
- A homography fitted to matches in 2 % of the image gave errors up to 356 px; now only a shift is
  accepted when the coverage is low, else no transform (p2 marker error: median 0.48 px, p90 1.3, max 3.7).
- In the debug figures most agreeing matches sit on the foreground grass: close to the camera and
  moving in the wind. A mask without it would be better.

Not built yet: a "stale" status when the settings or a mask change after an estimation; the Epochs
table does not show the source and the coverage; drawing the mask in the viewer; neighbour or
N-days-before references (`PLAN_MOVING_MASTER.md`); optical flow.

### Why hazy images got no transform, and the search radius (2026-12-18)

With the mask, 129 of 170 p2 images had no transform, even with a translation: those images had a
median of 34 matches of which about 10 agreed, so the matches were wrong, not the model. The camera
is fixed (true motion here: at most 22 px in p2, 9 px in p3, on a 6000 px frame), so a feature is now
matched only to master features within `max_shift_px` (150 px): median matches 36 -> 370 in those
images. Defaults changed to ratio 0.9, radius 150, minimum inliers 15 (30 and 15 give the same marker
error; 15 gives 24 more images). Result, whole series: images with a transform 275 -> 374 of 435.

Reading the marker comparison again: the scatter of each marker about its median offset is only
0.5-1 px, but each marker has a constant offset (D63 about (+6.5, +3) px, D68 about (+5, -1.5) px)
in all images before the 24 October master and about 0.4 px after it. The transforms are consistent
with each other; the markers do not move rigidly with the masked background (parallax if the camera
was repositioned, or a change at the markers: not decided). So the error against reviewed markers
is not a measure of the transform alone.
