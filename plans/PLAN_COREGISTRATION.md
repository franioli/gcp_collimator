# Coregistration transforms: storage, export, project format v2

**Status:** steps 2-10 implemented on 2026-12-17, **not committed** (see "Implementation
notes" below). The plan text that follows is kept as designed.
Builds on the coregistration-model work ([CONTEXT_coregistration_model.md](CONTEXT_coregistration_model.md)), committed.

## Implementation notes (2026-12-17)

Done: robust fit (`series.py`), transforms image -> master, project format 2, server,
prediction through the master, `coregistration-json` export, GUI (robust-fit setting, LOO
column, `!` marks, direction texts, difference view), review fix, docs. 139 tests.

Where the code differs from the text below:
- **Tracking drift** stays in `Project.drift` in memory, as section 2 says, and is not
  written (step 7 said "stops writing `project.drift`": that means the file, not memory).
- **`residuals_px`** per marker is not stored in the project (derivable); it is in the export.
- **Export** has no `project` name: a writer does not know the file name.
- **Prior tie-break** (section 4.1) uses a nominal 4000 x 3000 image: only the ranking of the
  hypotheses is used. Equal priors fall back to the lowest MSAC cost.
- **`auto`** needs the richer model to lower the RMS by 0.01 px as well as to 0.8 of it: with
  exact data both models had an RMS of 1e-15 and the choice was floating-point noise.
- **Default `exhaustive` also changes tracking** (was OpenCV RANSAC / median): matches made by
  0.2.0 may differ a little when run again.
- **Speed:** a cache keyed by the marker pairs, model and method makes an edit cost ~40 ms.
  A first full fit takes 0.2-0.4 s per 1,000 images with 3 markers, ~13 s per 300 images with
  15 markers and a homography (the 500 hypotheses are a Python loop; vectorising is open).
- **Difference view** still draws in the frame of the image (the master is looked up through
  the stored matrix), not on the master's grid; the result is the same comparison.
- **Open:** the stored transforms make the file bigger than format 1. They are refitted at load, so
  they could be written more compactly (a translation needs 2 numbers, not 9) or not at all.
- **Review:** the "advance to the next" option after a correction (section 5, item 1) is not built.

Checked: on a copy of the real Belvedere project (port 8792) the v1 file upgrades without losing a
measurement (596 KB -> 335 KB without the stored transforms; **815 KB with them**, 1,034 transforms at
about 0.4 KB each: derived data that costs more than it saves, see open point below), the scope reloads after a correction, a pending match can be picked
by click and nudged, and the difference view aligns best with the stored matrix (and worst with its
inverse). Not checked: the robust methods on a real full run of matching; the Metashape formats after
the `series_markers` change (their tests pass); the references in the docs.

## 1. Decisions

- **Keep JSON.** Restructure it (format v2) so it is cleaner and better formatted (§7).
- **One transform per image, image → master.** It maps a pixel of the image to the
  master image of its series. Warping the image with it gives a coregistered image: no
  apparent displacement left. Said explicitly in the docs, the GUI and the export (§8).
- **Kept per image:** the per-marker displacements dx, dy from the master (statistics)
  and the fitted transform. The tracking drift is no longer saved (§2).
- **One model for all series** (`settings.coregistration_model`); no per-series model.
- **Export as JSON**, for programs that transform points or warp images; **every image**
  of every series, `"transform": null` where there is none (§8).
- **Robust fit chosen by the user** (`settings.coregistration_robust`): a new exhaustive
  method for small marker sets (default), and OpenCV RANSAC, LMedS and MAGSAC++ (§4).
- **A match corrected by hand** becomes a measurement with `source: "corrected"`, loses
  its score and ratio, and leaves the review list in both review modes (§5).
- **Measurements always stay in raw image coordinates.** The transform is never applied
  to a stored point: manual, matched or corrected positions are pixels of their own
  image. The transform is stored and exported next to them. Points and images are
  transformed or warped afterwards, by whoever uses the export. Inside the app it is
  used only for guesses (where to search, predicted positions) and for display (the
  difference view). None of these is written back as a measurement.

## 2. Three different things, often all called "drift"

| | what it is | from | kept |
|---|---|---|---|
| **marker displacement** dx, dy | `uv(image) − uv(master)` for each marker measured in both | the measurements, exactly | computed on demand (Epochs table, export), not stored: it is the difference of two stored measurements |
| **coregistration transform** H | the model that maps the image onto the master | measurements (manual + accepted), the chosen model | stored in the project, refitted when markers change; exported |
| **tracking drift** (today `Project.drift`) | a model fitted *during* tracking to centre the small search window | the first-pass wide-window matches (accepted or not) + pairs already measured, at the time of the run | session memory and the run's report only |

The **tracking drift** is a search aid. For each target image, the tracker matches every
point in a wide window. It fits a model to those raw matches, master → image. It then
searches again in a small window where that model predicts the point. It is saved
under `drift[target][reference]`. In your run that means 178 entries, all against the
master and all translations. It is frozen at tracking time and fitted partly from
matches that later stay pending or are rejected. For example, the first entry agrees
with 1 marker of 3 (rms 2.9 px). Once you have reviewed the matches, the transform
fitted from the accepted markers supersedes it. So the tracking drift no longer goes into
the file. It stays in memory for the session, as a fallback for predictions, and in the
matching report and log.

## 3. The transform

**Definition.** For an image `I` of a series with master `M`, in COLMAP pixel coordinates
(pixel centres at +0.5, the same as the measurements):

```
[u_M, v_M, 1]^T  ~  H_I · [u_I, v_I, 1]^T        (H_I: image → master)
```

- **Points.** A point measured at `(u, v)` in `I` lies at `H_I · (u, v)` in the master.
- **Images.** `cv2.warpPerspective(img_I, H_I_cv, (W_M, H_M))` is `I` coregistered onto
  the master. `warpPerspective` maps source pixels with the matrix it is given unless
  `WARP_INVERSE_MAP` is set (OpenCV docs).
- **OpenCV pixel convention** (centres at integer coordinates): `H_cv = S⁻¹ · H · S`,
  with `S = [[1,0,0.5],[0,1,0.5],[0,0,1]]` (COLMAP = OpenCV + 0.5). A translation is
  unchanged; a similarity or homography changes slightly. Both matrices are exported, so
  no user has to remember this.
- **Between two images** A, B of a series: `H_A→B = H_B⁻¹ · H_A`.
- **The master** gets the identity.

**Fitted in this direction**, from pairs `(uv_I, uv_M)`. A fit of master → image then
inverted would give the same thing for a translation, but not exactly for a RANSAC
similarity or homography. Fitting this way puts the residuals directly in master pixels.
Where the app needs master → image (search, predictions, difference view), it uses
`inv(H)`. Same tolerance (3 px) and model choice as today
(`series.fit_drift`, `model = settings.coregistration_model`).

**Parameters** come from `(model, H)`, not stored in the project. Image axes, y down:

- translation `[[1,0,tx],[0,1,ty],[0,0,1]]`: `tx, ty`.
- similarity `[[s·cosθ, −s·sinθ, tx],[s·sinθ, s·cosθ, ty],[0,0,1]]`:
  `s = hypot(h11, h21)`, `θ = atan2(h21, h11)`. Hartley & Zisserman, *Multiple View
  Geometry*, 2nd ed., §2.4.2 (eq. 2.21, number from memory: check). This is the form
  `cv2.estimateAffinePartial2D` returns. With y down, θ > 0 is clockwise on screen.
- homography: the matrix itself; no rotation and scale (`params: null`).

For a translation, `tx = −dx`, `ty = −dy` of the markers: the transform undoes the
displacement. Test this, together with: `H · inv(H) ≈ I`; parameters → matrix →
parameters round trip (s = 1.02, θ = 0.5°); `S⁻¹HS` on a similarity matches a warp of a
synthetic image (a dot ends up at the master position, ±0.05 px).

**When it is fitted.** On load, on a model change, and after every marker edit, for
the series of the edited image. Fitting is in the session/API layer: `project.py` stays
plain data + JSON, with no OpenCV. Measured: 40 ms (translation) to 110 ms (similarity) for
1,000 images of 3 markers. Only manual and accepted measurements are used: an image
whose matches are all pending has no transform until they are reviewed.

## 4. Robust fit

**Today** (`series.fit_drift`): translation = median shift; similarity
(`cv2.estimateAffinePartial2D`) and homography (`cv2.findHomography`) use OpenCV
RANSAC. Inliers are counted within 3 px.

**Why that is weak with few markers.** A model needs a minimal sample of `k` points:
translation 1, similarity 2, homography 4.
- With `n = k + 1` points and one outlier, the outlier is *detected* but not
  *identified*. Every `k`-subset fits itself exactly, and the good subset and the bad
  ones each count `k` inliers: a tie. It takes `n ≥ k + 2` to identify one outlier. This
  is the usual consensus argument of RANSAC (Fischler & Bolles 1981; Hartley &
  Zisserman 2nd ed. §4.7 — section number from memory: check).
- Measured with the installed OpenCV 5.1.0, on 3 markers with one shifted by 40 px,
  similarity: **RANSAC kept the outlier and dropped a good marker** (inlier mask
  `[1, 1, 0]`, the outlier is the first). LMedS chose right (`[0, 1, 1]`), but only by
  tie-break luck: both subsets have a median residual of 0.
- So with your 3 markers a translation can identify one bad marker (the median does);
  a similarity cannot by consensus alone.
- An RMS over a minimal set is 0 and says nothing (the Epochs table trap).
- OpenCV 5.1.0 accepts only RANSAC and LMedS for the similarity. RHO and the USAC
  methods, MAGSAC++ included, are refused there and work for the homography only
  (checked).

**Methods** offered in Settings → Matching → Series projects, "Robust fit", next to
the model. Saved as `settings.coregistration_robust`; used by the stored transforms
*and* by tracking (one `fit_drift`).

| value | what it does | for |
|---|---|---|
| `exhaustive` (default) | every minimal subset as a hypothesis (all of them up to 500, else 500 drawn with a fixed seed). Scored with the MSAC cost `Σ min(r², t²)`, which prefers the better fit among equal inlier counts. The best one is refitted by least squares on its inliers, inliers selected again once (LO step). **Remaining ties go to the hypothesis that moves the image least beyond a shift** (§4.1) | few markers; deterministic, same result every run |
| `ransac` | OpenCV RANSAC, today's behaviour | comparison with earlier results |
| `lmeds` | OpenCV least median of squares: no threshold, up to 50 % outliers; inliers afterwards by the 3 px tolerance | when the tolerance is hard to set |
| `magsac` | OpenCV `USAC_MAGSAC` (MAGSAC++), homography only; similarity and translation use `exhaustive` (said in the help text) | many points |
| `least_squares` | all points, no outlier rejection | baseline, to see what the robust fit removed |

Translation in each method: `exhaustive`, `ransac` and `magsac` use 1-point hypotheses
plus the mean of the inliers; `lmeds` uses the median (today's fit); `least_squares`
uses the mean of all points.

Unchanged: `model = auto` with its plausibility limits (scale 10 %, rotation 10°) and the
rule for replacing a simpler model.

### 4.1 Tie-break by the fixed-camera prior

A bad subset explains the outlier by a spurious rotation or scale. A marker off by `e` px
over a baseline of `L` px between markers implies a rotation or scale change of about
`e / L`. That moves the image corners by the order of `e · W / L` relative to the centre (W: image width). One
measure, in pixels, that works for every model:

```
d(H) = max over the 4 corners c_i of | (H(c_i) − c_i) − (H(c0) − c0) |,   c0 = image centre
```

It is 0 for any translation. Among hypotheses whose MSAC costs differ by under 1 %, the
smallest `d` wins. This is a prior, not proof: the plan reports it (below), so you can
see when it decided.

### 4.2 Quality reported per transform

- `n`, `n_inliers`, `rms_px` (inliers), as today.
- **`loo_rms_px`**: leave-one-out residual. Each inlier is predicted by the model fitted
  without it, and this is the RMS of those prediction errors. It is the honest quality
  figure when `n_inliers = k + 1`, where `rms_px` is ~0. `null` when
  `n_inliers ≤ k`. It costs `n` extra least-squares fits.
- **`warnings`**: `"minimal"` when the fit has no redundancy (`n_inliers = k`);
  `"outlier_by_prior"` when §4.1 broke a tie. Shown as a mark in the Epochs table's
  Model cell, with a tooltip.

Tests:
- The measured case: 3 markers, one 40 px off. `exhaustive` similarity drops the right
  marker; `ransac` is allowed to fail.
- 6 points with 2 outliers, homography.
- Two runs give the same result.
- `loo_rms_px` is `null` at `n = k` and finite at `k + 1`.
- `least_squares` on exact data gives the exact model.
- The MSAC tie between equal inlier counts.

References (from memory, check before citing in the docs): Fischler & Bolles, CACM
24(6), 1981 (RANSAC); Torr & Zisserman, CVIU 78, 2000 (MSAC/MLESAC); Chum, Matas &
Kittler, DAGM 2003 (LO-RANSAC); Rousseeuw, JASA 79, 1984 (LMedS); Barath et al., CVPR
2020 (MAGSAC++).

## 5. Correcting a match by hand in the review

**Today**, from the code (not reproduced in the browser yet):
- Placing or moving a marker goes through `PUT /api/points/<label>/observations/<image>`.
  It stores a manual measurement and **deletes the image's match** (`server.py:825-826`).
  So status, score and ratio are already dropped on the server.
- **Point review mode** lists the matches from the point detail, which `setObservation`
  reloads (`app.js:1234`). The row disappears.
- **Epoch review mode** lists `S.scopeData.pending` (`epochEntries`, `app.js:3105`). That
  is filled by `loadScope()`, which `setObservation` does not call. **The corrected
  match stays in the list as pending** until the scope is reloaded, and the Epochs
  table's Pend., Score and Ratio stay stale too. Deleting a measurement
  (`app.js:1414`) has the same gap. This is probably what you saw; reproduce it first.
- A pending match is not a measurement. It cannot be picked, dragged or nudged with the
  arrows; correcting it means clicking at the right place.

**Plan:**
1. After `setObservation` and after a delete, reload the scope (`loadScope()`) when a
   series scope is open, then `renderReview()`. The row disappears in both modes and
   the Epochs table updates. With "advance to the next" ticked, a correction moves on
   like Y/X.
2. A pending match marker can be picked, dragged and nudged. It starts from the matched
   position and is saved as a measurement on drop or nudge.
3. The measurement records that it **corrects a match**:
   - `source: "corrected"` (v2; the values are `manual | match | corrected`).
   - In memory, `Point.corrected: set[str]`.
   - Score, peak ratio, SNR and reason are dropped: they describe the matched position,
     not the corrected one.
   - The image coordinate CSV's `source` column gets the same value, with an empty
     score.
   - Tracking that keeps existing measurements already skips it, so it is not proposed
     again.
   - Moving an accepted match takes the same path and also becomes `corrected`.
4. Tests:
   - Server: a pending match, then `PUT` observation: the match is gone, the source is
     `corrected`, `series_detail().pending` no longer lists it.
   - Browser: correct a match in epoch review mode, on a scratch project.

## 6. Where the stored transform replaces fits made on the fly

All of these are guesses or display: none changes a stored measurement (§1, raw
coordinates).

- `Session.series_detail` (Epochs table) reads it instead of `_drift_from` (removed).
- `predict.predict_point`: `uv_T = inv(H_T) · H_R · uv_R` from any measured image R of the
  series; the session's tracking drifts as fallback.
- **Difference view (D)**: warp the *image onto the master* with `H`, i.e. exactly what
  the export lets you do. The view then shows the coregistered image you would get
  (today it warps the master onto the image).

## 7. Project format v2

Your file after the p2 run: 583 KB. The 227 accepted matches repeat their observation's
x, y. Every match repeats `"flags": []` and `"reason": ""`. Values have 16 digits. Each
matrix entry sits on its own line. The same data in v2, with one record per line, is
**389 KB** (simulated on the real file).

```jsonc
{
  "format": "gcp-collimator project",
  "version": 2,
  "app_version": "0.2.0",
  "pixel_convention": "colmap: origin at the top-left corner of the top-left pixel, pixel centres at +0.5",
  "sources": {"image_dir": "images", "reconstruction": null, "georeferenced": false},
  "crs": "EPSG:7791",
  "settings": {"series_mode": true, "coregistration_model": "translation", "coregistration_robust": "exhaustive", "coregistration_tolerance_px": 3.0},
  "excluded_images": [
    "p2/p2_2026-09-30_085950.jpg"
  ],
  "points": {
    "D63": {
      "world": [0.0, 0.0, 0.0],
      "type": "control",
      "measurements": {
        "p2/p2_2026-10-24_115932.jpg": {"x": 845.1234, "y": 1210.5678, "source": "manual"},
        "p2/p2_2026-10-02_065950.jpg": {"x": 845.0012, "y": 1213.9001, "source": "corrected"},
        "p2/p2_2026-09-30_075646.jpg": {"x": 844.8308, "y": 1213.6986, "source": "match", "score": 0.5725, "peak_ratio": 2.0938, "snr": 4.0844, "reference": "p2/p2_2026-10-24_115932.jpg", "method": "series/robust"}
      },
      "candidates": {
        "p2/p2_2026-10-01_065950.jpg": {"x": 845.4301, "y": 1214.6581, "status": "pending", "score": 0.5556, "peak_ratio": 1.6388, "snr": 3.6639, "reference": "p2/p2_2026-10-24_115932.jpg", "method": "series/robust", "reason": "3.5 px from the drift of the other points (limit 3)"}
      }
    }
  },
  "series": {
    "p2": {
      "master": "p2/p2_2026-10-24_115932.jpg",
      "transforms": {
        "p2/p2_2026-09-30_075646.jpg": {
          "model": "translation",
          "matrix": [[1, 0, -14.110849092950957], [0, 1, -3.294905823826639], [0, 0, 1]],
          "robust": "exhaustive", "n": 3, "n_inliers": 1, "rms_px": 2.9197, "loo_rms_px": null,
          "warnings": ["minimal"],
          "residuals_px": {"D63": 0.41, "D66": 4.12, "D68": 3.87}
        }
      }
    },
    "p3": {"master": "p3/p3_2026-10-16_130000.jpg", "transforms": {}}
  }
}
```

| v1 | v2 | why |
|---|---|---|
| `observations` + `matches`; an accepted match in both | `measurements` (what is used: manual, or accepted match with its quality) and `candidates` (pending / rejected matches only) | one place per position, no duplicates; the two sections say what each entry is for |
| `check: true` only when set | `type: control \| check` | explicit; the same word as the CSV column |
| a hand correction of a match is indistinguishable from a manual measurement | `source: manual \| match \| corrected` | provenance of each measurement (§5) |
| `series_masters`, `drift_model`, `series_mode` at top level | `series.<key>.master`, `settings.*` | settings together; series data under its series |
| `drift[target][reference]` (tracking) | `series.<key>.transforms[image]` (image → master) | §2 |
| `flags: []`, `reason: ""` always | written only when not empty | noise |
| 16-digit coordinates and scores | 4 decimals (0.0001 px); matrices at full precision | measurements are good to ~0.1 px; a homography's `h31` (~1e-7) must not be rounded |
| `indent=2`, a line per number | nested objects indented, **one line per record** (measurement, candidate, matrix row set, world) | readable, and a git diff shows one line per changed measurement |

Invariants this relies on, checked in the code. A manual measurement deletes the
image's match (`server.py:826`). An accepted match's position *is* the measurement
(`refine.py:383`, `set_match_status`). So a match is never both accepted and different
from the measurement, and a manual measurement can coexist only with a pending or
rejected candidate. The in-memory model (`Point.observations`, `Point.matches`) stays
as it is: only the (de)serialisation changes.

Transforms are written only for images that have one (`null` appears in the export, §8).

**Formatting.** A small writer in `project.py` (~30 lines): `json.dumps` for leaves,
indentation for the levels above. The output is still standard JSON: `json.load`
reads it.

**Compatibility.** `project_from_dict` reads v1 and v2; `project_to_dict` writes v2. An
older app refuses `version > 1` and a newer `app_version`, so it cannot open a v2 file
and drop fields. The first save by the new version rewrites `belvedere.json` as v2; the
session's `.json.bak` keeps the v1 file. **Restart the server on 8765 first**: an old
server process would write v1 over it. Tests: v1 file (the current `belvedere.json`
shape) → v2 → load gives the same `Project`; v2 round trip; rounding stays below
0.0001 px.

## 8. Export: `coregistration-json`

New format in `interop/__init__.py`: `{stem}_coregistration.json`,
`software="gcp-collimator"`, `needs_sizes=True`. It works with the existing "one file per
series" checkbox. No CSV: the reader is a program. The transforms are fitted at export
time from the current markers, so they are never stale.

```jsonc
{
  "format": "gcp-collimator coregistration",
  "version": 1,
  "app_version": "0.2.0",
  "project": "belvedere.json",
  "created": "2026-12-17T18:30:00+01:00",
  "direction": "image_to_master",
  "description": "matrix maps a pixel of the image to the master image of its series: [u_master, v_master, 1] ~ matrix @ [u, v, 1]. Warp the image with matrix_opencv to coregister it onto the master.",
  "pixel_convention": "matrix: colmap (pixel centres at +0.5, as the measurements); matrix_opencv: pixel centres at integers",
  "model": "translation",
  "robust": "exhaustive",
  "tolerance_px": 3.0,
  "series": {
    "p2": {
      "master": "p2/p2_2026-10-24_115932.jpg",
      "master_size": [4000, 3000],
      "images": {
        "p2/p2_2026-09-30_075646.jpg": {
          "size": [4000, 3000],
          "markers": {
            "D63": {"u": 844.83, "v": 1213.70, "u_master": 830.72, "v_master": 1210.40, "dx": 14.11, "dy": 3.30, "residual_px": 0.41, "inlier": true}
          },
          "stats": {"n_markers": 3, "mean_dx": 14.6, "mean_dy": 4.1, "spread_px": 2.4},
          "transform": {
            "model": "translation",
            "matrix": [[1, 0, -14.11], [0, 1, -3.29], [0, 0, 1]],
            "matrix_opencv": [[1, 0, -14.11], [0, 1, -3.29], [0, 0, 1]],
            "params": {"tx": -14.11, "ty": -3.29, "rotation_deg": 0.0, "scale": 1.0},
            "robust": "exhaustive", "n_points": 3, "n_inliers": 1, "rms_px": 2.92,
            "loo_rms_px": null, "warnings": ["minimal"]
          }
        },
        "p2/p2_2026-10-03_075948.jpg": {"size": [4000, 3000], "markers": {}, "stats": null, "transform": null, "reason": "no marker measured in both this image and the master"},
        "p2/p2_2026-10-24_115932.jpg": {"size": [4000, 3000], "markers": {}, "stats": null, "transform": {"model": "identity", "matrix": [[1,0,0],[0,1,0],[0,0,1]], "…": "…"}}
      }
    }
  }
}
```

- **All non-excluded images of every series**, the master with the identity. No
  transform: `"transform": null` with a `reason`. Images outside a series have no master
  and are left out (said in the export description).
- `dx, dy` = image − master, the same sign as the Epochs table; `residual_px` =
  `|H·(u, v) − (u_master, v_master)|`.
- The model actually fitted can be simpler than the one chosen (too few markers); the
  per-image `transform.model` says which.
- `docs/usage.md` gets a short "apply it" snippet: load the JSON, `H @ [u, v, 1]` for
  points, `cv2.warpPerspective(img, matrix_opencv, master_size)` for images. A test runs
  that snippet on a synthetic image.
- Python API: `api.coregistration(project, image_dir) -> dict` returns the same structure,
  for scripts that do not want a file.

## 9. Making the direction clear in the GUI

- **Settings → Matching → Image coregistration model**, help text: "The transform maps
  each image onto the master of its series: a point at (u, v) in the image is at
  H·(u, v) in the master. Warping the image with it removes the apparent
  displacement."
- **Robust fit** setting (§4), help text: what each method is, that `exhaustive` is
  meant for few markers, that `magsac` applies to the homography only, and that the
  same method is used by tracking.
- **Epochs table**: the column tooltips say what each dx/dy is. *Pt / Mean dx, dy*: marker
  displacement image − master. *Model dx, dy*: the same displacement as the model
  predicts it at the image centre (`inv(H)·c − c`). Both have the same sign, so they
  compare. A header note: "transform: image → master". The Model cell marks
  `"minimal"` and `"outlier_by_prior"` fits (§4.2). An "LOO" column next to RMS
  shows `loo_rms_px`.
- **Export tab** block description: direction, null for images without a transform, and
  a link to the usage doc.
- **Difference view** title: "image coregistered onto the master" (§6).

## 10. JSON or SQLite: JSON

Measured (`json.dumps` only, no disk write, matches synthetic):

| project | size | serialise |
|---|---|---|
| Belvedere after the p2 run (v1) | 0.58 MB | — |
| same, v2 one line per record | 0.39 MB | — |
| Belvedere, a match for every observation + 1,300 transforms | 1.5 MB | 33 ms |
| same images, 50 points | 23 MB | 470 ms |

JSON stays readable, diffable and hand-fixable. SQLite pays off at the last row, where every
autosave rewrites tens of MB, or with several writers. The criteria in
[PLAN_STORAGE.md](PLAN_STORAGE.md) holds. The v2 sections map 1:1 to tables when it
comes.

## 11. Steps

1. Commit the current uncommitted work (user).
2. `series.py`: robust methods (§4), the exhaustive estimator with MSAC, LO step and
   prior tie-break; `loo_rms_px`, `warnings`; `DRIFT_ROBUST` choices. Tests (§4).
3. `series.py`: fit image → master; `coregister(project, series) -> {image: Drift | None}`;
   `transform_params`, `to_opencv`, `marker_stats`. Tests (§3).
4. `project.py`: `Project.transforms`, `Point.corrected`, `settings.coregistration_robust`; v2 writer with one-line records; v1 + v2 reader;
   tracking drifts no longer written. Tests (§7).
5. `server.py`: refit on load / model change / marker edit; `series_detail` reads the
   stored transforms; tracking drifts in session memory only; `POST /api/project/drift-robust`
   and `--drift-robust` in the CLI (like the model); `corrected` set by `set_observation`
   when it replaces a match (§5).
6. `predict.py`: prediction through the master; tracking drift fallback.
7. `refine.py`: unchanged search logic; it uses the chosen robust method and stops
   writing `project.drift`.
8. Export format + `api.coregistration`; per-series files; test with the warp snippet.
9. Review fix (§5): scope reload after edits, picking a pending match. GUI texts,
   robust-fit setting and difference view (§9); docs: `docs/matching_guide.md` (definition,
   direction, conventions, validity near the markers), `docs/usage.md` (format v2,
   export, snippet); update the storage note.
10. Check in the browser on a scratch copy of `belvedere.json` (port 8792): v1 upgrades,
   Epochs table values unchanged, the difference view of a warped image shows no
   displacement at the markers, the export loads and its warp matches; a match corrected
   in epoch review mode leaves the list; the robust methods on the real p2 series
   (compare the inliers each method keeps).

## 12. Decided, and still open

Decided (2026-12-17):
- **dx, dy are not stored** in the project file; computed on the fly (Epochs table,
  export).
- **Stored coordinates rounded to 4 decimals** (0.0001 px); matrices at full precision.
- **Transforms only to the master**, in the project and in the export. Image → image
  transforms follow from §3 and are not exported. A "moving master" is a future idea,
  in [PLAN_MOVING_MASTER.md](PLAN_MOVING_MASTER.md); out of scope here.
- **A corrected measurement keeps only its corrected position.** The position the matcher
  proposed is dropped with the score and ratio.
- **Raw image coordinates only** (§1): the transform is never applied to stored points.
  The user transforms points or warps images afterwards with the exported transform.

Nothing open.
