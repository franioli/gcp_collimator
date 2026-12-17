# gcp-collimator: plan

Last revised 2026-12-04. Two parts: **A. Product plan** (what to build, in priority
order) and **B. UI plan**. Two features keep a detailed plan of their own:
[PLAN_MATCHING.md](PLAN_MATCHING.md) (template matching) and
[PLAN_FORMATS.md](PLAN_FORMATS.md) (interoperability with other software).
[TODO.md](TODO.md) is the short list of what to do next; it follows the priorities below.

---

# Part A. Product plan

## A.1 Where we are

Implemented and documented (`docs/usage.md`, `docs/matching_guide.md`,
`docs/matching_methods.md`, README):

- **Viewer and points:** 1 to 4 windows, plain images or COLMAP-oriented blocks;
  predictions, residuals, epipolar curves, same-zoom navigation; control and check
  points with per-group statistics; JSON project, CSV.
- **Template matching:** block and series modes (fixed camera over time, drift fit),
  ZNCC / orientation correlation / Wallis / CLAHE, sub-pixel, acceptance policy,
  review (single and multi-select), `match` command, Python API.
- **Interoperability:** Metashape (XML and reference text), import and export.
- **Quality:** per-point residuals (mean, RMS, largest), intersection angle with
  flags, CSV report with the control / check summary.
- **Project tools:** remove images from a project; copy a project's images, with a
  project file, to a new folder.
- **Display aids (display only):** brightness, contrast, gamma, histogram stretch,
  90° rotation.
- **Logging:** standard `logging`, level configurable, log panel in the app.

## A.2 Priorities

In order. The first four are in `TODO.md`.

### 1. Template matching: finish and validate (see PLAN_MATCHING.md)

It saves the most manual work. The engine, the review UI, the options panel, progress
and cancel are done (epipolar band search, plane warp, masks, template bank, back
check). What is left is listed, with its status, in PLAN_MATCHING.md ("Status and what
is still to do"). In short:

1. Click through the options panel in a browser (it is tested only at the server).
2. Choose the warp plane per point.
3. Re-triangulate with all matches and check their residuals.
4. Validate on real data (bank, masks, calibrated thresholds, sub-pixel accuracy, the
   "not found (border)" cases of the Belvedere series).
5. Single-click wide-baseline pairs: several measurements or a feature matcher, or
   document it as a limit.
6. Review aid (template and match crops side by side) and a job model shared with the
   bundle adjustment (A.3).

### 2. Interoperability with other software (see PLAN_FORMATS.md)

Round 2: OpenDroneMap `gcp_list.txt`, Ames Stereo Pipeline `.gcp`, MicMac v2 (MMVII).
For each, start from a real file or the official format description, as was done for
Metashape, and decide how check points are written (PLAN_FORMATS section 4; the CSV
`check` column is still to do).

### 3. More orientation sources

Today only COLMAP gives predictions. Each source is one class implementing the
`Orientation` protocol:

- **Metashape camera XML** (frame model, Brown distortion): start a project from a
  Metashape orientation.
- **OpenCV calibration (K, distortion) + poses CSV** (omega / phi / kappa or
  quaternion).
- **Sim3 to the world frame** (`--sim3 file`), or estimated on the fly from the points
  measured in 2 or more images with world coordinates (Umeyama), so that predictions
  from world coordinates work on non-georeferenced models.

### 4. Packaging and publishing

PyPI package (name, version, classifiers, licence), extras (`[match]`; optional
`pycolmap_ba[collimate]` pulling this package), CI (tests, ruff, mypy on the supported
Python versions), changelog, README quickstart, a clean-install smoke test.

## A.3 Possible future (not in TODO.md)

Each of these is useful but not needed for a first release.

### Re-run the bundle adjustment with control points (real check statistics)

Why: the control / check summary only groups numbers. The check points are
triangulated against a reconstruction adjusted without them *or* with them, and the app
cannot tell which. A real accuracy estimate needs the adjustment run with the control
points as constraints and without the check points, then the check points compared with
their surveyed coordinates.

Feasible with little new code: the sibling project `pycolmap_ba` provides
`run_bundle_adjustment(reconstruction, markers=MarkerConstraints(...))`
(`core/bundle.py`, `core/gcp.py`). `MarkerConstraints` takes observations
(`image_name, marker_name, u, v`), world coordinates, `control_names` (the markers
**not** listed become check points), `sigma_px`, `sigma_m`; these are what the
collimator's CSV exports hold. The result `BundleResult.marker_xyz` gives the adjusted
coordinates of every marker; check error = `marker_xyz[p] - p.world`.

Design:
- Optional extra `[ba]` (git/path source, Python 3.12 to 3.14, numpy 2, pyceres, pycolmap
  4.2 or newer). Imported lazily; the core install and Python 3.10 support stay unchanged.
- Run in a **subprocess** (`python -m gcp_collimator.adjust`), not in Flask: it takes
  seconds to minutes, can crash in native code, and must be cancellable. Start with
  `POST /api/adjust`, poll `GET /api/adjust` (idle / running / done / failed, log tail),
  `DELETE` cancels.
- **Never touch the user's reconstruction:** work on an in-memory copy; saving the
  adjusted model is an explicit option.
- Control = points with world coordinates and `check == False`; check = `check == True`.
  Refuse with fewer than 3 control points or no check point.
- Results per point (3D, horizontal, vertical, reprojection) and per group (RMS, max);
  shown in the summary table with a switch "current model / adjusted", marked stale when
  points change. Cached in the session, not in the project file.
- Tests with a tiny synthetic reconstruction and a stub solver (no pyceres needed).
- Risks: pyceres wheels on the target machines; run time on large reconstructions; the
  result depends on the sigmas, so they are shown next to the numbers.

### Project storage: from JSON to SQLite

Not urgent: the project is one JSON file, rewritten atomically on every edit, with a
`.json.bak` from the start of the session. It is readable, diffs well, and has a
`version` field (format 2 since 0.3, one record per line: see PLAN_COREGISTRATION.md section 7).
The Belvedere project (3 points, 1,035 images, 527 matches) went from 596 KB (format 1) to
335 KB (format 2 without transforms) and 815 KB with 1,034 stored transforms.

What would hurt (estimates, to be measured on a real project): matches and drift
dominate the size and every edit rewrites all of it. 50 points over 250 images is ~12,500
matches, ~5 MB per save (fine); 500 points over 1,000 images is hundreds of MB (laggy).
No incremental writes, no partial reads, one writer.

**Start when** a project file passes ~20 MB, saving is slow, or several people need one
project. Two steps; the first may be enough:
1. **Still JSON:** matches and drift can be regenerated, so move them to a sidecar file
   (`<project>.matches.json`) or write them compactly. A project without the sidecar
   still loads.
2. **SQLite** (standard library, one file, atomic, incremental writes): tables `meta`,
   `sources`, `points`, `observations`, `matches`, `drift`, `masters`,
   `excluded_images`; an edit is one `INSERT` / `UPDATE`. JSON stays as the interchange
   format (`--export` / `--import`); the software exports do not change. Migration is an
   explicit `gcp-collimator convert PROJECT.json`, the JSON left untouched. Not HDF5 or
   Parquet: they suit arrays, not records edited one at a time. Tests: JSON → SQLite →
   JSON round trip, a failed write keeps the previous state, autosave on both backends.
   Risks: two backends to maintain; `.bak` becomes a copy of the `.db`; no hand editing,
   hence the JSON export.

### Per-point accuracy

Surveyed points rarely share one accuracy (GNSS fix vs total station, height vs plan).
- Model: `Point.sigma: float | list[float] | None`, the 1-sigma of the world
  coordinates in metres (scalar or `(sx, sy, sz)`); optional `"sigma"` key in the project
  JSON, written only when set. UI: an editable column in the Points table.
- Formats: Metashape XML `sxyz` on `<reference>` (verified), ASP three sigmas per line,
  world CSV optional columns; ODM has none.
- Bundle adjustment: per-marker `sigma_m` (today one value for all markers).
- Not now: accuracy of the image measurements per observation.

### Large images and formats

TIFF / RAW: server-side conversion to cached JPEG / PNG with Pillow (16-bit → 8-bit
stretch) keeping the pixel grid. A tiled pyramid (Deep Zoom style, generated on first
open) if loading gets slow (above ~50 MP or on slow networks).

### Undo and read-only mode

Undo of the last N edits; a read-only mode for looking at a project without risk.

### More display aids

Magnifier loupe at the cursor (x4 nearest neighbour); toggle the labels of the other
points; marker size.

### Link zoom around the mouse (experimental)

The option "around the mouse" zooms the other windows around the same offset from the
selected point as the mouse has in the zoomed window. It is right only near that point:
it does not move the other windows to the true position of the mouse in their images.
Tried on the 16/10 model and dropped: the ray through the cursor cut at a depth was
wrong by 100 to 3000 px and invisible in ~40 % of positions; a local affine fit through
the tie points was good where they are (median 16 px) but declined for all four targets
and ~85 % of a coarse grid. Next step: find the real position by local matching (ZNCC of
the patch around the cursor, searched around the affine / offset guess), with the same
engine as the template matching. Make it the default only once it works.

### Rerun as a second front end (visualization)

Evaluated 2026-12-04 against Rerun 0.45 (docs: `rerun.com/docs/viewer/extend/callbacks`,
`.../integrations/embed-web`, `.../development/roadmap`).

Why it fits: the backend has no Flask dependency. `api.py`, `project.py`,
`predict.py`, `orientation.py`, `matching/` and `interop/` do the work. `server.py`
(~850 lines) is a thin JSON layer, and `static/app.js` (~2300 lines) only draws and
edits. A Rerun front end calls the same functions that `/api/state` calls
(`point_stats`, `predict_point`, the `Project` dataclasses). The backend does not change.

What Rerun can and cannot do (0.45):
- **Logging (Python → viewer) is mature:** encoded JPEG images, `Points2D` / `Points3D`
  with labels and colours, `Arrows2D` / `Arrows3D`, `LineStrips2D`, `Pinhole` +
  `Transform3D` cameras (the 2D views show the 3D points projected), `Scalars` over a
  timeline, and blueprints for 1 to 4 linked views. Native viewer, web viewer or `.rrd` file.
- **Events (viewer → Python) are limited:** `selection_change` (entity path, instance,
  view, `position`) and time events, only in the **web viewer (JS)** and the **Jupyter
  notebook widget**. The native viewer sends nothing back. `position` is documented only
  as "the 3D position of the selection". Whether a click on an image gives its pixel
  coordinate is not documented: test it first. No drag, no custom keys, no buttons or
  forms. The roadmap lists "user widgets and callbacks into Python from the native
  viewer" as missing, and "custom data annotation tools" as longer term.
  `rerun.experimental.ViewerClient` can drive a running viewer (blueprint, time,
  selection, screenshots), but it is experimental.

Three levels, by effort:

1. **Read-only inspection, in addition to Flask (recommended; ~1 to 2 days, ~300 lines).**
   New module `rerun_view.py`, a CLI command
   `gcp-collimator rerun PROJECT [--save out.rrd]`, and an optional extra `[rerun]`
   (lazy import, like `pycolmap`). It logs:
   - the COLMAP block in 3D: cameras as `Pinhole` + pose, from
     `ColmapOrientation.reconstruction`, and sparse points;
   - control and check points: surveyed and triangulated, with the error vector as
     an arrow, coloured by group and by residual / intersection-angle flags;
   - per image: measurements, predictions, residual arrows, epipolar curves
     (`ImageStatus`);
   - series mode on a time axis: image sequence, fitted drift and match scores as
     `Scalars`, status per frame.
   The Flask app has no 3D view and no plot over time, so this level adds what it lacks.
   It also works on a projects folder without starting the server.
   Optional: an "Open in Rerun" button that calls the same function from the server.
2. **Rerun web viewer inside the Flask page (~1 week).** `@rerun-io/web-viewer` in a
   pane next to the canvases, fed by `rr.serve_grpc` from the Flask process (CORS
   allow-list). Selecting a point in 3D selects it in the Points table through
   `selection_change`, and the reverse uses the experimental `setTime` / selection
   API. Edits stay in the canvas viewer. Cost: the JS package must match the Python
   SDK version, an experimental API, and memory (2.5 GB default limit in the browser).
3. **Rerun instead of the Flask app (not now).** Collimation is editing: click to place
   a point, sub-pixel adjust, Y / X review, N / P navigation, editable tables,
   import / export dialogs, tone filters. None of these is possible in the native viewer.
   In the web viewer or notebook only selection events exist, so every control would
   still need a host page or notebook around the viewer, which rebuilds the Flask app in
   another host. Revisit when Rerun ships user widgets or annotation support.

Checks before level 1: the pixel convention (COLMAP puts the first pixel centre at
(0.5, 0.5); log a point there and check it sits on the first pixel); the size of
the `.rrd` for a 248-image series (log encoded JPEGs, not decoded arrays). Tests: build
the log for a small synthetic project into an in-memory recording and check the
entity paths and counts; no viewer needed.

### Matching extras (see PLAN_MATCHING.md section 9)

GPU backend and learned matchers (`[match-gpu]`, torch + kornia); sub-pixel refinement
of a single click against a target model (checkerboard, circle, cross).

### Moving master for long series

Today every image of a series is coregistered to one fixed master
([PLAN_COREGISTRATION.md](PLAN_COREGISTRATION.md)). Over a long series the scene
changes: snow, light, a glacier that moves. Images far in time from the master may then
match it poorly, while their neighbours in time would match well.
- **Idea:** coregister each image to a nearby reference (the previous image, or a
  master per period). Reach the series master by chaining the transforms:
  `H_I→M = H_R→M · H_I→R`.
- **Cost:** errors add up along a chain, so a long chain drifts. Ways to limit it: chain
  only between periods (a few masters), or fit all transforms of a series together so
  they stay consistent around loops.
- **Start when** templates from the master fail on images far from it in time and
  several masters per series are needed.
- **Open:** how the references are chosen (by time, by match quality); how the export
  shows a chained transform and its accumulated uncertainty.

---

# Part B. UI plan

Done since the first plan, besides the phases below: the left panel in named blocks
(Project, Import, Points, Images, Series, Review, Export, Help) and a viewer in named
blocks (toolbar, image windows, status bar, log panel); sortable and resizable table
columns; resizable side panel and log panel; review with multi-select and quick
accept / reject (Y / X, next image); Canc removes the selected images or points (asks
first); Ctrl+A in the active table; export cards (points, quality report, images).

| Phase | Status | Content |
|---|---|---|
| 1. Consistency and visual cleanup | **done** | Section spacing, labels, control heights; one pattern for settings rows and action buttons; compact helper texts. |
| 2. Workflow clarity | **done** | Done: panel order follows the flow (Project, Import, Points / Images, Series / Review, Export); "next step" hints in empty states. Rarely used options moved into collapsible **Advanced settings** (project mode / CRS) and **Matching options** (policy, rejected before). |
| 3. Feedback and interaction quality | **done** | Loading / disabled states for long actions; status and error messages; log panel; button copy and tooltips. |
| 4. Accessibility and keyboard UX | started | Done: accessible names for the blocks, toolbar role. Visible focus ring; names for tables, lists, inputs and icon-only buttons; `aria-pressed` on the window buttons; Tab and Space no longer hijacked from focused buttons; **Keys ?** button and `?` key open the guide; key hints in the review tooltips. Open: keyboard access to table rows. |
| 5. Responsiveness and density | started | Done: resizable side panel, log panel and columns; table heights. Narrow widths: toolbar wraps and drops group labels below 1000 px; below 720 px the side panel stacks above the viewer and windows stack vertically. Open: readability of dense areas. |
| 6. Viewer toolbar and settings | **done** | Toolbar for quick per-image actions (previous / next, zoom group, enhance, rotate); global options in the **Viewer settings** dialog; shortcuts (N / P, PgUp / PgDn, F, 1, C) stay the fast path. |

Deferred: collapsible or minimizable viewer windows (per-window collapse with quick
restore); a custom number of windows (more than 4) with a dynamic grid.
