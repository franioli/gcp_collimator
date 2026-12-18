# GCP collimator: usage guide

How to measure ground control points (GCPs) and other manual points on images with
the app, from the browser and from the command line. Finding the points
automatically in other images (template matching) has its own guide:
[matching_guide.md](matching_guide.md).

Contents: [1 Install](#1-install) · [2 Concepts](#2-concepts) ·
[3 Start the app](#3-start-the-app) · [4 The GUI](#4-the-gui) ·
[5 Workflows](#5-workflows) · [6 Keys](#6-keyboard-and-mouse) ·
[7 Import and export](#7-import-and-export) · [8 Command line](#8-command-line) ·
[9 API](#9-api-placeholder) · [10 Project file](#10-the-project-file) ·
[11 Troubleshooting](#11-troubleshooting)

---

## 1. Install

Requires Python 3.10 or newer. Extras:

| Extra | Needed for |
|---|---|
| `colmap` | predictions from a COLMAP reconstruction (pycolmap) |
| `match` | template matching (OpenCV), see the [matching guide](matching_guide.md) |

```bash
uv tool install ".[colmap,match]"     # recommended: a global `gcp-collimator` command
# or
pip install ".[colmap,match]"
gcp-collimator --help
```

Omit an extra you do not need: plain images work with neither.

## 2. Concepts

- **Project file.** One JSON file (default `./collimation.json`) is the working file.
  Every click, move and deletion is saved to it immediately; a `.json.bak` copy of
  its state is made each time the app is launched. It remembers the image folder,
  the reconstruction and the georeferenced flag, so `gcp-collimator project.json`
  resumes a session by itself.
- **Points.** A point has a label, optional **world coordinates** (X, Y, Z, from a
  survey) and **measurements**: one pixel position per image. World and image
  coordinates come from different sources and are loaded from separate files.
- **Control and check points.** Control points constrain a later adjustment; check
  points are held out and only measure its accuracy (drawn in purple).
- **Pixel convention.** COLMAP's: the origin is the top-left *corner* of the
  top-left pixel, whose centre is (0.5, 0.5). The files and the app use it
  everywhere.
- **Plain, block and series projects.**
  - *Plain*: images only, you click every point in every image.
  - *Block*: images oriented by a COLMAP reconstruction; the app predicts where
    each point should appear in the other images.
  - *Series*: images of **one fixed camera at several epochs**, one folder per
    camera (`p2/…`, `p3/…`); no orientation needed. A series project shows an
    extra *Series* tab.
  - The type is *auto* (series if a sub-folder has two or more images) unless set in
    Settings → Project or with `--project-type auto|series|block` on the command line;
    it is saved in the project.
- **Matches.** Points found by template matching are kept apart from your
  measurements until you accept them: see the [matching guide](matching_guide.md).

## 3. Start the app

```bash
gcp-collimator                          # empty session; load everything from the app
gcp-collimator gcps.json                # resume a project
gcp-collimator path/to/images --project gcps.json            # new project on a folder
gcp-collimator path/to/images --reconstruction path/to/sparse \
    --world gcp_world.csv --observations gcp_images.csv --project gcps.json
```

The browser opens on `http://127.0.0.1:8765/`. On a remote machine or in Docker use
`--host 0.0.0.0 --no-browser` and publish or tunnel the port
(`ssh -L 8765:localhost:8765 host`). The app has no authentication: keep it on
localhost or a trusted network. Options given on the command line override what the
project remembers.

## 4. The GUI

The window is made of named blocks. The names are used in this guide, in the
tooltips and in the page (`data-block` attribute of each region):

```text
+------+----------------------+-------------------------------------------+
| RAIL | SIDE PANEL           | VIEWER                                    |
|      |  Project bar  ▾      |  Toolbar  (image ‹ › | zoom | rotate,     |
|Points|  one panel at a time:|            Auto tone, sliders | windows)  |
|Match |   Points: points +   |  Image windows (1 to 4, one is active)    |
|Export|           images     |  Hint line (what to do next)              |
|      |   Match:  matching,  |  Status bar (x, y | zoom | message | Log) |
|      |           series,    |  Log panel (opened from the status bar)   |
|Sett. |           review     |                                           |
|Help  |   Export             |                                           |
+------+----------------------+-------------------------------------------+
```

With no images loaded, the viewer shows a **start screen**: *Open project…*,
*Load images…* and the recent projects of this browser (× removes one from the list;
the file is not touched).

The **rail** on the far left switches the side panel: **Points**, **Series** (called **Match** without series; only
when template matching is installed, the `[match]` extra; a yellow badge counts the
pending matches) and **Export**; at the bottom **Settings** and **Help** (also `?`).

The **project bar** at the top of the side panel shows the project name, the number
of images and whether they are oriented. Its **Project ▾** menu holds:

| Item | What it does |
|---|---|
| *Open project…* | loads a project `.json` (images, reconstruction, markers). It becomes the working file. |
| *Load images…* | image folder on the machine running the server; nothing is copied. |
| *Load reconstruction…* | COLMAP sparse folder, with the *georeferenced* option, or remove it. |
| *Import markers…* | world CSV (before the import, the markers whose coordinates would change are listed, and you confirm: nothing is written on cancel), image-coordinates CSV, another project, or a file from other software; options: match regex, replace existing. |

The menu also shows the loaded folders and where the project is autosaved.

The **side panels** (drag the bar next to the side panel to resize it, double-click
to reset; drag the right edge of a column heading to resize a column, double-click
it to reset the table's columns; the tables have a grip at the bottom edge to make
them taller):

| Panel | What it does |
|---|---|
| **Points** | Add a point by label (empty label, or the **+** key: the next number of the active point's series, e.g. `gcp.027`); table with **Reproj px**, **Max px** and **Angle°** (red: residual above 3 px, amber: intersection angle below 10°, which also colours the point name), the world coordinates **X**, **Y**, **Z** (double-click one to type `X Y Z` for the point; empty clears them; they are kept without a reconstruction and exported with *world-csv*) **World m**, the number of **Projections** (images where the point is measured) and **Pend.** (pending matches, last); filter control / check points; summary per group. Columns that mean nothing for the loaded data are hidden: the residual and angle columns without a reconstruction, World m without a georeferenced one, Pend. without matching. Below, the **Images** table of the active point: state (measured, predicted, epipolar line, pending), **Markers** (points measured in the image) and **Resid px**. Click a heading to sort (again to reverse); N / P and Ctrl+click follow this order. Select images and press Del, or *Remove … from project*, to take them out of the project: the files stay on disk, their measurements, matches and series master are dropped (asks first; cannot be undone). |
| **Series** / **Match** | A workspace for **one series** at a time, chosen at the top (a project with an oriented reconstruction also lists *Oriented images (block)*; the scope follows the active image). *Set current image as master* sets the epoch where templates are cut. *Template matching*: **R** finds the active point in the current image; *Track selected points…* and *Track all points…* find points in every image of the series; progress and *Cancel* while a run goes on; the options are behind the wrench button of the box, or in Settings → Matching, in groups (Matcher, Review, Series projects, Block mode). *Points in this series* (reference image, measured, pending, rejected; click selects, as in the Points tab) and *Epochs* (per image: markers, pending, match score and ratio, the displacement of the selected point and of all markers from the master, and the transform of the image to the master with its *Pts*, *RMS* and *LOO*; each column is explained in the [matching guide](matching_guide.md#the-epochs-table), and the model and robust fit are chosen in Settings → Matching); sort by any heading; PgUp / PgDn step through them; Ctrl / Shift+click select, *Select without markers* selects the epochs with no point measured, *Remove … from project* or Del takes the selected images out of the project, as in the Images table; *Remove <point> from N epochs* removes the selected points' projections, measurements and matches, in the selected epochs, and *Remove all projections* under *Points in this series* in every image of the series; both ask first and keep the points and their world coordinates). *Review*: the pending matches of this series, **by point** (the active point in all epochs) or **by epoch** (all points in the active image, e.g. *Accept all of this image*); accept / reject one, the selected ones (Ctrl / Shift+click, Y / X) or all; correcting a match by hand turns it into a measurement. *By point* lists the pending matches of the selected point only; the Epochs *Pend.* counts all points, so an empty list with a non-zero *Pend.* means they belong to other points. A target that was not found shows as *predicted (series)* in the Images table (see the [matching guide](matching_guide.md#5-reviewing-the-matches)). Images of a series carry a coloured tag in the Images table and the window headers; the *series* filter above the Images table limits it (and N / P) to one series. See the [matching guide](matching_guide.md). |
| **Export** | *Markers and coordinates*: one block per software (gcp-collimator: image and world coordinates as CSV; Metashape: markers XML with both, reference text with world coordinates only) with one button per export. Each button names its file in its tooltip. The *Settings* button of the box opens the export choices: for *Image coordinates (CSV)* the *Columns* (a checklist with arrows to reorder; the default is `image_name, marker_name, u, v`, the pycolmap_ba layout, and the others you can add are `X, Y, Z` the marker's world coordinates, `type` control or check, `series`, `source` manual, match or corrected (a match corrected by hand), and `score` of an accepted match), then the *Sort by* (image, then marker, or marker, then image); and *one file per series*. A file with the first four columns reads back in whatever their order. A format declares such choices with `FormatOption` and they appear in the same panel. A format registered with another `software` gets its own block. In a series project, the *one file per series* checkbox writes one file per series, named `<name>_<series>.<ext>` (`_p2`, `_p3`, …) after the name you choose; each file keeps that series' measurements and all the points' coordinates. The checkbox is grayed out in block projects. *Image coregistration (JSON)* (a gcp-collimator export, one file for the project or one per series): the transform of **every image** of every series to its master, for programs (see [apply the transform](#apply-the-coregistration-transform)). *Quality report*: a CSV with one row per point (images, residual mean, RMS and largest, intersection angle, world error, flags) and the control / check summary. *Images*: *Copy images…* copies the images still in the project to another folder (sub-folders kept, originals untouched), optionally with a project file holding the markers of those images: a new project without the removed images. *Move removed images…* moves the files of the images removed from the project (by hand or by quality) to another folder, sub-folders kept, never overwriting; they then leave the removed list, so moving them back brings them back into the project. |

**Settings** (rail) has four tabs:

| Tab | Options |
|---|---|
| Project | project type (auto / series / block); project CRS (shown when the project has world coordinates or a georeferenced reconstruction; names the X, Y, Z values; written by the formats that carry it). |
| Viewer | linked zoom (*around the selected marker*: selecting a marker or an image centres the windows on it, default for block projects; *around the mouse offset*, experimental; or *off*, the view does not change, default for series projects; also in the toolbar, *Link zoom*, which shares the setting); show only the images that may see the point; keep the ground scale across focal lengths (the last two need a reconstruction). |
| Display | brightness, contrast, gamma, histogram stretch; display only. |
| Matching | method, policy, existing matches, re-track measurements, template warp, search band, back-check limit, template bank, masks folder (see the matching guide). Only with the `[match]` extra. |

The **viewer** shows 1 to 4 images at once (buttons on the right of the toolbar, or
**L**). Each window has its own zoom and position; the active window (blue frame)
takes clicks and N / P. In the Series tab, changing image keeps the zoom and place by default, so the epochs can be compared; Settings → Viewer → *Series tab: when changing image* centres on the selected point instead. **B** puts the master of the active image's series in another
window, to compare it with the active image (in the Series tab's epochs and points, the same
epoch can be opened with its master beside it). The **hint line** at the bottom of the windows says the state
of the active point in the active window and the keys for the next step.

The **status bar** under the windows shows the image coordinates of the cursor, the
zoom of the active window and the last message. Its **Log** button (with a ⚠ count of
warnings and errors) opens the **log panel**, which lists what the program does:
imports, matching runs (start, end, counts, problems), exports and errors, one line
each, newest at the bottom. *show* chooses the lowest level displayed (DEBUG, INFO,
WARNING, ERROR; this does not change the terminal), *follow* keeps the last line in
view, *Clear* empties the panel (not the terminal). The terminal shows the same lines
on its error stream at the level given with `--log-level` (default INFO). Drag the bar
above the open panel to change its height (double-click to reset).

**Marker colours:** green cross = measured (red if its residual exceeds 3 px);
orange circle = predicted; dashed cyan = epipolar curve; yellow dashed ring = a match
waiting for review; purple = check point; grey = other points.

**The Images table** shows the bare image name (no folder, no extension); hover for
the full path. Click opens the image in the active window; **Ctrl+click** and
**Shift+click** select several images, which then fill the windows in table order.

## 5. Workflows

### A. Plain images (no orientation)

1. Start with the image folder: `gcp-collimator path/to/images --project gcps.json`,
   or *Load images…* in the app.
2. *Import markers…* to load world coordinates, and earlier measurements if you have them,
   or add points with *Add*.
3. Select a point and click it in each image. A point is placed with one click;
   once measured, a stray click cannot move it (section 6).
4. *Export* (CSV or another format). Everything is autosaved.

### B. Oriented images (block) with predictions

1. Load the images and the reconstruction (*Load reconstruction…*, or
   `--reconstruction`). Tick *georeferenced* only if the world coordinates are in the
   reconstruction's frame: then a point is predicted from its world coordinates
   before any measurement.
2. Select a point. The app predicts it in the other images: **triangulated** (two or
   more measurements, with a residual per measurement that exposes bad clicks),
   **world** (georeferenced), or **depth** (one measurement: a guess along the
   epipolar curve). The orange circle is the prediction; **Space** accepts it as the
   measurement. Opening another image keeps the zoom and centres on the prediction.
3. Look at **Reproj px** and **World m**: values above 3 px are red. Mark check
   points with **T** or the *Chk* column, then read the per-group table.
4. To find points automatically in the other images, see the
   [matching guide, block project](matching_guide.md#3-block-project-oriented-images).

### B2. Oriented images from Metashape (COLMAP export)

The app reads COLMAP models only, so an aligned Metashape block is used through a
COLMAP export of its cameras. The Metashape XML camera file is not read.

1. **Export the cameras.** In Metashape: *File > Export > Export Cameras*, format
   **COLMAP**, file `colmap/cameras.txt` in a new folder. Metashape writes
   `colmap/sparse/0/` (`cameras.txt`, `images.txt`, `points3D.txt`) and copies the
   images to `colmap/images/`. Only aligned cameras are exported. The sparse tie
   points give the depth range that single-measurement predictions need.
2. **Restore the image names.** Metashape names the exported images
   `<name>_<N>.jpg` (for example `01_Camera1_0.jpg`), while the project uses
   `01_Camera1.jpg`. The app matches names exactly, so without this step no image
   is oriented. Run the script from the repository, with the folder that contains
   `sparse/0` and the project's image folder:

   ```bash
   uv run python scripts/metashape_colmap_names.py colmap/ path/to/images
   ```

   It rewrites `colmap/sparse/0/images.txt` only. It renames a name only when the
   name without `_<N>` exists in the image folder, so other names are left alone.
   Run it again after every new export, because the export overwrites the file.
3. **Load the orientation.** *Load reconstruction…* (or `--reconstruction colmap/sparse/0`),
   with the **original** image folder, not `colmap/images/`. The app reports how many
   images are oriented; it should be all of them.
4. **Georeferenced.** Tick *georeferenced* (or `--georeferenced`) only if the world
   coordinates are in the same frame as the Metashape chunk: then points are
   predicted from their world coordinates before any measurement. Check it: for
   points measured in several images, **Reproj px** should be a few pixels or less.
   If it is large, the frames differ: untick the option.

Notes:

- **Camera model.** The model written to `cameras.txt` is what Metashape could
  express in COLMAP form (see the `MODEL` column). Metashape's frame model can carry
  parameters that COLMAP's models do not (for example the skew terms B1 and B2 and
  the higher-order distortion coefficients). Judge the export by the reprojection
  residuals, not by the file alone.
- **Changing the alignment** in Metashape means exporting again and running step 2
  again.

### C. A fixed camera over time (series)

Images in one folder per camera (`p2/…`). Measure the points in one epoch, then find
them in the others: [matching guide, series project](matching_guide.md#4-series-project-a-fixed-camera-over-time).

### Filter the images by a point

The Images table (Points view) and the Epochs table (Series view) have a **point** filter, like
Metashape's *Filter Photos by Markers*. With a point selected, choose *point measured* (a manual
measurement or an accepted match), *match waiting for review*, *match rejected*, *point not measured*
or *all images*; each option shows its count. Only those images are listed, **N** and **P** step
through them, and **Ctrl+A** selects them all: for example to remove the point from the images where
its match was rejected, or to review the pending ones. The filter follows the active point and is
shared by the two tables.

### C2. Find the poor images first (series)

Fog, blur, haze, low light and washed-out frames are useless for tracking and coregistration.
**Series tab, Epochs: Assess quality** measures every image of the series (a few seconds per
hundred 24 MP images, no model or training) and scores each one against the **other images of the
same series**: 0 is a typical image of that camera, negative is worse. The **Quality** column shows
the score (red below the threshold; hover for the reason: blurry, low contrast, hazy or foggy, flat,
dark or washed out) and sorts, so the worst images come first. Look at them, then **Remove below
threshold…** takes the ones under the threshold out of the project (the files stay; their
measurements and matches are removed, see *Remove from project*), or tick *remove them right after
assessing*. The threshold (*reject below*, default -1.5) is saved in the project.

From the command line: `gcp-collimator quality PROJECT` (the scores of every image, the worst ones
listed), `--reject-below -1.5` (list the candidates), `--apply` (remove them), `--series p2`.

How it works: seven statistics per image (blur from the Laplacian energy of 64 px blocks, local
contrast, dark channel as a haze measure, 1-99 % luminance range, clipped shares), each normalised
by the median and MAD of its series; the score is the mean of the two lowest of sharpness, contrast,
haze and range. The statistics are stored in the project file (`series.<key>.quality`); the score
is computed from them when needed.

**Reading the score.** It is relative: with a series that contains bad images the threshold -1.5
flags the clearly poor ones, but on a series already cleaned of them it still flags its worst few
per cent, so inspect the lowest ones before removing. A series where most images are bad has no
good "typical" image to compare with. On the 707 Belvedere images (270 excluded by eye for quality,
437 kept) the score separates them with AUC 0.82-0.90 per series, and -1.5 flags 48-61 % of the bad
ones and 1 % of the good ones. It is a cheap pre-filter, not a classifier; a model trained on
labelled images (the separate `iqclass` project) would be more accurate but needs labels.

### D. Resume

`gcp-collimator gcps.json`, or *Open project…*. If a stored folder has moved, the
project still opens with a warning; re-point it with the import buttons.

## 6. Keyboard and mouse

| Key | Action |
|---|---|
| click | place the active point (when not yet measured in this image); on its marker: pick it |
| drag | pan; with a picked marker, move the marker (saved on drop) |
| wheel | zoom |
| M, Esc, right-click | pick the marker in this window (M again: release) / release or cancel a drag |
| N / P, PgDn / PgUp | next / previous image in the active window |
| Tab / Shift+Tab | next / previous window |
| L | cycle the number of windows (1 to 4) |
| J / K | next / previous point |
| + , Insert | add a new point, numbered after the highest label of the active point's series |
| T | toggle control / check point |
| Space | accept the prediction as the measurement |
| Del | in the Points table: delete the selected points; in the Images table: remove the selected images from the project (the files stay); elsewhere (viewer): delete the measurement in this image. Table actions ask first; a click in the viewer gives Del back to the measurement |
| Shift+Del | delete the selected points, or the active one (asks first) |
| Ctrl+click, Shift+click | select several points (Points table) or images (Images table) |
| Ctrl+A, Esc | select all the points shown (or all the images, when the Images table was clicked last) / clear the selection; with one point selected, Esc or Ctrl+click on it deselects it (no active point) |
| arrows | nudge the measurement 0.1 px (Shift: 1 px) |
| A | stretch each image to its histogram (display only; the *Auto* button) |
| , / . | turn the active window 90° counterclockwise / clockwise (display only) |
| F / 1 | fit the image / zoom 1:1 |
| C | centre on the active point |
| **R** | find the active point in the current image by template matching |
| **Y / X** | accept / reject the pending match of the active point in this image, then show the next image waiting for review (the checkbox in the *Review* panel, on by default). With several entries selected in the Review list, all of them are decided |
| **]** / **[** | go to the next / previous image with a pending match of the active point, without deciding |

A measured marker is moved only after being **picked**: click on it (or press M), then
drag. It stays picked until you click elsewhere, press Esc, right-click or press M.

## 7. Import and export

**Import** (*Import markers…*, or `--world`, `--observations`, `--import`): rows for images
that are not loaded are skipped, and the result says how many. Images are matched by
name, then by file stem (so a CSV with `cam01.jpg` fits `p2/images/cam01.JPG`). Only
missing measurements are added unless you choose to replace.

**Export** (*Export…*, or `--export-csv`, `--export`):

| Format | Carries | Use |
|---|---|---|
| `markers-csv` | image coordinates (`image_name,marker_name,u,v`) | pycolmap_ba `MarkerConstraints.observations` |
| `world-csv` | world coordinates (`marker_name,X,Y,Z`) | pycolmap_ba `MarkerConstraints.xyz` |
| `metashape-xml` | world + image coordinates | Metashape: File > Import > Import Markers |
| `metashape-txt` | world coordinates | Metashape: Reference pane > Import |
| `coregistration-json` | the transform of every image of every series to its master (image → master), with the markers and their displacements | a program that transforms points or warps images ([how](#apply-the-coregistration-transform)) |

Metashape XML: cameras are matched by label (the image name without extension);
importing **replaces all markers of the chunk**; without a CRS in the file the chunk
CRS is reset to Local, so give the CRS as **WKT** (`--crs`, or the field in the Export
panel); check points are written as disabled references. Only manual measurements and
accepted matches are exported: pending and rejected matches never are.

## 8. Command line

```text
gcp-collimator [source] [options]          the app (browser)
gcp-collimator match PROJECT [options]     template matching without the browser
gcp-collimator format PROJECT [--check]    rewrite a project file in the current layout
gcp-collimator transform PROJECT --mask SERIES=FILE ...   estimate the image -> master transforms from image features
```

| Option | Meaning |
|---|---|
| `source` | image folder (new session) or project `.json` (resume) |
| `--project FILE` | project JSON, the working file (default `./collimation.json`) |
| `--reconstruction DIR` | COLMAP sparse model: enables predictions |
| `--georeferenced` | world coordinates are in the reconstruction frame |
| `--world CSV` | label, X, Y, Z to import |
| `--observations CSV` | image, label, x, y to import (only missing ones are added) |
| `--overwrite-observations` | imported measurements replace existing ones |
| `--match-regex RE` | match imported observations to images by the first group, e.g. `'^([^_]+)_'` |
| `--import FILE --import-format NAME` | import a file of other software |
| `--export FILE --export-format NAME` | write the project in another format and exit |
| `--export-csv FILE --csv-style markers|world` | write a CSV and exit |
| `--crs STRING` | CRS of the world coordinates (WKT, `EPSG:xxxx`, PROJ) |
| `--drift-model MODEL` | series: the coregistration model (`auto`, `translation`, `similarity`, `homography`); saved in the project |
| `--drift-robust METHOD` | series: how the fit ignores wrong markers (`exhaustive`, `ransac`, `lmeds`, `magsac`, `least_squares`); saved in the project |
| `--host`, `--port`, `--no-browser` | server options (default `127.0.0.1:8765`) |
| `--log-level LEVEL` | `DEBUG`, `INFO` (default), `WARNING` or `ERROR`; also `GCP_COLLIMATOR_LOG_LEVEL`. The log goes to stderr, results to stdout |
| `--log-file FILE` | also write the log, with the date, to this file |

Examples:

```bash
gcp-collimator gcps.json --export-csv gcps.csv                  # final export, no UI
gcp-collimator gcps.json --export gcp.xml --export-format metashape-xml --crs "$WKT"
```

Notes: `--export-csv` and `--export` write the file and exit; they do not create a
project file, so a new project is created by running the app (or the Python API). The
options of `gcp-collimator match` are in the [matching guide](matching_guide.md#6-parameters).

## 9. API (placeholder)

> **To be written.** The Python API (`import gcp_collimator as gc`) and the HTTP API
> of the app (`/api/...`) exist, but have not been tested by the author yet, so they
> are not documented here. The matching guide has a placeholder for the matching part.

## 10. The project file

JSON, format **version 2**, one record per line so that a change shows as one line in a diff.
Positions are rounded to 0.0001 px; matrices keep their full precision. Every parameter is always written, with `null` or an empty list when it is not used
(`crs`, `excluded_images`, `series_mode`, `candidates`, ...), so the file shows what can be set.

```json
{
  "format": "gcp-collimator project",
  "version": 2,
  "app_version": "0.2.0",
  "sources": {"image_dir": "images", "reconstruction": "sparse", "georeferenced": false},
  "crs": "EPSG:7791",
  "settings": {"series_mode": true, "coregistration_model": "auto", "coregistration_robust": "exhaustive", "coregistration_tolerance_px": 3.0},
  "points": {
    "D63": {
      "world": [6460.1458, 10872.68, 1975.7364],
      "type": "control",
      "measurements": {
        "p2/a.jpg": {"x": 777.54, "y": 1575.51, "source": "manual"},
        "p2/b.jpg": {"x": 801.2, "y": 1570.9, "source": "corrected"},
        "p2/c.jpg": {"x": 799.9, "y": 1571.3, "source": "match", "score": 0.91, "peak_ratio": 2.4, "reference": "p2/a.jpg", "method": "series/robust"}
      },
      "candidates": {
        "p2/d.jpg": {"x": 790.1, "y": 1569.0, "status": "pending", "score": 0.55, "peak_ratio": 1.6, "reference": "p2/a.jpg"}
      }
    }
  },
  "series": {
    "p2": {
      "master": "p2/a.jpg",
      "transforms": {
        "p2/b.jpg": {"model": "translation", "matrix": [[1, 0, -14.1], [0, 1, -3.3], [0, 0, 1]], "robust": "exhaustive", "n": 3, "n_inliers": 3, "rms_px": 0.2, "loo_rms_px": 0.4, "warnings": []}
      }
    }
  }
}
```

- `measurements` are the positions that count: `source` is `manual` (a click, an import),
  `match` (an accepted match, with its quality) or `corrected` (a match you corrected by hand,
  with no score). `candidates` are the matches that are not measurements: `pending` or
  `rejected`. `type` is `control` or `check`.
- `series.<key>.transforms` has the transform of each image **to the master** (image → master,
  see the [matching guide](matching_guide.md#the-coregistration-model)), refitted from the
  measurements after every edit; an image without one is not listed. Displacements (dx, dy) and
  residuals are not stored: they follow from the measurements and the matrix.
- Files of format 1 (the earlier layout) open as usual and are written as format 2 at the next
  save; the `.json.bak` written at the start of the session keeps the earlier file.

Paths are relative to the project file when the data is within two folders up.

`app_version` is the gcp-collimator version that last saved the file. A project written by a
**newer** version is refused by an older one, with a message naming both versions, before
anything is read into memory or backed up: an older version does not know the newer fields
and would drop them the next time it saves. Update gcp-collimator to open such a project. Files
without `app_version` (older ones) and files from the same or an older version open as usual and
get the version on their next save. Only the first three numbers of the version are compared.

### Apply the coregistration transform

The *Image coregistration (JSON)* export lists every image of every series. `matrix` maps a pixel
of the image to the master, in the COLMAP convention of the measurements (pixel centres at +0.5);
`matrix_opencv` is the same for OpenCV (centres at integers). An image without a transform has
`"transform": null` and a `reason`. It is valid near the markers and for a camera that moved
little: far from them it extrapolates.

```python
import json
import cv2
import numpy as np

data = json.load(open("belvedere_coregistration.json"))
series = data["series"]["p2"]
entry = series["images"]["p2/p2_2026-09-30_075646.jpg"]

# a point measured in the image -> the master (COLMAP pixels)
H = np.array(entry["transform"]["matrix"])
x = H @ [844.83, 1213.70, 1.0]
u_master, v_master = x[:2] / x[2]

# the whole image, registered on the master
image = cv2.imread("images/p2/p2_2026-09-30_075646.jpg")
w, h = series["master_size"]
warped = cv2.warpPerspective(image, np.array(entry["transform"]["matrix_opencv"]), (w, h))
```

## 11. Troubleshooting

| Problem | Cause and fix |
|---|---|
| Metashape orientation loaded but no image is oriented | The image names do not match the project's: the export names images `<name>_<N>.jpg`. Run `scripts/metashape_colmap_names.py` (section B2). |
| No predictions (orange circle) | No reconstruction loaded, or its stored path no longer exists: re-import it with *Load reconstruction…*. Single measurements without `georeferenced` give only a depth guess. |
| *Reconstruction not found* warning | The folder moved. Re-point it with *Load reconstruction…*. |
| Markers import says rows were skipped | Their images are not loaded, or the names differ: use the same names or `--match-regex`. |
| Images in a linked (symlinked) folder are not listed | The folder scan does not follow symbolic links: copy or hard-link the images. |
| The Series tab shows no series | The project type is *block*, or the folder has no sub-folders with two or more images: see *project type* in the Images panel. |
| Edits seem to vanish | Do not change the same project from the command line while the app is open: the app saves its own copy on every edit. |
| Nothing happens after a command | Open the log panel: warnings and errors are listed there (and in the terminal). `--log-level DEBUG` adds the detail of every match. |
| A browser shows an old page after an update | Hard-reload (Ctrl+Shift+R). |

Limits: only browser-decodable images (JPEG, PNG, WebP); images with an EXIF rotation
tag are flagged because browsers rotate them and COLMAP does not; single user.
