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
    extra *Series* panel.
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
+-----------------------+---------------------------------------------+
| SIDE PANEL            | VIEWER                                      |
|  Project              |  Viewer toolbar  (Image | Zoom | Enhance |  |
|  Import               |                   Viewer settings | Windows)|
|  Points               |  Image windows   (1 to 4, one is active)    |
|  Images               |  Status bar      (x, y | zoom | messages)   |
|  Series (series only) |  Log panel       (collapsible)              |
|  Review               |                                             |
|  Export               |                                             |
|  Help                 |                                             |
+-----------------------+---------------------------------------------+
```

The **side panel** (drag the bar next to it to resize it, double-click to reset; the Points and Images tables: drag the right edge of a column heading to resize the column, double-click it to reset the table's columns;
the tables have a grip at the bottom edge to make them taller) holds, from the top:

| Panel | What it does |
|---|---|
| **Project** | *Open project…* loads a project `.json` (images, reconstruction, markers). It becomes the working file. |
| **Import** | *Images…* (folder on the machine running the server; nothing is copied), *Reconstruction…* (COLMAP sparse folder, with the *georeferenced* option, or remove it), *Markers…* (world CSV, image-coordinates CSV, another project, or a file from other software; options: match regex, replace existing). |
| **Points** | Add a point by label; table with the number of images, **Pend.** (pending matches), **Reproj px**, **Max px** and **Angle°** (need a reconstruction; red: residual above 3 px, amber: intersection angle below 10°, which also colours the point name) and **World m**; filter control / check points; summary per group. |
| **Series** | Only in series projects: the series found, the match policy and **Rejected before** (*skip those images*, the default, or *match again*, where you rejected a match in an earlier run), then *Master = this image* and *Match series…*. See the [matching guide](matching_guide.md). |
| **Review** | Pending matches of the active point, with accept / reject. Correcting a proposed match by hand (clicking the right place) turns it into a measurement and removes it from this list.  Click an entry, Ctrl+click or Shift+click to select several, then *Accept selected* / *Reject selected* (or Y / X). |
| **Images** | The images for the active point: state (measured, predicted, epipolar line, pending), **Markers** (number of points measured in the image, control and check) and **Resid px**. Select images (click, Ctrl+click, Shift+click) and press Del, or use the *Remove … from project* button, to take them out of the project: the files stay on disk, but their measurements, matches and series master are dropped (asks first, and it cannot be undone). Click a column heading to sort by it (again to reverse); N / P and Ctrl+click follow this order. *Project type* (auto / series / block). |
| **Export** | *Points and measurements*: the format and *Export…*. *Quality report*: a CSV with one row per point (images, residual mean, RMS and largest, intersection angle, world error, flags) and the control / check summary. *Images*: *Copy images…* copies the images still in the project to another folder (sub-folders kept, originals untouched), optionally with a project file holding the markers of those images: a new project without the removed images. |
| **Help** | Opens the help window: quick start, colour legend and a searchable list of the keys (same as section 6). Also on the `?` key. |

The **viewer** shows 1 to 4 images at once (buttons above, or **L**). Each window has
its own zoom and position; the active window (blue frame) takes clicks and N / P.
*Link zoom* zooms the windows together: *around selected point* (default), *around
the mouse* (experimental) or *off*.

The **status bar** under the windows shows the image coordinates of the cursor, the
zoom of the active window and the last message. Under it the **log panel** (click its
title to open it) lists what the program does: imports, matching runs (start, end,
counts, problems), exports and errors, one line each, newest at the bottom.
*show* chooses the lowest level displayed (DEBUG, INFO, WARNING, ERROR; this does not
change the terminal), *follow* keeps the last line in view, *Clear* empties the panel
(not the terminal). The title shows the number of warnings and errors. The terminal
shows the same lines on its error stream at the level given with `--log-level`
(default INFO). Drag the bar above the open panel to change its height (double-click to reset); the height is remembered, like the width of the side panel.

**Marker colours:** green cross = measured (red if its residual exceeds 3 px);
orange circle = predicted; dashed cyan = epipolar curve; yellow dashed ring = a match
waiting for review; purple = check point; grey = other points.

**The Images table** shows the bare image name (no folder, no extension); hover for
the full path. Click opens the image in the active window; **Ctrl+click** and
**Shift+click** select several images, which then fill the windows in table order.

## 5. Workflows

### A. Plain images (no orientation)

1. Start with the image folder: `gcp-collimator path/to/images --project gcps.json`,
   or *Images…* in the app.
2. *Markers…* to load world coordinates, and earlier measurements if you have them,
   or add points with *Add*.
3. Select a point and click it in each image. A point is placed with one click;
   once measured, a stray click cannot move it (section 6).
4. *Export* (CSV or another format). Everything is autosaved.

### B. Oriented images (block) with predictions

1. Load the images and the reconstruction (*Reconstruction…*, or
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
3. **Load the orientation.** *Reconstruction…* (or `--reconstruction colmap/sparse/0`),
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
| T | toggle control / check point |
| Space | accept the prediction as the measurement |
| Del | in the Points table: delete the selected points; in the Images table: remove the selected images from the project (the files stay); elsewhere (viewer): delete the measurement in this image. Table actions ask first; a click in the viewer gives Del back to the measurement |
| Shift+Del | delete the selected points, or the active one (asks first) |
| Ctrl+click, Shift+click | select several points (Points table) or images (Images table) |
| Ctrl+A, Esc | select all the points shown (or all the images, when the Images table was clicked last) / clear the selection |
| arrows | nudge the measurement 0.1 px (Shift: 1 px) |
| A | stretch each image to its histogram (display only; the *Auto* button) |
| , / . | turn the active window 90° counterclockwise / clockwise (display only) |
| F / 1 | fit the image / zoom 1:1 |
| C | centre on the active point |
| **R** | find the active point in the current image by template matching |
| **Y / X** | accept / reject the pending match of the active point in this image, then show the next image waiting for review (the checkbox in the *Review* panel, on by default). With several entries selected in the Review list, they all |
| **]** / **[** | go to the next / previous image with a pending match of the active point, without deciding |

A measured marker is moved only after being **picked**: click on it (or press M), then
drag. It stays picked until you click elsewhere, press Esc, right-click or press M.

## 7. Import and export

**Import** (*Markers…*, or `--world`, `--observations`, `--import`): rows for images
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

Metashape XML: cameras are matched by label (the image name without extension);
importing **replaces all markers of the chunk**; without a CRS in the file the chunk
CRS is reset to Local, so give the CRS as **WKT** (`--crs`, or the field in the Export
panel); check points are written as disabled references. Only manual measurements and
accepted matches are exported: pending and rejected matches never are.

## 8. Command line

```text
gcp-collimator [source] [options]          the app (browser)
gcp-collimator match PROJECT [options]     template matching without the browser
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

```json
{
  "version": 1,
  "sources": {"image_dir": "images", "reconstruction": "sparse", "georeferenced": false},
  "points": {
    "D63": {
      "world": [6460.1458, 10872.68, 1975.7364],
      "observations": {"cam01.jpg": {"x": 777.54, "y": 1575.51}},
      "matches": {"cam02.jpg": {"x": 801.2, "y": 1570.9, "status": "pending", "peak_ratio": 2.4}}
    },
    "K1": {"world": [6455.2, 10870.1, 1971.0], "observations": {}, "check": true}
  },
  "series_mode": true,
  "series_masters": {"p2": "p2/images/p2_20261016_145940_IMG_3217.JPG"},
  "drift": {}
}
```

`check` is written only for check points. `matches`, `series_mode`, `series_masters`
and `drift` appear only when used, so files written by older versions load unchanged.
Paths are relative to the project file when the data is within two folders up.

## 11. Troubleshooting

| Problem | Cause and fix |
|---|---|
| Metashape orientation loaded but no image is oriented | The image names do not match the project's: the export names images `<name>_<N>.jpg`. Run `scripts/metashape_colmap_names.py` (section B2). |
| No predictions (orange circle) | No reconstruction loaded, or its stored path no longer exists: re-import it with *Reconstruction…*. Single measurements without `georeferenced` give only a depth guess. |
| *Reconstruction not found* warning | The folder moved. Re-point it with *Reconstruction…*. |
| Markers import says rows were skipped | Their images are not loaded, or the names differ: use the same names or `--match-regex`. |
| Images in a linked (symlinked) folder are not listed | The folder scan does not follow symbolic links: copy or hard-link the images. |
| The Series panel does not appear | The project type is *block*, or the folder has no sub-folders with two or more images: see *project type* in the Images panel. |
| Edits seem to vanish | Do not change the same project from the command line while the app is open: the app saves its own copy on every edit. |
| Nothing happens after a command | Open the log panel: warnings and errors are listed there (and in the terminal). `--log-level DEBUG` adds the detail of every match. |
| A browser shows an old page after an update | Hard-reload (Ctrl+Shift+R). |

Limits: only browser-decodable images (JPEG, PNG, WebP); images with an EXIF rotation
tag are flagged because browsers rotate them and COLMAP does not; single user.
