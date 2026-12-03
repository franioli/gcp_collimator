# gcp-collimator

Lightweight browser-based tool to measure ground control points (GCPs) and
other manual points on images. It works with plain images, and with oriented
images from a COLMAP reconstruction: then it predicts where each point should
appear in the other images, opens them at the same zoom centred on the
prediction, and shows the reprojection residual of every measurement.

Dependencies: Flask, NumPy, Pillow (+ pycolmap for oriented mode). The front
end is plain HTML/JS, with no build step and no third-party scripts.

**Development**: this app was developed with strong support from Claude (Anthropic).
It is tested manually.

## Install

Requires Python >= 3.10. The `colmap` extra adds `pycolmap`, needed only for
predictions from a COLMAP reconstruction; omit it to work on plain images.

### With uv (recommended)

[uv](https://docs.astral.sh/uv/) is the project's tool of choice (`uv.lock` pins
the versions).

```bash
# Use the app: installs a global `gcp-collimator` command in its own isolated env
uv tool install ".[colmap]"
gcp-collimator --help

# Develop: creates .venv with the project, extras and the dev group
uv sync --extra colmap
uv run gcp-collimator --help
uv run ruff check && uv run mypy && uv run pytest
uv build                          # wheel + sdist in dist/
```

### With pip

```bash
python -m venv .venv
source .venv/bin/activate         # Windows: .venv\Scripts\activate
pip install ".[colmap]"           # or `pip install -e ".[colmap]"` for development
gcp-collimator --help
```

## Run

Three equivalent ways to start; all inputs can be loaded from the command line
or from the **Import** buttons in the app.

```bash
# 1. no arguments: empty session (or ./collimation.json if it exists),
#    then Import -> Images / Reconstruction / Markers in the app
gcp-collimator

# 2. resume a session: images, reconstruction and markers come from the JSON
gcp-collimator gcps.json

# 3. everything from the command line
gcp-collimator path/to/images --project gcps.json

# oriented images, import world coordinates and existing measurements
gcp-collimator path/to/images \
    --reconstruction path/to/sparse \
    --world gcp_world.csv \
    --observations gcp_images.csv \
    --project gcps.json
```

### Workflow: work file vs export

The project JSON is the **working file**: every click, move or deletion is
saved to it immediately (atomic write), and a `.json.bak` copy is made at each
launch. It also remembers the image folder, the reconstruction and
`--georeferenced` (relative to the JSON when the data is at most two folders
up, absolute otherwise), so a session is resumed with the project alone, no
matter whether the inputs were loaded from the command line or from the app:

```bash
gcp-collimator gcps.json                         # resume, edit, close any time
gcp-collimator gcps.json --export-csv gcps.csv   # final export, no UI
```

CSV export (buttons in the UI, or `--export-csv`) is the deliverable for the
bundle adjustment; it can be repeated whenever needed. Options given on the
command line override what the project remembers.

The browser opens on `http://127.0.0.1:8765/`. In Docker or on a remote
machine use `--host 0.0.0.0 --no-browser` and publish / tunnel the port
(`ssh -L 8765:localhost:8765 host`).

| Option | Meaning |
|---|---|
| `--project FILE` | Project JSON = working file (default `./collimation.json`), created if missing, saved on every change; can also be given as the only positional argument to resume |
| `--reconstruction DIR` | COLMAP sparse model: enables predictions |
| `--world CSV` | Label + X, Y, Z (`,` `;` or tab separated; column names case-insensitive) |
| `--observations CSV` | Image + label + x, y (or u, v) to import; only measurements missing from the project are added, so re-running the same command never undoes edits |
| `--overwrite-observations` | Imported measurements replace those already in the project |
| `--match-regex RE` | Match imported observations to images by the first regex group, e.g. `'^([^_]+)_'` to reuse measurements of fixed cameras across epochs |
| `--georeferenced` | World coordinates are in the reconstruction frame: predict from them before any measurement |
| `--export-csv FILE` | Write a CSV and exit (`--csv-style markers|world`) |
| `--import FILE` `--import-format NAME` | Import a file of other software, see [Formats](#formats-other-software) |
| `--export FILE` `--export-format NAME` | Write the project in the format of other software and exit |
| `--crs STRING` | CRS of the world coordinates (WKT, `EPSG:xxxx` or PROJ string), stored in the project and written by formats that carry it |

### Open a project from the app

**Open project…** (top of the sidebar, separate from the imports) loads a
project `.json` at once: image folder, reconstruction, georeferenced flag and
all markers, exactly like `gcp-collimator gcps.json`. The system file dialog
(or the web browser, listing `.json` files) picks the file. It becomes the
working file, with a `.json.bak` of its previous state; if a stored folder
has moved, the project still opens with a warning and the folder can be
re-pointed with the import buttons. To merge another project into the current
one instead, use *Markers…*.

### Import from the app

- **Images…** - folder of images on the machine running the server; nothing
  is uploaded or copied. *Browse…* opens the desktop's native folder dialog
  (kdialog on KDE, zenity on GNOME, Finder on macOS, Tk on Windows); without a
  desktop (Docker, SSH) the built-in web folder browser is used, with path
  bar and shortcuts (home, project, current images / reconstruction).
- **Reconstruction…** - COLMAP sparse model folder, with the *georeferenced*
  option; can also remove the orientation.
- **Markers…** - upload world coordinates (CSV), image coordinates (CSV),
  another project (JSON) and/or a file from other software (choose its format,
  e.g. a Metashape markers XML) to merge, with the same options as the CLI
  (match regex, overwrite). Each dialog describes the expected format. The
  result lists what was done in plain sentences: coordinates added, coordinates
  already in the project (left unchanged), and rows **skipped because their
  image is not loaded** (a file made for a bigger image set is fine: only the
  loaded images are used). If nothing at all matches, it says so in red.

World and image coordinates are kept in **separate files**: they come from
different sources (survey vs image measurement) and have different shapes (one
row per point vs one row per point and image). The project JSON is the joint
file.

The folder browser lists directory names of the server machine: keep the
default `--host 127.0.0.1` unless the network is trusted.

## Online demo

`demo/build_site.py` builds the static demo of the same front end (for GitHub
Pages, see `.github/workflows/demo.yml`) from the files in `demo/`. In the demo:

- the page says **DEMO** at the top and in the tab title;
- everything runs in the browser: nothing is sent to a server, nothing is saved,
  and reloading the page resets everything (preferences are not stored either);
- the open / export buttons are disabled, and CSV files can be imported from
  *Markers…* for the current tab only;
- the images are a downscaled subset with metadata removed (see `demo/README.md`
  for the source, the license and the warnings).

```bash
uv run --with pillow python demo/build_site.py _site
```

The demo uses the poses of the `sparse_georef` reconstruction, stored in
`demo/reconstruction.json`, so predictions and world errors are shown. The epipolar curves and
the depth guesses for single measurements are not part of the demo.

## Tables

- **Points**: label, number of images with a measurement, **Reproj px** (mean
  reprojection error of the measurements against the point triangulated from
  them, needs >= 2 oriented measurements) and **World m** (distance between the
  triangulated point and its world coordinates, only when the model is marked
  *georeferenced*). Click a header to sort; empty means "not available" (no
  orientation, a single measurement, or no world frame). J / K follow the table
  order.
- **Images** (for the active point): state (measured / predicted / epipolar
  line) and **Resid px**, the distance between the measurement and the
  position projected from the other images. Values above 3 px are red.

## Use

- **Click** places the active point where it is not measured yet; drag pans,
  wheel zooms (pixels are shown as sharp blocks above 200 %). **A measured
  marker cannot be moved by a stray click**: click *on its marker* (or press
  **M**) to pick it (dashed ring), then **drag** it to move it (it is saved when
  you drop it). It stays picked, so you can drag it again to fine-tune, until
  you click anywhere else, press **Esc**, right-click or press **M** again
  (changing point, image or window also releases it); **Esc** during a drag
  cancels it. A click elsewhere without a pick does nothing but flash the
  marker, and dragging without a pick pans. Clicking another point's marker
  makes it the active point. Arrow
  keys nudge a measured marker directly, **Space** accepts a prediction and
  **Del** deletes the measurement, as before.
- **Windows**: the buttons above the image show 1 to 4 images at once (**L**
  cycles the number), each with its own zoom and position; the layout is
  remembered. The active window (blue frame) takes the clicks and N / P;
  **Tab / Shift+Tab** or a click change it, and the *‹ ›* buttons of a window
  header change only that window's image. Choosing a point (J / K) centres
  every window on it, so with two fixed cameras you measure the point in both
  and go on to the next. *link zoom* (on by default) has
  three modes: *around selected point*: the window you zoom follows the mouse,
  the others get the same scale (with "keep ground scale", scaled by the
  focal-length ratio) and are centred on the selected point in their own image
  (its measurement, else its prediction, else its epipolar line); *around the
  mouse* (**experimental**): the others zoom around the same offset from the
  selected point as the mouse has in the zoomed window, which is only right
  close to the point, because the position of the mouse in the other images is
  not computed; *off*.
  New windows start
  with the images where the active point is measured.
- **Several images at once**: in the *Images* table, a plain click opens the
  image in the active window; **Ctrl+click** adds or removes an image and
  **Shift+click** selects a range (the image of the active window counts as
  selected when you start). The selected images fill the windows **in table
  order** (first selected image in window 1, second in window 2, ...); the
  number of windows grows to fit, up to 4. N / P, the *‹ ›* buttons or a plain
  click end the selection.
- **PageDown / PageUp** (or **N / P**) next / previous image in the active
  window for the active point, at the same zoom,
  centred on the measurement or the prediction. With "keep ground scale" the
  zoom is scaled by the focal-length ratio, so the target keeps its size on
  screen across different lenses.
- **J / K** next / previous point, **T** toggle the point between control and
  check point (also the *Chk* column of the Points table; check points are drawn
  in purple; the filter above the table shows only control or only check
  points, and the table below it gives reprojection and world errors per group),
  **Space** accept the prediction,
  **Del** delete the measurement in this image, **arrows** nudge 0.1 px
  (Shift 1 px), **F** fit, **1** 1:1, **C** centre on the point.
- **Selecting and deleting points**: click a point in the table; **Ctrl+click**
  adds or removes one, **Shift+click** selects a range, **Ctrl+A** selects all
  the points shown (use the filter first, e.g. only check points), **Esc**
  clears the selection. The **Delete N selected…** button, **Shift+Del** and,
  with two or more points selected, **Del** delete the selected points after a
  confirmation (it names them and counts their measurements; it cannot be
  undone, the `.json.bak` holds the state at the start of the session).

Markers: green cross = measured (red if its residual exceeds 3 px), orange
circle = predicted, dashed cyan = epipolar curve, grey = other points.

### Predictions (oriented mode)

1. **triangulated**: >= 2 measurements, rays intersected in least squares and
   projected into every image. The residual of each measurement exposes bad
   clicks or a camera that moved.
2. **world**: known world coordinates, with `--georeferenced`.
3. **depth**: a single measurement: the ray at the median distance of nearby
   tie points (a guess), plus the epipolar curve (exact up to the orientation).

The image list can be limited to images that may see the point.

## Files

Project JSON (pixel convention: COLMAP, origin at the top-left corner of the
top-left pixel, pixel centres at +0.5):

```json
{
  "version": 1,
  "pixel_convention": "colmap: ...",
  "points": {
    "D63": {
      "world": [6460.1458, 10872.68, 1975.7364],
      "observations": {"cam01.jpg": {"x": 777.54, "y": 1575.51}}
    },
    "K1": {"world": [...], "observations": {...}, "check": true}
  }
}
```

`"check": true` marks a check point (held out of any adjustment, only used to
measure accuracy); it is written only for check points, so a point without the
key is a control point.

The export buttons ask where to save with the system "Save as" dialog (the
last folder is remembered during the session) and the file is written there;
without a desktop on the server side (Docker, SSH) they start a normal browser
download instead.

CSV export (both are inputs of pycolmap_ba `MarkerConstraints`, and both can be
imported back):

- **image coordinates** (`markers`): `image_name,marker_name,u,v`, one row per
  measurement; `image_name` is the name in the reconstruction, with extension
  (`MarkerConstraints.observations`).
- **world coordinates** (`world`): `marker_name,X,Y,Z`, one row per point that
  has them (`MarkerConstraints.xyz`).

## Formats (other software)

The **Export** section of the sidebar (or `--export FILE --export-format NAME`)
writes the points for other software; *Markers…* (or `--import FILE
--import-format NAME`) reads them. The list is `gcp-collimator --help`, or
`gc.formats()` in Python.

| Format | File | Carries | Notes |
|---|---|---|---|
| `markers-csv` | CSV | image coordinates | pycolmap_ba `MarkerConstraints.observations` |
| `world-csv` | CSV | world coordinates | pycolmap_ba `MarkerConstraints.xyz` |
| `metashape-xml` | XML | world + image coordinates | File > Import > Import Markers |
| `metashape-txt` | text | world coordinates | Reference pane > Import: label=1, X=2, Y=3, Z=4 |

**Metashape XML** (tested with Metashape 2.1):
- Cameras are matched by **label**: the image file name without extension, so
  the images in the chunk must be named like the project's (and no two images
  of the project may share a name stem). Their calibration is not touched.
- Importing **replaces all markers of the chunk**.
- Without a CRS in the file the import **resets the chunk CRS to Local**: set
  the project CRS (`--crs`, or the field in the Export section) as **WKT**, e.g.
  copied from *Reference settings*, or fix the CRS in Metashape afterwards.
  `EPSG:` and PROJ strings are not written (a warning says so).
- **Check points** are written as disabled references: Metashape shows them
  unchecked in the Reference pane, with their coordinates and projections, and
  uses them as check points once the cameras are aligned. This is one way: on
  import, references that are **disabled** in Metashape (check points, or
  markers never surveyed) are skipped with a warning, so the flag is not read
  back; only the first frame is read.

World coordinates are written with full precision, in the CRS of the project
(for geographic CRSs the order is lon, lat, height). Image coordinates keep the
project's convention, which is also Metashape's (centre of the top-left pixel =
(0.5, 0.5)).

## Python API

Everything the app does is available without the browser:

```python
import gcp_collimator as gc

project = gc.open_project("collimation.json")  # new project if missing
report = gc.import_file(project, "markers.xml", "metashape-xml")
print(report.world, report.imported, report.unmatched, report.warnings)
gc.export_file(project, "gcp_reference.txt", "metashape-txt")
gc.save_project(project, "collimation.json")

gc.list_images(project)  # name, width, height
statuses = gc.predict(project, "D63")  # per-image prediction and residual
```

## Limitations

- Only browser-decodable images (JPEG, PNG, WebP). Images with an EXIF
  rotation tag are flagged, since browsers rotate them and COLMAP does not.
- Single user, local server: no authentication, keep it on localhost or a
  trusted network.

## Releasing a new version

Maintainers only. The version lives in `pyproject.toml` (`uv version`). Publishing
a GitHub release runs `.github/workflows/publish.yml`, which checks the tag against
the version, tests, builds and uploads to PyPI (Trusted Publishing: publisher
`franioli/gcp_collimator`, workflow `publish.yml`, environment `pypi`):

```bash
uv run pytest
uv version --bump patch            # or minor / major
git commit -am "Release $(uv version --short)" && git push
gh release create "v$(uv version --short)" --generate-notes
```

PyPI never accepts the same version twice. Manual upload, if needed:
`rm -rf dist && uv build && UV_PUBLISH_TOKEN=<project token> uv publish`.