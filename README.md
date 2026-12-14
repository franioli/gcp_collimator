# gcp-collimator

Lightweight browser-based tool to measure ground control points (GCPs) and
other manual points on images. It works with plain images, and with oriented
images from a COLMAP reconstruction: then it predicts where each point should
appear in the other images, opens them at the same zoom centred on the
prediction, and shows the reprojection residual of every measurement.

Dependencies: Flask, NumPy, Pillow (+ pycolmap for oriented mode). The front
end is plain HTML/JS, with no build step and no third-party scripts.

**Guides**: [usage](docs/usage.md) (GUI, command line) and [template matching](docs/matching_guide.md) (block and series projects).

**Development**: this app was developed with strong support from Claude (Anthropic), but is tested manually. Use it at your own risk, and report bugs or feature requests in the [issue tracker](https://github.com/franioli/gcp_collimator/issues).

## Online demo

Try it in the browser, no install needed: **<https://franioli.github.io/gcp_collimator/>**

It runs entirely in the browser with a sample ENRICH subset: nothing is saved, and
reloading resets it. Exports (CSV, Metashape XML and text) are downloaded to your computer. Build it locally with `uv run --with pillow python demo/build_site.py`
(output in `demo/_site/`). Details and sources: [`demo/README.md`](demo/README.md).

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

### Metashape orientation (through a COLMAP export)

The app reads COLMAP models only. To use an aligned Metashape block, export its
cameras in COLMAP format and load that folder as the reconstruction. The
Metashape XML camera file is not read.

1. **Export** in Metashape: *File > Export > Export Cameras*, format **COLMAP**,
   file `colmap/cameras.txt` in a new folder. It writes `colmap/sparse/0/`
   (cameras, images, points3D) and copies the images to `colmap/images/`. Only
   aligned cameras are exported; the tie points give the depth range for
   one-measurement predictions.
2. **Restore the image names.** Metashape names the exported images
   `01_Camera1_0.jpg` and so on; the project has `01_Camera1.jpg`. The app
   matches names exactly, so without this step no image is oriented:
   ```bash
   uv run python scripts/metashape_colmap_names.py colmap/ path/to/images
   ```
   It edits `colmap/sparse/0/images.txt` only. Run it again after every new export.
3. **Load it:** *Reconstruction…* (or `--reconstruction colmap/sparse/0`) with
   the **original** image folder, not `colmap/images/`. Tick *georeferenced* only
   if the world coordinates are in the same frame as the Metashape chunk; then
   check that the **Reproj px** column is small (a few px) for points measured in
   several images. If it is large, untick it.

Metashape's frame camera model can carry parameters that COLMAP's models do not
(for example the skew terms B1 and B2); check the exported model in
`cameras.txt` and the reprojection residuals. Details and troubleshooting:
[docs/usage.md](docs/usage.md#b2-oriented-images-from-metashape-colmap-export).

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

### Series in the app

Image folders with sub-folders per camera (e.g. `p2/…`) are **series**: one camera
at several epochs. In the app, the *Series* panel lists them:

1. **Images…**: choose the folder that contains the camera folders (e.g.
   `belvedere/`, so the names are `p2/images/…`). A series needs at least two images.
   The *Series* panel is shown only for **series projects**: in *Images* the
   *project type* is *auto* (a project with series folders is a series project),
   *series project* or *block project*. The choice is saved in the project file
   (`series_mode`). Block projects, e.g. oriented image blocks, keep the panel hidden.
2. **Set the master**: open the epoch where the points are measured in the active
   window and press *Master = this image*. The master is saved in the project.
3. **Find the points**: select the points and press *Match series…* (all the images
   of the active series, with the policy chosen in the panel), or press **R** for the
   active point in the image of the active window.
4. **Review**: pending matches appear as yellow dashed rings and in the *Review*
   panel. **Y** accepts, **X** rejects (or the ✓ / ✗ buttons; *Accept all of this
   point*). Accepted matches become measurements.

Points measured in several epochs are searched from the master; the drift between
epochs is shown in the command-line output (`gcp-collimator match …`).

### Finding points in other images (template matching)

Optional (`pip install 'gcp-collimator[match]'`). A point measured by hand in one
or more oriented images is searched in the others, starting from the predicted
position:

```python
policy = gc.AcceptPolicy(mode="auto")  # or "manual": everything waits for review
report = gc.match_points(project, labels=["D63"], policy=policy)
print(report.summary())
```

Every match is kept in `Point.matches` with its quality values; only the accepted
ones (and your manual ones) enter the measurements, triangulation and exports. A
match failing a criterion (peak ratio, distance from the prediction) stays
`pending` for review, or is `rejected`. From a shell:
`gcp-collimator match collimation.json --policy auto`.

- **Block** (default): oriented images, the search starts at the predicted
  position; needs a good prediction (several measurements or world
  coordinates).
- **Series** (`mode="series"`, `--mode series`): images of one fixed camera at
  different times, one folder per camera (`p2/...`, `p3/...`), ordered by name.
  A point measured in the earliest epoch is searched in the others: a wide
  search, then a drift of the whole image is fitted from all points (and from the
  points you measured in both images) and every point is matched again near the
  position the drift predicts, which must agree with the match. The drift is kept
  in the project and gives the app `series` predictions on images without
  orientation. No reconstruction is needed.
  `--master IMAGE` (repeatable, names or patterns as in the app) chooses the image
  the templates are cut from, for the points measured in it, instead of the
  earliest measured one; `--images PATTERNS` limits the images searched:
  `gcp-collimator match collimation.json --mode series --master 'p2/*20261016*'
  --master 'p3/*2026_10_16*' --images '*20261024*,*2026_10_24*' --policy auto`.

More options, in the app (*Template matching* panel) and on the command line:
`--warp none|facing|bisector|vertical` (resample the template with a local plane,
for oblique or wide-baseline views), `--band-px N` (block, one measurement:
distance from the epipolar curve, default 4), `--max-back-px N` (block: the match
is searched back in the reference image and must land within N px of the original
point; 0, the default, is off), `--masks DIR` (one `.png` per image, same relative
path; black pixels of the reference are not used) and `--bank N` (series: also try
the templates of the N nearest epochs and keep the best score). A running matching
can be cancelled in the app, or with Ctrl-C on the command line. See
[the guide](docs/matching_guide.md#6-parameters).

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