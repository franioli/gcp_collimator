# gcp-collimator

Lightweight browser-based tool to measure ground control points (GCPs) and other
manual points on images. It works with plain images, and with oriented images from a
COLMAP reconstruction: then it predicts where each point should appear in the other
images, opens them at the same zoom centred on the prediction, and shows the
reprojection residual of every measurement. Optional template matching finds a point
in the other images for you.

Dependencies: Flask, NumPy, Pillow (+ pycolmap for oriented mode, OpenCV for matching).
The front end is plain HTML/JS, with no build step and no third-party scripts.

**Guides**: [usage](docs/usage.md) (GUI, keys, workflows, command line) and
[template matching](docs/matching_guide.md) (block and series projects).

**Development**: this app was developed with strong support from Claude (Anthropic),
but is tested manually. Use it at your own risk, and report bugs or feature requests in
the [issue tracker](https://github.com/franioli/gcp_collimator/issues).

## Features

- **Collimation**: click to place a point, pick and drag its marker to move it, arrow
  keys to nudge by 0.1 px; control and check points; points from CSV, project JSON or
  other software, or added by hand.
- **Predictions** from a COLMAP reconstruction (also from a Metashape export): where a
  point should appear in the other images, epipolar lines for a single measurement, the
  reprojection residual of every measurement.
- **1 to 4 image windows** with linked zoom, each with its own position; selected images
  fill the windows in table order. Display-only aids: rotation, brightness, contrast,
  gamma and histogram stretch (they never change the data).
- **Template matching** (optional): finds a point in the other images, for oriented
  blocks and for a fixed camera over time, with a review list, options panel, progress
  and cancel.
- **Quality**: reprojection and world error per point and per group, intersection angle
  warnings, with the check-point row as the independent accuracy.
- **Export** to CSV, Metashape XML and reference text, with a CRS; **project tools** to
  remove images or copy a project's images to a new folder.
- **In-app help** (`?`) and a **log panel** with the computations and warnings.
- **Online demo**, command line (`gcp-collimator`, `match`) and a Python API.

## Online demo

Try it in the browser, no install needed: **<https://franioli.github.io/gcp_collimator/>**

It runs entirely in the browser on a small sample of the ENRICH dataset: add a marker,
collimate it, see the predictions, export it. Nothing is saved or uploaded, and imports
and template matching are disabled. Details and sources:
[`demo/README.md`](demo/README.md). Build it locally with
`uv run --with pillow python demo/build_site.py` (output in `demo/_site/`).

## Install

Requires Python >= 3.10. Extras: `colmap` (`pycolmap`, for predictions from a COLMAP
reconstruction) and `match` (OpenCV, for template matching). Without them the app
works on plain images.

```bash
# Use the app (recommended: uv, isolated env, global `gcp-collimator` command)
uv tool install ".[colmap,match]"

# or with pip
python -m venv .venv && source .venv/bin/activate    # Windows: .venv\Scripts\activate
pip install ".[colmap,match]"

# Develop: .venv with the project, extras and the dev group
uv sync --extra colmap --extra match
uv run ruff check && uv run mypy && uv run pytest
```

## Run

```bash
gcp-collimator                                  # empty session (or ./collimation.json)
gcp-collimator gcps.json                        # resume: images, reconstruction, markers
gcp-collimator path/to/images --project gcps.json
gcp-collimator path/to/images --reconstruction path/to/sparse \
    --world gcp_world.csv --observations gcp_images.csv --project gcps.json
gcp-collimator gcps.json --export-csv gcps.csv  # final export, no UI
```

The browser opens on `http://127.0.0.1:8765/`. In Docker or on a remote machine use
`--host 0.0.0.0 --no-browser` and publish or tunnel the port. The folder browser lists
directories of the server machine: keep `--host 127.0.0.1` unless the network is trusted.

The **project JSON is the working file**: every click, move or deletion is saved to it
at once (atomic write, `.json.bak` copy at each launch). It remembers the image folder,
the reconstruction and `--georeferenced`, so a session resumes from the project alone.
CSV export (UI or `--export-csv`) is the deliverable for the bundle adjustment and can
be repeated. Options given on the command line override what the project remembers.

| Option | Meaning |
|---|---|
| `--project FILE` | Project JSON = working file (default `./collimation.json`); or give it as the only argument to resume |
| `--reconstruction DIR` | COLMAP sparse model: enables predictions |
| `--world CSV` | Label + X, Y, Z (`,` `;` or tab separated) |
| `--observations CSV` | Image + label + x, y to import; only missing measurements are added |
| `--overwrite-observations` | Imported measurements replace those already in the project |
| `--match-regex RE` | Match imported observations to images by the first regex group, e.g. `'^([^_]+)_'` |
| `--georeferenced` | World coordinates are in the reconstruction frame: predict from them before any measurement |
| `--export-csv FILE` | Write a CSV and exit (`--csv-style markers\|world`) |
| `--import FILE` `--import-format NAME` | Import a file of other software, see [Formats](#formats-other-software) |
| `--export FILE` `--export-format NAME` | Write the project in the format of other software and exit |
| `--crs STRING` | CRS of the world coordinates (WKT, `EPSG:xxxx` or PROJ), stored in the project |

All inputs can also be loaded from the **Open project…**, **Load images…**,
**Load reconstruction…** and **Import markers…** buttons of the app. Images are read in place from
the server machine; nothing is uploaded.

## Using the app

Press **?** in the app for the help window (quick start, colours, searchable shortcuts).
Full description: [usage guide](docs/usage.md).

- **Layout**: a left bar switches the side panel between **Points** (points and their
  images), **Match** (template matching, only when installed) and **Export**;
  **Settings** and **Help** at the bottom. The **Project ▾** menu opens a project and
  loads images, a reconstruction or markers; with nothing loaded, a start screen offers
  the same and the recent projects.
- **Click** places the active point; once measured, click *on its marker* (or press
  **M**) to pick it, then **drag** to move it. **+** adds a new point with the next
  number, **Space** accepts the prediction, **Del** deletes a measurement, arrows nudge
  by 0.1 px (Shift: 1 px). A hint line over the images says what to do next.
- **1 to 4 windows** with linked zoom; **N / P** change the image, **J / K** the point,
  **T** toggles control / check point.
- **Predictions** (oriented mode): *triangulated* from two or more measurements,
  *world* from known coordinates (`--georeferenced`), or *depth* from one measurement
  (a guess along the epipolar curve). Markers: green = measured (red if its residual
  exceeds 3 px), orange circle = predicted, cyan curve = epipolar line, purple = check
  point.
- **Statistics**: reprojection and world error per point and per group (control /
  check).

## Formats (other software)

The **Export** section of the sidebar (or `--export FILE --export-format NAME`) writes
the points for other software; *Import markers…* (or `--import FILE --import-format NAME`)
reads them. List: `gcp-collimator --help`, or `gc.formats()` in Python.

| Format | File | Carries | Notes |
|---|---|---|---|
| `markers-csv` | CSV | image coordinates | `image_name,marker_name,u,v` (pycolmap_ba `MarkerConstraints.observations`) |
| `world-csv` | CSV | world coordinates | `marker_name,X,Y,Z` (pycolmap_ba `MarkerConstraints.xyz`) |
| `metashape-xml` | XML | world + image coordinates | File > Import > Import Markers |
| `metashape-txt` | text | world coordinates | Reference pane > Import: label=1, X=2, Y=3, Z=4 |

Metashape XML (tested with Metashape 2.1): cameras are matched by **label**, the image
file name without extension; importing **replaces all markers of the chunk**; without a
CRS in the file the chunk CRS is reset to Local, so give the CRS as **WKT** (`--crs`);
check points are written as disabled references (one way: the flag is not read back).
Image coordinates use COLMAP's convention (centre of the top-left pixel = (0.5, 0.5)),
which is also Metashape's.

### Metashape orientation (through a COLMAP export)

The app reads COLMAP models only. To use an aligned Metashape block, export its cameras
in COLMAP format (*File > Export > Export Cameras*, format **COLMAP**), restore the image
names (Metashape writes `01_Camera1_0.jpg`, the project has `01_Camera1.jpg`):

```bash
uv run python scripts/metashape_colmap_names.py colmap/ path/to/images
```

and load `colmap/sparse/0` as the reconstruction with the **original** image folder.
Tick *georeferenced* only if the world coordinates are in the chunk's frame, and check
that **Reproj px** is small. Details and troubleshooting:
[docs/usage.md](docs/usage.md#b2-oriented-images-from-metashape-colmap-export).

## Template matching

Optional (`[match]` extra). A point measured by hand is searched in the other images;
matches wait in a Review list (**Y** accepts, **X** rejects) or are accepted
automatically by a policy. Two modes:

- **Block** (default): oriented images; the search starts at the prediction, or, with one
  measurement, runs along the epipolar band, optionally with a warped template.
- **Series**: one fixed camera over time (folders `p2/…`, `p3/…`); the drift between
  epochs is fitted and every point is matched again near the position it predicts. No
  reconstruction needed.

In the app: set the master image, select points, press **R** (active point, current
image) or *Track selected points…*, in the **Match** panel (progress and a Cancel button; options in
Settings → Matching). From a shell or Python:

```bash
gcp-collimator match collimation.json --policy auto
gcp-collimator match collimation.json --mode series --master 'p2/*20261016*' --policy auto
```

```python
import gcp_collimator as gc

project = gc.open_project("collimation.json")
report = gc.match_points(project, labels=["D63"], policy=gc.AcceptPolicy(mode="auto"))
print(report.summary())
```

Options (`--warp`, `--band-px`, `--max-back-px`, `--masks`, `--bank`, `--preset`, …),
defaults and limits: [matching guide](docs/matching_guide.md#6-parameters). Single-click
matching between very different viewpoints mostly fails.

## Python API

Everything the app does is available without the browser:

```python
import gcp_collimator as gc

project = gc.open_project("collimation.json")  # new project if missing
report = gc.import_file(project, "markers.xml", "metashape-xml")
print(report.world, report.imported, report.unmatched, report.warnings)
gc.export_file(project, "gcp_reference.txt", "metashape-txt")
gc.save_project(project, "collimation.json")

gc.list_images(project)                # name, width, height
statuses = gc.predict(project, "D63")  # per-image prediction and residual
```

## Limitations

- Only browser-decodable images (JPEG, PNG, WebP). Images with an EXIF rotation tag are
  flagged, since browsers rotate them and COLMAP does not.
- Single user, local server: no authentication, keep it on localhost or a trusted network.

## Releasing a new version

Maintainers only. The version lives in `pyproject.toml` (`uv version`). Publishing a
GitHub release runs `.github/workflows/publish.yml` (checks the tag against the version,
tests, builds, uploads to PyPI with Trusted Publishing: publisher
`franioli/gcp_collimator`, workflow `publish.yml`, environment `pypi`):

```bash
uv run pytest
uv version --bump patch            # or minor / major
git commit -am "Release $(uv version --short)" && git push
gh release create "v$(uv version --short)" --generate-notes
```

PyPI never accepts the same version twice. Manual upload, if needed:
`rm -rf dist && uv build && UV_PUBLISH_TOKEN=<project token> uv publish`.
