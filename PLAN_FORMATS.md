# Plan: interoperability (GCP import/export) and a Python API

Goals:

1. Write and read the project's points (label, world XYZ, image observations)
   in the formats of other photogrammetry software: Metashape (round 1), then
   OpenDroneMap, Ames Stereo Pipeline and MicMac v2 / MMVII (round 2).
2. Give the package a small Python API, so everything the app does (open a
   project, list images, import, export, predict) works from scripts and
   notebooks without the browser. The CLI and the server call the same API.

Status marks: **[verified]** = official docs, a real file or an import test in
Metashape; **[unverified]** = memory or inference, check before relying on it.

## 1. Package layout

```
src/gcp_collimator/
  __init__.py        # public re-exports (API functions + data model)
  api.py             # NEW: high-level Python API, used by cli.py and server.py
  project.py         # data model, JSON, CSV (unchanged role; gains Project.crs)
  predict.py, orientation.py, native_dialog.py   # unchanged
  server.py          # HTTP layer only: Session keeps state, calls api.*
  cli.py             # argument parsing only: calls api.*
  interop/           # NEW: other software's file formats
    __init__.py      # FORMATS registry, export_text(), import_text()
    base.py          # Imported, Format dataclasses; shared helpers
    metashape.py     # round 1: XML + reference text, read + write
    odm.py           # round 2
    asp.py           # round 2
    mmvii.py         # round 2
```

Rules:
- **One module per software**, holding both its reader and its writer. A
  format's knowledge (element names, pixel convention, label matching, CRS
  handling) is used in both directions, so it lives in one place, with one
  round-trip test. Adding a program = one new file + one registry entry.
- Software modules expose plain functions and constants. They import from
  `base.py`, never from `interop/__init__.py`, so there are no import cycles.
- The existing CSV code stays in `project.py`. The registry only points at it.
- No `interop/csv.py`: it would shadow the standard library's `csv`.

## 2. `interop`: shared design

### 2.1 Data passed in and out

```python
# interop/base.py
ImageSizes = Mapping[str, tuple[int, int]]  # image name -> (width, height)


@dataclass
class Imported:
    """What every reader returns. Pixels already in the COLMAP convention."""

    world: dict[str, list[float]]  # point -> [X, Y, Z]
    observations: list[tuple[str, str, float, float]]  # (image label, point, x, y)
    crs: str | None = None
    warnings: list[str] = field(default_factory=list)  # e.g. skipped disabled refs


@dataclass(frozen=True)
class Format:
    name: str  # "metashape-xml"
    filename: str  # default output name, "{stem}" = project file stem
    description: str  # shown in the UI select and in --help
    write: Callable[[Project, ImageSizes], str] | None
    read: Callable[[str], Imported] | None
```

- **One writer signature for all formats:** `write(project, image_sizes) -> str`.
  Only Metashape needs the sizes; the others ignore them. This avoids
  per-format option plumbing. The API computes the sizes from the image folder.
- **One reader signature:** `read(text) -> Imported`. Readers do not see the
  project; matching image labels to project images is done once, in the API.
- Format-specific choices are module constants (e.g. ASP sigmas), not options.
  Options are added only when a real need appears.

### 2.2 Registry

```python
# interop/__init__.py
FORMATS: dict[str, Format] = {
    "markers-csv":   Format(..., write=<export_csv markers>, read=<observations CSV>),
    "world-csv":     Format(..., write=<export_csv world>,   read=<world CSV>),
    "metashape-xml": Format(..., write=metashape.write_xml, read=metashape.read_xml),
    "metashape-txt": Format(..., write=metashape.write_txt, read=metashape.read_txt),
}

def export_text(project: Project, fmt: str, image_sizes: ImageSizes = {}) -> str: ...
def import_text(text: str, fmt: str) -> Imported: ...
```

The CLI `--format` choices, the server's validation and the UI format select
all come from `FORMATS`, so a new format shows up everywhere at once.

### 2.3 Pixel convention: one constant per module

The project stores pixels in the COLMAP convention: origin at the top-left
corner of the top-left pixel, pixel centres at +0.5. Each module defines
`PIXEL_OFFSET`, with `x_file = x_colmap + PIXEL_OFFSET` on export and the
inverse on import, and cites its source in the docstring.

| Format    | Offset | Source |
|-----------|--------|--------|
| Metashape | 0.0    | **[verified]** Pro manual 2.1, App. "Camera models": centre of the top-left pixel = (0.5, 0.5). Confirmed by import tests: collimated points land on the targets. |
| ODM       | -0.5   | **[unverified]** not in ODM docs; inferred from OpenSfM `features.normalized_image_coordinates` (`x + 0.5 - w/2`) |
| ASP       | -0.5   | **[unverified]** docs only say "float, starting from 0" |
| MMVII     | ?      | **[unverified]** check in MMVII |

### 2.4 Image labels

- Project image names are paths relative to the image folder, with extension,
  e.g. `sub/IMG_01.jpg`.
- Each writer turns them into the software's label: Metashape uses the file
  stem (`IMG_01`), ODM and ASP the file name.
- Writers **refuse duplicate labels** (two images with the same stem in
  different sub-folders), listing them, instead of writing an ambiguous file.
- On import the existing matching applies: exact name, then stem, then the
  optional `match_regex`. It is split out of `parse_observations_csv` into
  `match_images()` so every format uses it.

### 2.5 CRS: one optional string on the project

- Add `crs: str | None` to `Project`, stored as an optional JSON key, so
  format v1 files still load. It holds what the source gave (WKT, `EPSG:xxxx`,
  PROJ string). No conversion, no pyproj.
- Readers that find a CRS return it in `Imported.crs`. The API sets
  `project.crs` if it is empty; if it differs, it keeps the project's value and
  warns.
- Writers that need a particular form check it and fail with a clear message
  (ODM needs any CRS; ASP needs a geographic one). The Metashape writer only
  writes WKT (see 3.2).
- Set it with CLI `--crs`, the UI (one text field in the export dialog), or by
  importing a Metashape XML / ODM file.
- World XYZ stays opaque, in the CRS axis order of the source. For geographic
  CRSs the expected order is lon, lat, h, as in the Metashape and ODM files.

### 2.6 Numbers

World coordinates are written with `repr(float)`: lossless and shortest. The
current `.4f` in the world CSV is wrong for geographic coordinates (1e-4 deg ≈
11 m) and is fixed too. Pixels use `.3f`.

## 3. Round 1: Metashape (`interop/metashape.py`)

Functions: `write_xml`, `read_xml`, `write_txt`, `read_txt`; constants
`PIXEL_OFFSET = 0.0`, `XML_VERSION = "1.2.0"`.

### 3.1 Markers XML: what Metashape needs **[verified by import tests, Metashape 2.1]**

Every row below was established by importing test files from `sandbox/` into a
fresh project (16/10 images) and into a chunk holding the 16/10 and 24/10
images, and checking the markers on the images.

| Element / attribute | Needed? | Evidence |
|---|---|---|
| `<sensors>` with `id`, `label`, `type="frame"`, `<resolution>` | **yes** | without them (C1) no markers appear; minimal sensors (M1, M2, F1) work |
| `sensor_id` on every `<camera>` | **yes** | without it (F2) no markers appear |
| sensor ids/labels equal to the project's | **no** | one generic sensor shared by all cameras works (H1, M2, T1) |
| project calibration preserved | **yes** | after T1 the sensors' calibration values were unchanged |
| `<camera label>` | **must match** the project's camera label = image file stem | 16/10 labels in a 16/10-only chunk work; 24/10 labels there show nothing (G1, G2) |
| `<camera id>` and `<sensor id>` values | **arbitrary**, file-local | ids 50/70 and sensor 9, which exist in no project, work (G4) |
| marker ids | arbitrary, file-local | renumbered ids work (C4) |
| `pinned="true"` on `<location>` | write it | all working files have it |
| `<reference x y z enabled>` on a marker | optional | a projection-only marker works (T3) |
| marker with no `<location>` | allowed | listed in the Reference pane without projections (T3) |
| `sxyz` on `<reference>` | optional | sets the marker's world accuracy (T2: 0.01) |
| `<chunk><reference>` CRS (WKT) | optional, **write it when known** | sets the chunk CRS (T2); without it the import **resets the chunk CRS to Local** (T1) |
| `<settings>`, `<components>`, `<transform>`, `<region>`, `next_id`, camera `<orientation>`, covariances | **no** | C2, C3, M1, M2 |
| `<document version>` | `1.2.0` | `1.2.0` and `1.7.0` both work (G1–G4) |

Behaviour to document:
- **Importing replaces all existing markers in the chunk** (confirmed). The UI
  export button and the README say so.
- Cameras are matched by label, not by id, so no template file from the target
  project is needed.

Earlier "failures", explained, so they are not re-investigated:
- markers ~15 px off: the 16/10 collimation was placed on 24/10 images;
- no markers: the file's camera labels did not exist in that chunk.

### 3.2 `write_xml(project, image_sizes)`

```xml
<?xml version="1.0" encoding="UTF-8"?>
<document version="1.2.0">
  <chunk label="Chunk 1" enabled="true">
    <sensors>
      <sensor id="0" label="gcp-collimator 6000x4000" type="frame">
        <resolution width="6000" height="4000"/>
      </sensor>
    </sensors>
    <cameras>
      <camera id="0" sensor_id="0" label="cam01_canon_rgb_2026_10_16_150000"/>
    </cameras>
    <markers>
      <marker id="0" label="D63">
        <reference x="6460.1458" y="10872.68" z="1975.7364" enabled="true"/>
      </marker>
    </markers>
    <reference>LOCAL_CS[...]</reference>      <!-- only if project.crs is WKT -->
    <frames>
      <frame id="0">
        <markers>
          <marker marker_id="0">
            <location camera_id="0" pinned="true" x="779.439" y="1576.393"/>
          </marker>
        </markers>
      </frame>
    </frames>
  </chunk>
</document>
```

- One generic sensor per distinct image size, labelled `gcp-collimator WxH`.
  Sizes come from `image_sizes`. A missing size is an error naming the image,
  e.g. when the image folder is missing.
- Cameras: only images with observations, ids `0..n-1` in sorted order, label =
  file stem; duplicate stems are an error (2.4).
- Markers: every point. `<reference>` only if the point has world
  coordinates, `enabled="true"`. Projections: every observation, `pinned="true"`.
- CRS: written only if `project.crs` looks like WKT (starts with `PROJCS`,
  `GEOGCS`, `GEOCCS`, `COMPD_CS`, `LOCAL_CS` or a WKT2 keyword). An `EPSG:` or
  PROJ string is not written, with a warning. Whether Metashape accepts
  `EPSG::xxxx` there is **[unverified]**.
- Built with `xml.etree.ElementTree` + `ET.indent`; the prototype is
  `sandbox/make_metashape_xml.py`.

### 3.3 `read_xml(text)`

Reads the subset above from files written by Metashape (tested on the sample
`metasahpe_markers.xml`, `document version="1.7.0"`, and on our own files):

- `camera id → label`, `marker id → label`.
- `<reference>` with `enabled="true"` → world. Disabled references are skipped,
  each with a warning: in the sample they can be meaningless local values
  (`point 4`: x=0.059) next to real check points (`point 12`, `RIFUGIO`).
  Reading them as check points is the open topic in section 8.
- Every `<location>` of `<frame id="0">`, pinned or not. If there are several
  frames, warn and use frame 0.
- `<chunk><reference>` text → `crs`.
- Everything else (sensors, calibration, covariances, transforms) is ignored.

### 3.4 Reference text: world coordinates only

Source **[verified]**: Metashape Pro manual 2.1, "Example of a reference
coordinates file":
- one record per line, separated by tab / space / `;` / `,`;
- lines starting with `#` are comments;
- records are matched to markers by label, case-insensitively, with columns
  chosen in the Import CSV dialog.

`write_txt`: tab-separated, only points with world coordinates.

```
# label	X	Y	Z
D63	6460.1458	10872.68	1975.7364
```

To use it in Metashape: Reference pane → Import → columns label=1, X=2, Y=3,
Z=4, and accept creating the missing markers.

`read_txt`: skip `#` lines, then a label plus the first three numeric columns.
**[unverified]** The layout of Metashape's own *Export Reference* output (extra
error and estimate columns, sections) needs a sample before the reader is
relied on for Metashape's own files.

### 3.5 Tests (short)

- `tests/data/metashape_markers.xml`: the sample trimmed to 2 cameras and 3
  markers, one with a disabled reference. Reading it gives the right labels,
  D63/cam01 = (777.544983, 1575.51392), and skips the disabled reference with a
  warning.
- Round trip: project → `write_xml` → `read_xml` → `merge` gives the same
  points (images matched by stem).
- `write_xml` refuses duplicate stems and missing image sizes.
- `write_txt` golden string, plus round trip.

## 4. `api.py`: the Python API

Thin, function-based, typed. It owns the logic that is now duplicated between
`cli.main` and `server.import_markers` / `Session`.

```python
def open_project(path: Path | str) -> Project
    """Load a project JSON, or a new empty Project if the file does not exist."""

def save_project(project: Project, path: Path | str) -> None  # existing, re-exported

def list_images(project: Project) -> list[ImageInfo]
    """Images of project.sources.image_dir: name, width, height (header-only read)."""

def load_orientation(project: Project) -> tuple[Orientation, list[str]]
    """COLMAP orientation from project.sources (or NoOrientation) + warnings."""

def import_file(
    project: Project, path: Path | str, fmt: str,
    image_names: Iterable[str] | None = None, match_regex: str | None = None,
    overwrite: bool = False,
) -> ImportReport
    """Read any registered format and merge it into the project."""

def export_file(project: Project, path: Path | str, fmt: str) -> list[str]
    """Write any registered format; returns warnings (e.g. CRS not written)."""

def predict(project: Project, label: str, orientation: Orientation | None = None)
    -> dict[str, ImageStatus]
    """Per-image predictions/residuals for one point (wraps predict_point)."""

def formats() -> list[Format]
    """The registered formats (for scripts and --help)."""
```

```python
@dataclass
class ImageInfo:
    name: str
    width: int
    height: int


@dataclass
class ImportReport:
    world: int = 0  # world coordinates set
    imported: int = 0  # observations added
    kept: int = 0  # observations not overwritten
    unmatched: list[str] = field(default_factory=list)  # image labels with no image
    warnings: list[str] = field(default_factory=list)
```

- `import_file` = `interop.import_text` + `match_images` + `merge_world` +
  `merge_observations` + CRS handling (2.5). `image_names` defaults to
  `list_images(project)`. The CSV paths of today go through it too.
- `export_file` computes image sizes with `list_images` and calls
  `interop.export_text`.
- `server.Session` keeps only state, locking and saving. It calls
  `list_images`, `load_orientation`, `import_file` and `export_text`.
  `cli.main` only parses arguments and calls the API.
- `__init__.py` re-exports the API functions plus the data model, so
  `import gcp_collimator as gc` is enough:

```python
import gcp_collimator as gc

project = gc.open_project("collimation.json")
report = gc.import_file(project, "markers.xml", "metashape-xml")
print(report.imported, report.unmatched, report.warnings)
gc.export_file(project, "gcp_list.txt", "odm")  # round 2
gc.save_project(project, "collimation.json")
```

- One flat module, not a sub-package: it is a facade of about ten functions.
  Split it only if it grows past that.
- The HTTP endpoints stay the UI's private interface. Scripts use the Python
  API, not HTTP.

## 5. CLI, server and UI

- **CLI:** `--import FILE` (repeatable) and `--export FILE`, each with
  `--format NAME`. The choices come from `FORMATS`; the default is guessed from
  the extension only when unambiguous (`.csv` → markers-csv), otherwise
  required. Also `--crs STRING`. `--world`, `--observations`, `--export-csv`
  and `--csv-style` stay as aliases.
- **Server:** `GET /api/export?format=` and `POST /api/export/save {format}`
  replace the `style` variants. `GET /api/formats` lists the formats for the UI.
  `POST /api/import` gains an optional `file` + `format` pair next to the
  existing fields and returns the `ImportReport` as JSON.
- **UI:** the two export buttons become one format `<select>` + Export, with a
  note on Metashape XML that importing it replaces the chunk's markers. The
  import dialog gets a "file from other software" picker with a format
  `<select>`. One CRS text field.

## 6. Round 2: other software (planned, not implemented)

Each is one module in `interop/` with `write`, `read` and `PIXEL_OFFSET`, plus a
registry entry. Before each, do what was done for Metashape: get a real file
from the software, then test an exported file in it.

### 6.1 OpenDroneMap: `interop/odm.py`, `gcp_list.txt` **[verified: docs.opendronemap.org/gcp]**

```
EPSG:32632                                   <- line 1: PROJ string | EPSG:xxxx | "WGS84 UTM 32N"
geo_x geo_y geo_z im_x im_y image_name [gcp_name] [extra...]
544256.7 5320919.9 5 3044 2622 IMG_0525.jpg D63
```

- One line per observation of a point with world coordinates, separated by
  tabs or spaces. The image name includes the extension.
- Export needs `project.crs`; it is an error if missing.
- Import: header → `crs`. Repeated world coordinates for a label → take the
  first, warn if they differ by more than 1 mm. A missing label → `x_y_z`.
- Pixel offset -0.5 **[unverified]**: confirm in OpenSfM `opensfm/features.py`
  and with a test in ODM before release.
- No check-point flag in this file.

### 6.2 Ames Stereo Pipeline: `interop/asp.py`, `.gcp` **[verified: stereopipeline docs, bundle_adjust §16.5.9]**

```
id lat lon height sigma_x sigma_y sigma_z  img1 col row sigma_col sigma_row  img2 ...
5 23.7 160.1 427.1 1.0 1.0 1.0 image1.tif 124.5 19.7 1.0 1.0 image2.tif 254.3 73.9 1.0 1.0
```

- Integer ids: write id = index, plus `{stem}.gcp.labels.csv` (`id,label`).
  Labels are not put in comments: only `# sigma_frame:` is documented.
- Lat/lon in degrees, height above the datum set with `--datum`. Export refuses
  unless `project.crs` is geographic; reprojection is out of scope. Swap our
  lon, lat to ASP's lat, lon.
- Sigmas: module constants (1.0 m, 1.0 px).
- Image name: basename. **[unverified]** whether ASP matches a basename against
  a full path given on the command line.
- Pixel offset -0.5 **[unverified]**.
- Import: id, lat/lon/h and the repeated 5-field groups; labels from the
  sidecar CSV if present, else the id.

### 6.3 MicMac v2: `interop/mmvii.py` **[unverified: format not found online]**

- MMVII's docs are incomplete and its native GCP files have changed between
  versions. **Do not write MMVII's native files.** Write two text files and
  let MMVII's own importers convert them:
  - `{stem}_mmvii_gcp.txt`: `label X Y Z` (expected: `MMVII ImportGCP <file> NXYZ <set>`);
  - `{stem}_mmvii_mesim.txt`: `image label x y` (expected: an image-measure
    importer with a `NIXY`-style format).
- First run the importers' help in an MMVII install to fix the command names,
  the format letters and the pixel convention.
- Import from MMVII: deferred.

## 7. Implementation steps (round 1)

1. `project.py`: `Project.crs` (optional JSON key); `match_images()` split out
   of `parse_observations_csv`; `repr` for world coordinates. Existing tests pass.
2. `interop/base.py` + `interop/__init__.py` with the registry and the two CSV
   formats.
3. `interop/metashape.py` from the prototype, with the tests of 3.5.
4. `api.py`; move the duplicated logic out of `cli.py` and `server.py`;
   re-export from `__init__.py`. Existing tests pass unchanged.
5. CLI flags, server endpoints, UI select and CRS field.
6. README: a "Formats" table (format, extension, contents, CRS, pixel offset)
   and a "Python API" example; the Metashape notes of 3.1 (markers replaced,
   CRS reset to Local without a CRS).
7. Remove or git-ignore `sandbox/`. Keep the trimmed test file in `tests/data/`.

## 8. Open topic: check points (`Point.check`)

Kept open on purpose. The flag itself is implemented in the app
(`Point.check`, `"check"` in the project JSON, UI toggle, filter, control /
check summary); this section is what it means for the formats. Do it after round 1, since it needs no change to the
round 1 files: absent = control point.

Mapping, per format:

| Format | Export | Import |
|---|---|---|
| Metashape XML | `check` → `<reference enabled="false">`. In Metashape the Reference-pane checkbox is the control/check switch: checked = control point, unchecked = check point. | `enabled="false"` → `check=True`, **if the coordinates are real** (see below) |
| Metashape text | no flag in the file; the user sets it in the GUI | none |
| ODM | none in `gcp_list.txt` | none |
| ASP | none (only per-point sigmas) | none |
| MMVII | to be checked | to be checked |
| CSV | optional `check` column (0/1) | same |

Open questions to settle before implementing, using test files as for round 1:
1. **Disabled references with meaningless values.** In `metasahpe_markers.xml`
   unchecked markers are of two kinds: real check points (`point 12`,
   `RIFUGIO`) and markers with arbitrary local coordinates (`point 4`:
   x=0.059, y=-0.156) that were never surveyed. Importing both as check points
   would add garbage. Options: warn and let the user decide; or accept only
   when the coordinates are in a plausible range of the enabled ones; or add a
   `--include-disabled` flag. The default is to keep skipping them.
2. **Does a reference with `enabled="false"` survive a round trip through the
   import?** (T-series test: write `enabled="false"`, import, check the
   checkbox and the world values in the Reference pane.)
3. **What does a check point do to the other formats?** For formats without a
   flag, the options are: export all points anyway (a check point then becomes
   a control point, which defeats its purpose: warn), or skip check points in
   the control formats (ODM, ASP) and write them in a separate file. Default:
   skip and report how many were skipped; revisit if needed.
4. **API:** `export_file(..., include_check: bool = True)` and
   `ImportReport.check` (count) once the model has the flag.

## 9. Out of scope (keep it simple)

- CRS reprojection, datums, geoids (no pyproj).
- Per-point accuracy in the model. Possible later as `Point.sigma`
  (→ Metashape `sxyz`, ASP sigmas).
- Metashape project files (`.psx`), camera orientations, calibration.
- Auto-detecting formats from file contents.
