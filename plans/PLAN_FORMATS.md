# Plan: interoperability with other software (file formats)

Goal: write and read the project's points (label, world XYZ, image observations,
check flag) in the file formats of other photogrammetry software.

**Status**
- Round 1, **Metashape (XML and reference text): implemented**, together with
  the Python API (`api.py`). User-facing documentation: README sections
  "Formats (other software)" and "Python API".
- Round 2 (ODM, ASP, MMVII): **planned, not started** (section 3).

Marks: **[verified]** = official docs, a real file or an import test in
Metashape; **[unverified]** = memory or inference, check before relying on it.

## 1. As built

```
src/gcp_collimator/
  api.py             # Python API; the CLI and the server call it
  project.py         # data model, JSON, CSV (the two CSV formats live here)
  interop/
    __init__.py      # FORMATS registry, export_text(), import_text()
    base.py          # Imported, Exported, Format, unique_labels
    metashape.py     # write_xml, read_xml, write_txt, read_txt
    # round 2: odm.py, asp.py, mmvii.py
```

- **One module per software**, holding both its reader and its writer: the
  format's knowledge (element names, pixel convention, label matching, CRS) is
  used in both directions. Adding a program = one file + one registry entry.
- Modules expose plain functions and constants and import from `base.py`, never
  from `interop/__init__.py` (no cycles). No `interop/csv.py` (it would shadow
  the standard `csv`).
- **Writers:** `write(project, image_sizes) -> Exported(text, warnings)`. Only
  Metashape needs the image sizes (`Format.needs_sizes`); `api.export_text`
  reads them from the image folder. Warnings (e.g. CRS not written) reach the CLI,
  the export dialog and the `X-Export-Warnings` header.
- **Readers:** `read(text) -> Imported(world, observations, crs, warnings)`.
  They do not see the project: matching image labels to project images is done
  once, in `api.merge_imported` (exact name, then file stem, then the optional
  `match_regex`; `project.match_images`).
- **Registry:** `FORMATS` is the single list of formats. The CLI choices, the
  server validation and the UI selects all read it.
- Format-specific choices are module constants, not options. Options are added
  only when a real need appears.

### 1.1 Pixel convention: one constant per module

The project stores pixels in the COLMAP convention: origin at the top-left
corner of the top-left pixel, pixel centres at +0.5. Each module has a
`PIXEL_OFFSET` (`x_file = x_colmap + PIXEL_OFFSET` on export, the inverse on
import) and cites its source.

| Format    | Offset | Source |
|-----------|--------|--------|
| Metashape | 0.0    | **[verified]** Pro manual 2.1, App. "Camera models": centre of the top-left pixel = (0.5, 0.5); import tests: collimated points land on the targets |
| ODM       | -0.5   | **[unverified]** not in the ODM docs; inferred from OpenSfM `features.normalized_image_coordinates` (`x + 0.5 - w/2`) |
| ASP       | -0.5   | **[unverified]** docs only say "float, starting from 0" |
| MMVII     | ?      | **[unverified]** check in MMVII |

### 1.2 Image labels

Project image names are relative paths with extension (`sub/IMG_01.jpg`). Each
writer builds the software's label: Metashape the file stem, ODM and ASP the
file name. Writers **refuse duplicate labels** (two images with one stem in
different sub-folders) instead of writing an ambiguous file.

### 1.3 CRS

`Project.crs: str | None` holds what the source gave (WKT, `EPSG:xxxx`, PROJ
string); no conversion, no pyproj. It is stored in the project JSON only when
set. Readers return the CRS they find; `merge_imported` sets it if the project
has none, and warns if it differs. Set it with `--crs`, the field in the Export
section, or by importing a file that carries one. Writers that need a particular
form fail or warn clearly (ODM needs any CRS; ASP a geographic one; Metashape
writes WKT only). World XYZ stays opaque, in the CRS axis order of the source
(for geographic CRSs: lon, lat, height).

### 1.4 Numbers

World coordinates are written with `repr(float)`: lossless. (A fixed number of
decimals loses precision for geographic coordinates: 1e-4 deg is ~11 m.)
Pixels use 3 to 5 decimals.

## 2. Metashape (`interop/metashape.py`, done)

### 2.1 Markers XML: what Metashape needs **[verified by import tests, Metashape 2.1]**

Established by importing test files into a fresh project and into a chunk with
two image sets, and checking the markers on the images.

| Element / attribute | Needed? | Evidence |
|---|---|---|
| `<sensors>` with `id`, `label`, `type="frame"`, `<resolution>` | **yes** | without them no markers appear; minimal sensors work |
| `sensor_id` on every `<camera>` | **yes** | without it no markers appear |
| sensor ids / labels equal to the project's | **no** | one generic sensor shared by all cameras works; the project's calibration is **not changed** |
| `<camera label>` | **must match** the project's camera label = image file stem | cameras are matched by label |
| `<camera id>`, `<sensor id>`, marker ids | arbitrary, file-local | ids 50/70 that exist in no project work |
| `pinned="true"` on `<location>` | write it | all working files have it |
| `<reference x y z enabled>` on a marker | optional | a projection-only marker works |
| marker with no `<location>` | allowed | listed in the Reference pane without projections |
| `enabled="false"` on `<reference>` | check point | coordinates, unchecked state and projections survive the import and the re-export |
| `sxyz` on `<reference>` | optional | sets the marker's world accuracy (0.01 tested) |
| `<chunk><reference>` CRS (WKT) | optional, **write it when known** | sets the chunk CRS; without it the import **resets the chunk CRS to Local** |
| `<settings>`, `<components>`, `<transform>`, `<region>`, `next_id`, camera `<orientation>`, covariances | **no** | |
| `<document version>` | `1.2.0` | `1.2.0` and `1.7.0` both work |

Behaviour to document (it is in the README): **importing replaces all markers
of the chunk**; without a CRS in the file the chunk CRS is reset to Local.

Earlier test "failures", explained so they are not re-investigated: markers
~15 px off were the 16/10 collimation placed on 24/10 images; no markers meant
the file's camera labels did not exist in that chunk.

### 2.2 `write_xml`

- One generic sensor per distinct image size (`gcp-collimator WxH`), sizes from
  the image folder (an unknown size is an error naming the image).
- Cameras only for images with measurements, ids `0..n-1`, label = file stem.
- Markers: every point. `<reference>` only with world coordinates,
  `enabled="false"` for **check points** (Metashape's control / check switch),
  otherwise `"true"`. Projections: every observation, `pinned="true"`.
- CRS: written only if `project.crs` is WKT; otherwise a warning.

Minimal output:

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
    <frames>
      <frame id="0">
        <markers>
          <marker marker_id="0">
            <location camera_id="0" pinned="true" x="779.439" y="1576.393"/>
          </marker>
        </markers>
      </frame>
    </frames>
    <reference>LOCAL_CS[...]</reference>   <!-- only if project.crs is WKT -->
  </chunk>
</document>
```

### 2.3 `read_xml`

Reads the subset above from files written by Metashape (tested on a real
`document version="1.7.0"` export and on our own files):
- `camera id → label`, `marker id → label`; world from references with
  `enabled="true"`; every `<location>` of frame 0 (a warning if there are more
  frames or chunks); `<chunk><reference>` → CRS.
- **Disabled references are skipped, with a warning listing the labels**: they
  can be real check points or markers never surveyed with arbitrary local
  coordinates, and the importer cannot tell them apart (see section 4). So the
  check flag written by `write_xml` is **not read back**: the exchange is one
  way.
- Sensors, calibration, covariances and transforms are ignored.

### 2.4 Reference text (world coordinates only) **[verified]**

Metashape Pro manual 2.1, "Example of a reference coordinates file": one record
per line, separated by tab / space / `;` / `,`; lines starting with `#` are
comments; records are matched to markers by label, case-insensitively; the
columns are chosen in the Import CSV dialog.

- `write_txt`: tab separated `# label X Y Z`, points with world coordinates.
  In Metashape: Reference pane → Import, columns label=1, X=2, Y=3, Z=4.
- `read_txt`: label + three coordinates, `#` lines skipped; the separator is a
  tab, else `;`, else `,`, else white space (labels with spaces work in tab or
  `;` files).
- **[unverified]** The layout of Metashape's own *Export Reference* file (extra
  error and estimate columns, sections) needs a sample before `read_txt` is
  relied on for it.

## 3. Round 2: other software (planned, not started)

Each is one module in `interop/` with `write`, `read` and `PIXEL_OFFSET`, plus a
registry entry. Before each, do what was done for Metashape: get a real file
from the software, then test an exported file in it. Decide there what to do
with check points (section 4).

### 3.1 OpenDroneMap: `interop/odm.py`, `gcp_list.txt` **[verified: docs.opendronemap.org/gcp]**

```
EPSG:32632                                   <- line 1: PROJ string | EPSG:xxxx | "WGS84 UTM 32N"
geo_x geo_y geo_z im_x im_y image_name [gcp_name] [extra...]
544256.7 5320919.9 5 3044 2622 IMG_0525.jpg D63
```

- One line per observation of a point with world coordinates, tab or space
  separated; the image name includes the extension.
- Export needs `project.crs` (an error if missing).
- Import: header → `crs`. Repeated world coordinates for a label → take the
  first, warn if they differ by more than 1 mm. A missing label → `x_y_z`.
- Pixel offset -0.5 **[unverified]**: confirm in OpenSfM `opensfm/features.py`
  and with a test in ODM before release.
- No check-point flag in this file.

### 3.2 Ames Stereo Pipeline: `interop/asp.py`, `.gcp` **[verified: stereopipeline docs, bundle_adjust §16.5.9]**

```
id lat lon height sigma_x sigma_y sigma_z  img1 col row sigma_col sigma_row  img2 ...
5 23.7 160.1 427.1 1.0 1.0 1.0 image1.tif 124.5 19.7 1.0 1.0 image2.tif 254.3 73.9 1.0 1.0
```

- Integer ids: write id = index, plus `{stem}.gcp.labels.csv` (`id,label`).
  Labels are not put in comments: only `# sigma_frame:` is documented.
- Lat/lon in degrees (swap our lon, lat), height above the datum given with
  `--datum`. Export refuses unless `project.crs` is geographic; reprojection is
  out of scope.
- Sigmas: module constants (1.0 m, 1.0 px) until the model has per-point
  accuracy ([PLAN_ACCURACY.md](PLAN_ACCURACY.md)).
- Image name: basename. **[unverified]** whether ASP matches a basename against
  a full path given on the command line.
- Pixel offset -0.5 **[unverified]**.
- Import: id, lat/lon/h and the repeated 5-field groups; labels from the
  sidecar CSV if present, else the id.

### 3.3 MicMac v2: `interop/mmvii.py` **[unverified: format not found online]**

- MMVII's docs are incomplete and its native GCP files have changed between
  versions. **Do not write MMVII's native files.** Write two text files and let
  MMVII's own importers convert them:
  - `{stem}_mmvii_gcp.txt`: `label X Y Z` (expected: `MMVII ImportGCP <file> NXYZ <set>`);
  - `{stem}_mmvii_mesim.txt`: `image label x y` (expected: an image-measure
    importer with a `NIXY`-style format).
- First run the importers' help in an MMVII install to fix the command names,
  the format letters and the pixel convention.
- Import from MMVII: deferred.

## 4. Open topic: check points (`Point.check`)

**Solved: storage.** The flag is part of the model and the project JSON
(`"check": true`, absent = control point), with the UI toggle, filter and
control / check summary.

**Open, on purpose: what each format does with it.** Not every program has the
concept, so each format decides when it is implemented, and states what it does
in its module docstring and in the README.

| Format | Export | Import |
|---|---|---|
| Metashape XML | **done**: `check` → `enabled="false"` | disabled references skipped with a warning: one way |
| Metashape text | no flag in the file | none |
| ODM | no flag in `gcp_list.txt` | none |
| ASP | no flag (only per-point sigmas) | none |
| MMVII | to be checked | to be checked |
| CSV | optional `check` column (0/1), not done | same |

Today only the Metashape XML writer uses the flag; the other writers ignore it,
so **their check points are exported as control points** and lose their role.

**Note, Metashape (not solved, on purpose):** the unchecked markers of a
Metashape file are of two kinds: real check points (`point 12`, `RIFUGIO` in the
sample) and markers with arbitrary local coordinates that were never surveyed
(`point 4`: x=0.059, y=-0.156). The importer cannot tell them apart, so it skips
them all and lists their labels. A plausibility check or an `--include-disabled`
flag is not worth the complexity for one program: the user adds the ones they
want as check points by hand, or fixes the file.

To settle per format when it is implemented:
1. A format without the concept (ODM, ASP, MMVII): export check points anyway
   (they become control points: say so), skip them and report the count, or
   write them to a separate file.
2. API: `export_file(..., include_check: bool = True)` and `ImportReport.check`
   (a count), only if more than one format needs them.

## 5. Out of scope

- CRS reprojection, datums, geoids (no pyproj).
- Metashape project files (`.psx`), camera orientations, calibration.
- Auto-detecting the format from the file contents.

Per-point accuracy (`Point.sigma`) is a feature of the app, not of one format:
see [ROADMAP.md](../ROADMAP.md).
