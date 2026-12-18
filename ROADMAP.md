# gcp-collimator: roadmap

Where the project is going, in short. [TODO.md](TODO.md) is the list of what to do next;
every item here that needs a design has its own file in [plans/](plans/) with the details.

## Where we are

Implemented and documented ([docs/](docs/), README):

- **Viewer and points:** 1 to 4 windows, plain or COLMAP-oriented images, predictions,
  residuals, epipolar curves; control and check points with statistics; JSON project, CSV.
- **Template matching:** block and series modes, acceptance policy, review.
- **Image coregistration** of series: transform of each image to its master, robust fit,
  JSON export, project format 2.
- **Interoperability:** Metashape (XML, reference text), import and export.
- **Quality:** per-point residuals, intersection angle, report with the control / check summary.
- **Releases:** PyPI and a GitHub release with a changelog on every tag; online demo.

## Next

In the order of [TODO.md](TODO.md).

| Topic | What is left | Plan |
|---|---|---|
| Coregistration | **transformation from image features** is built ([plan](plans/PLAN_FEATURE_COREGISTRATION.md)); next for it: a "stale" status, source and coverage in the Epochs table, drawing the mask in the viewer, optical flow, a nearer reference than the master ([moving master](plans/PLAN_MOVING_MASTER.md)); polish: faster exhaustive fit with 15+ markers (vectorise the hypotheses), "advance to the next" after a hand correction, check the method references in the docs | [PLAN_COREGISTRATION.md](plans/PLAN_COREGISTRATION.md) |
| Image quality | built: a series-relative score, Epochs column, remove below a threshold. Next: use the trained `iqclass` classifier (DINOv2 + labels, in `/home/francesco/dev/imge-quality`, data preparation only so far) as a second score source, e.g. by importing a CSV of image, usable score; skip or down-weight poor images in tracking instead of removing them; a "restore removed images" list | [usage guide](docs/usage.md) |
| Template matching | warp plane per point, re-triangulation, real-data validation, wide-baseline pairs | [PLAN_MATCHING.md](plans/PLAN_MATCHING.md) |
| Series | parallel matching (threads, same results whatever the count) | [PLAN_SERIES.md](plans/PLAN_SERIES.md) |
| Other software | OpenDroneMap, Ames Stereo Pipeline, MicMac v2; check points per format | [PLAN_FORMATS.md](plans/PLAN_FORMATS.md) |
| Orientation sources | Metashape camera XML; OpenCV calibration + poses; Sim3 to the world frame | (below) |
| Packaging | clean-install smoke test (CI on every push is in the TODO) | (below) |
| Docs | the Python and HTTP API sections are placeholders (`docs/usage.md` 9, `docs/matching_guide.md` 7) | |
| UI | workflow hints, accessibility, narrow screens | [PLAN_UI.md](plans/PLAN_UI.md) |

**Orientation sources.** Today only COLMAP gives predictions. Each source is a class
implementing the `Orientation` protocol: Metashape camera XML (frame model, Brown
distortion), OpenCV calibration + poses (omega / phi / kappa or quaternion), and a Sim3 to
the world frame (a file, or estimated from the points measured in 2 or more images, Umeyama).

**Packaging.** PyPI and the release workflow are done. Left: a clean-install smoke test, and
tests, ruff and mypy on the supported Python versions (the CI itself is in the TODO).

## Possible future

Useful, not needed soon. Each has a plan file when it needs a design.

- **Bundle adjustment with control points**, for real check-point statistics: an optional
  `[ba]` extra, run in a subprocess. [PLAN_ADJUSTMENT.md](plans/PLAN_ADJUSTMENT.md)
- **SQLite instead of JSON** for the project, when a file passes ~20 MB or several people
  edit one project. JSON stays for now. [PLAN_STORAGE.md](plans/PLAN_STORAGE.md)
- **Per-point accuracy** (sigma of the surveyed coordinates) in the model, the formats and
  the adjustment. [PLAN_ACCURACY.md](plans/PLAN_ACCURACY.md)
- **Moving master** for long series: coregister to a nearby reference and chain the
  transforms. [PLAN_MOVING_MASTER.md](plans/PLAN_MOVING_MASTER.md)
- **Rerun as a second front end**: read-only 3D and time-series inspection. Not a
  replacement of the editor. [PLAN_RERUN.md](plans/PLAN_RERUN.md)
- **Matching extras:** GPU backend and learned matchers; sub-pixel refinement against a
  target model (PLAN_MATCHING.md, section 9).
- **Large images:** TIFF / RAW converted to cached JPEG / PNG, a tiled pyramid above ~50 MP.
- **Undo** of the last edits, and a read-only mode.
- **Display aids:** magnifier loupe, toggle the labels of other points, marker size.
- **Link zoom around the mouse:** needs real matching to find the position
  ([PLAN_UI.md](plans/PLAN_UI.md)).
