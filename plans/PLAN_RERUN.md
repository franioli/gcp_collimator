# Rerun as a second front end (visualization)

**Status:** evaluated, not started. Roadmap: [ROADMAP.md](../ROADMAP.md).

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
