# Bundle adjustment with control points (real check statistics)

**Status:** idea, not started. Roadmap: [ROADMAP.md](../ROADMAP.md).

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
