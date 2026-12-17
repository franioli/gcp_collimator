# Per-point accuracy

**Status:** idea, not started. Roadmap: [ROADMAP.md](../ROADMAP.md).

Surveyed points rarely share one accuracy (GNSS fix vs total station, height vs plan).
- Model: `Point.sigma: float | list[float] | None`, the 1-sigma of the world
  coordinates in metres (scalar or `(sx, sy, sz)`); optional `"sigma"` key in the project
  JSON, written only when set. UI: an editable column in the Points table.
- Formats: Metashape XML `sxyz` on `<reference>` (verified), ASP three sigmas per line,
  world CSV optional columns; ODM has none.
- Bundle adjustment: per-marker `sigma_m` (today one value for all markers).
- Not now: accuracy of the image measurements per observation.
