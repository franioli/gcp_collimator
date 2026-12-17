# Project storage: from JSON to SQLite

**Status:** not needed yet; JSON stays. Roadmap: [ROADMAP.md](../ROADMAP.md).

Not urgent: the project is one JSON file, rewritten atomically on every edit, with a
`.json.bak` from the start of the session. It is readable, diffs well, and has a
`version` field (format 2 since 0.3, one record per line: see [PLAN_COREGISTRATION.md](PLAN_COREGISTRATION.md) section 7).
The Belvedere project (3 points, 1,035 images, 527 matches) went from 596 KB (format 1) to
335 KB (format 2 without transforms) and 815 KB with 1,034 stored transforms.

What would hurt (estimates, to be measured on a real project): matches and drift
dominate the size and every edit rewrites all of it. 50 points over 250 images is ~12,500
matches, ~5 MB per save (fine); 500 points over 1,000 images is hundreds of MB (laggy).
No incremental writes, no partial reads, one writer.

**Start when** a project file passes ~20 MB, saving is slow, or several people need one
project. Two steps; the first may be enough:
1. **Still JSON:** matches and drift can be regenerated, so move them to a sidecar file
   (`<project>.matches.json`) or write them compactly. A project without the sidecar
   still loads.
2. **SQLite** (standard library, one file, atomic, incremental writes): tables `meta`,
   `sources`, `points`, `observations`, `matches`, `drift`, `masters`,
   `excluded_images`; an edit is one `INSERT` / `UPDATE`. JSON stays as the interchange
   format (`--export` / `--import`); the software exports do not change. Migration is an
   explicit `gcp-collimator convert PROJECT.json`, the JSON left untouched. Not HDF5 or
   Parquet: they suit arrays, not records edited one at a time. Tests: JSON → SQLite →
   JSON round trip, a failed write keeps the previous state, autosave on both backends.
   Risks: two backends to maintain; `.bak` becomes a copy of the `.db`; no hand editing,
   hence the JSON export.
