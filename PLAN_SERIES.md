# Several series in one project

**Status:** phases 1 and 2 implemented (series tags and filter; Series tab with
scope selector, points, epochs, by-point / by-epoch review; `GET /api/series/<key>`;
review `items`). Phase 3 (across series) not started.

Plan for projects with more than one series (fixed cameras over time, e.g.
Belvedere `p2/…` and `p3/…`) that see the same markers. Matching engine:
[PLAN_MATCHING.md](PLAN_MATCHING.md); UI phases: [PLAN.md](PLAN.md) part B.

## 1. What is wrong today

- **Series look the same.** The Images table shows the bare file name; the
  folder, i.e. the series, is only in the tooltip. Epochs of `p2` and `p3`
  with similar timestamps cannot be told apart, nor can windows that show them.
- **The scope is implicit.** *Match series…* and *Master = this image* act on
  the series of the active image. Running on the wrong series takes one
  wrong click in a window.
- **Review is per point, over everything.** The Review list shows the pending
  matches of the active point in all images of all series. For a fixed camera
  the natural review unit is often the **epoch** (all points in one image,
  one drift), and that view does not exist.
- **The Match tab mixes three things:** a global matching run, the series list
  with its master, and the review.
- **Word clash:** "series" also names the label numbering of the **+** key
  (`gcp.026 → gcp.027`).

## 2. Decisions

1. **No extra tab.** The *Match* tab becomes the **Series** tab: a workspace
   scoped to one series. The rail stays at three entries (Points / Series /
   Export). Matching is an action on a set of images, not a place: it lives
   inside the scope it runs on. The options stay in Settings → Matching, and
   **R** stays global (any tab, any image).
2. **Points is global, Series is scoped.** Points is marker-centric: labels,
   world coordinates, check flag, accuracy, every image. Series is
   camera-centric: one series, its epochs, its matches, its review.
3. **Markers are shared by label.** World coordinates live on the point; a
   point is "in" a series only through its observations there. No data model
   change, no per-series copies of points.
4. **One view for every project type.** The scope selector lists each series
   and, if a reconstruction is loaded, *Oriented images (block)*. In a block
   project the selector has one entry, is hidden, and the tab is labelled
   *Match*. A mixed project (Belvedere: two series plus one oriented stereo
   epoch) uses all entries.
5. **The series definition stays the first folder.** Explicit series (glob or
   regex) only when a dataset needs it.

## 3. Phase 1: tell the series apart (everywhere)

Small and independent; it removes most of the confusion. Do it first.

- **Colour per series**, assigned from the sorted keys (palette of about 8),
  nothing stored. Shown as a chip with the key (`● p2`).
- **Images table** (Points tab): a *Series* column with the chip; default sort
  by series, then name; a `series: all / p2 / p3` filter next to the table.
  N / P already follow the table order, so they then stay within one series.
- **Viewer windows:** a series chip in the window header, before the image name.
- **Review rows:** the series chip.
- Rename the **+** key wording from "series" to "label prefix" (help, shortcut
  list, usage.md).

Files: `static/app.js` (`renderImages`, `imageSortValue`, `navList`, window
header), `static/index.html`, `static/style.css`.

## 4. Phase 2: the Series tab

```
Series  [● p2 ▾  (3 pending)]          248 images
Master  …_IMG_3217            [Set master = active image]
─ Points in p2 ─────────────────────────────────────
 Point    Master  Measured  Pend.  Rej.
 gcp.01     ✔     241/248     3     4
 gcp.02     ✔      12/248     0     0
 gcp.05     –       0/248     –     –     (not in master: cannot match)
 [Match selected…]  [Match all measured in master…]
 120 / 248 images  [Cancel]
─ Epochs ───────────────────────────────────────────
 Image          Meas.  Pend.  Drift to master
 …_3217 (M)      14     0     –
 …_3218          12     2     similarity 0.6 px, 13/14
─ Review   (● by point  ○ by epoch) ────────────────
 …
```

- **Scope selector.** Explicit; the run and review buttons use it, never the
  active image. When the user opens an image of another series (from Points,
  or by N / P), the selector follows; choosing a series in the selector
  opens its master (or first image).
- **Points in the series.** Every point (the list is global), with the columns
  counted in this series only. Points without a measurement in the master
  are greyed: they cannot be matched. The selection is shared with the Points
  tab (one `S.sel`).
- **Epochs.** One row per image of the series: measured, pending, rejected,
  drift to the master (`project.drift[target][master]`: kind, rms, inliers).
  A click opens the image. While the Series tab is open, N / P walk the
  epochs of the scope.
- **Review, two groupings:**
  - *by point*: the current list, limited to the series. One point across
    epochs, for spotting a jump.
  - *by epoch*: every pending match in the active image, all points drawn at
    once. One image and one drift, so the consistent matches are accepted
    together (*Accept all in this epoch*) and the odd one rejected.
  - Y / X, `]` / `[` and the multi-select work as today in both groupings.
- **Badges.** The rail badge keeps the total; the selector shows the pending
  count of each series.

### API

- `GET /api/series/<key>`: `images` (name, measured, pending, rejected, drift
  to the master or null), `points` (label, `reference` instead of `in_master`,
  measured, pending, rejected) and `pending` (label, image, score, peak_ratio, reason). Computed
  from the project on request; cheap at Belvedere scale (248 images × ~20
  points). Needed because the client only holds the matches of the active
  point (`S.detail`).
- `POST /api/match/review`: also accept `items: [{label, image}]`, so that one
  epoch review can touch several points in one call (one save, one log line).
- `/api/match` is unchanged: the tab sends the scope's images, as
  `matchSeries` already does.

Tests: a server test for `/api/series/<key>` on a two-series project (counts
are per series; a point measured only in `p3` is `in_master: false` for `p2`)
and one for review `items`.

## 5. Phase 3: across series (later, untested)

Cross-series matching only needs a **seed**: match from the master of series A
into the master of series B once, then propagate within B with the normal
series engine. Inside B the reference is then B's master, so the engine
needs no change for the propagation itself.

- Engine: today `_series_reference` accepts a reference only from the same
  series (`refine.py`). The seed is a separate single-pair step, block-like:
  the template is warped by a homography between the two masters, fitted from
  the points measured by hand in both (`fit_drift` without the fixed-camera
  limits on scale and rotation), or with the existing warp options when a
  reconstruction orients both.
- UI: in the scope of B, *Seed from series… [A]*. It matches the selected
  points into B's master only; results go to the review. It is enabled when
  both masters share enough hand measurements (≥ 4 for the homography).
- Expected to work for similar viewpoints only. On Belvedere, single-click
  wide-baseline pairs give 0-2 of 7 (TODO.md); p2 / p3 is such a case.

Possible later: "same epoch, other series" in window 2 (pair `p2` and `p3`
images by the timestamp in the name). Not planned.

## 8. Parallel matching (to do)

Series matching is a loop over target images, and each target is independent
once its reference and drift are known. The wide search per epoch and the
local search per point can run on a thread pool, one task per target image.

- Split `_match_series` so that the drift of a target is computed first, then
  its points are matched in parallel; the drift of an epoch never depends on
  another epoch of the same run (the bank does read other epochs, so it reads
  them only from the project as it was at the start of the run).
- Only one thread writes to `Project` (matches and observations); workers
  return `Match` records, merged in the order of the image list, so the result
  does not depend on the thread count.
- Progress and Cancel: the counter and the cancel check stay in the main
  thread; a cancelled run keeps the targets already merged.
- OpenCV releases the GIL in its C code, so threads should help; measure on
  Belvedere (one series, 248 images) before choosing processes instead.
- A `workers` option (default: the number of cores, capped at 8) in the
  matching settings and the CLI `match` command.

Tests: the same report with 1 and 4 workers on a small synthetic series.

## 6. Not doing

- A separate *Template matching* tab.
- Per-series point lists or copies of points.
- Explicit series definitions (see decision 5).

## 7. Order and docs

1. Phase 1 (UI only).
2. Phase 2: API first (with tests), then the tab.
3. Phase 3 when phase 2 has been used on Belvedere.

Docs to update with each phase: `docs/usage.md` (panels table, troubleshooting),
`docs/matching_guide.md` (series project section), the in-app help *Series &
matching*.
