# TODO

- **fix**: finish and test the log panel.
- **bug**: when a user run the matching of a point on the series and rejects the matches, then it is not possible anymore to re-run the matching of that point on the series (matching seems to run from the log, but nothign changes in the GUI, i get no more points matched or to review)
- **improvement**: when reviewing the matched points, when user accept a match, automatically switch the image panel to the next image in the list, so that user can quickly review all the images. Also add keyboard shortcuts to accept/reject matches and move to the next image.
- **feature**: Possiblity to delete images from a project.
- **fix**: **Ctrl+A in the Images table**: today it only selects all points in the
  Points table (`selectAllShown`). It should select all the images shown by the
  list (respecting the "only images that may see the point" filter) and open
  them in the windows, like Ctrl+click does, so the Images table behaves like the Points table.

## UI

- **phase 1 · consistency and visual cleanup**. Done.
  - normalize section spacing, labels, and control heights across Project / Series / Review / Export.
  - use one consistent pattern for settings rows + action buttons.
  - improve section hierarchy with compact helper texts and clearer grouping.

- **phase 2 · workflow clarity**.
  - verify left-panel order follows real user flow: Project → Import → Points/Images → Series/Review → Export.
  - add contextual hints (“next step”) in empty or partial states (e.g. no reconstruction, no pending matches).
  - move less-used options to collapsible advanced settings where appropriate.

- **phase 3 · feedback and interaction quality**. Done.
  - standardize loading/disabled states for long actions (open/import/match/export).
  - improve status/error messaging area for better persistence and readability.
  - improve button copy and tooltips for clarity and consistency.

- **phase 4 · accessibility and keyboard UX**
  - review focus order and visible focus states for all interactive controls.
  - ensure labels/titles are consistent and screen-reader friendly.
  - improve keyboard discoverability for key actions (review, series matching, image navigation).

- **phase 5 · responsiveness and density**
  - improve behavior on narrow widths (wrap settings/action rows cleanly).
  - tune table heights and resizable areas to avoid excessive scrolling friction.
  - keep high-information areas readable without crowding.

- **phase 6 · viewer toolbar and settings architecture**
  - keep the top toolbar focused on **quick, per-image actions** only (prev/next image now; future contrast/brightness tools).
  - add a dedicated **zoom controls group** in the top toolbar: `zoom +`, `zoom -`, `reset/fit`. (Placeholder layout done)
  - move global view/layout options (windows count, link zoom mode, visibility filters, scale match) into a single **Viewer settings** entry point. Done.
  - evaluate two UX options for settings entry point:
    - modal/popup panel opened by one `Viewer settings…` button;
    - collapsible side panel section dedicated to viewer settings.
  - keep shortcuts (N/P, PgUp/PgDn, F, 1, C) as primary fast path; toolbar/settings should complement, not replace, keyboard flow.
  - ensure toolbar remains compact and stable when future image-processing commands are added.
  - deferred (future): add collapsible / minimizable viewer panes (per-window collapse with quick restore).
  - deferred (future): support custom window count (including >4) with dynamic grid and keyboard-friendly numeric input.
