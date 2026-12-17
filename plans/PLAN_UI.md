# UI plan

**Status:** phases 1, 2, 3, 6 done; 4 and 5 started. Roadmap: [ROADMAP.md](../ROADMAP.md).

Done since the first plan, besides the phases below: the left panel in named blocks
(Project, Import, Points, Images, Series, Review, Export, Help) and a viewer in named
blocks (toolbar, image windows, status bar, log panel); sortable and resizable table
columns; resizable side panel and log panel; review with multi-select and quick
accept / reject (Y / X, next image); Canc removes the selected images or points (asks
first); Ctrl+A in the active table; export cards (points, quality report, images).

| Phase | Status | Content |
|---|---|---|
| 1. Consistency and visual cleanup | **done** | Section spacing, labels, control heights; one pattern for settings rows and action buttons; compact helper texts. |
| 2. Workflow clarity | **done** | Done: panel order follows the flow (Project, Import, Points / Images, Series / Review, Export); "next step" hints in empty states. Rarely used options moved into collapsible **Advanced settings** (project mode / CRS) and **Matching options** (policy, rejected before). |
| 3. Feedback and interaction quality | **done** | Loading / disabled states for long actions; status and error messages; log panel; button copy and tooltips. |
| 4. Accessibility and keyboard UX | started | Done: accessible names for the blocks, toolbar role. Visible focus ring; names for tables, lists, inputs and icon-only buttons; `aria-pressed` on the window buttons; Tab and Space no longer hijacked from focused buttons; **Keys ?** button and `?` key open the guide; key hints in the review tooltips. Open: keyboard access to table rows. |
| 5. Responsiveness and density | started | Done: resizable side panel, log panel and columns; table heights. Narrow widths: toolbar wraps and drops group labels below 1000 px; below 720 px the side panel stacks above the viewer and windows stack vertically. Open: readability of dense areas. |
| 6. Viewer toolbar and settings | **done** | Toolbar for quick per-image actions (previous / next, zoom group, enhance, rotate); global options in the **Viewer settings** dialog; shortcuts (N / P, PgUp / PgDn, F, 1, C) stay the fast path. |

Deferred: collapsible or minimizable viewer windows (per-window collapse with quick
restore); a custom number of windows (more than 4) with a dynamic grid.

## Link zoom around the mouse (experimental)

The option "around the mouse" zooms the other windows around the same offset from the
selected point as the mouse has in the zoomed window. It is right only near that point:
it does not move the other windows to the true position of the mouse in their images.
Tried on the 16/10 model and dropped: the ray through the cursor cut at a depth was
wrong by 100 to 3000 px and invisible in ~40 % of positions; a local affine fit through
the tie points was good where they are (median 16 px) but declined for all four targets
and ~85 % of a coarse grid. Next step: find the real position by local matching (ZNCC of
the patch around the cursor, searched around the affine / offset guess), with the same
engine as the template matching. Make it the default only once it works.
