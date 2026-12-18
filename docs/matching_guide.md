# Template matching guide

How to find a point that you measured by hand in some images in the other images,
for the two kinds of project:

- **Block project**: images oriented by a COLMAP reconstruction (a camera block).
- **Series project**: images of **one fixed camera at several epochs**, one folder per
  camera.

For measuring points by hand and for the app in general see
[usage.md](usage.md). How the matching works inside, and how it was evaluated, is in
[matching_methods.md](matching_methods.md).

Contents: [1 Basics](#1-basics) · [2 Block or series](#2-which-mode-block-or-series) ·
[3 Block project](#3-block-project-oriented-images) ·
[4 Series project](#4-series-project-a-fixed-camera-over-time) ·
[5 Review](#5-reviewing-the-matches) · [6 Parameters](#6-parameters) ·
[7 API](#7-api-placeholder) · [8 Troubleshooting](#8-troubleshooting) ·
[9 Cautions](#9-cautions)

---

## 1. Basics

**Install** the `match` extra (OpenCV). Block projects also need `colmap` (pycolmap):

```bash
uv tool install ".[colmap,match]"     # or: pip install ".[colmap,match]"
```

**What it does.** A small image window (the *template*) is cut around your measurement in
a *master* image and searched in another image, near where the point should be. The
position found is stored as a **match** with its quality values.

**Matches are not measurements.** Your clicks and the *accepted* matches are
measurements: only those enter triangulation, statistics and exports. A match is
`pending` (waiting for review), `accepted` (it becomes a measurement), `rejected` (kept so
that it is not proposed again), or the search failed (`not found`, nothing is stored). A
match you correct by hand becomes a measurement marked `corrected`, without a score.

**Quality values** shown with each match:

| Value | Meaning |
|---|---|
| **peak ratio** | how unique the match is (best peak / second-best peak). Near 1: another place looks as good. The main criterion. |
| **score** | correlation at the best place (0 to 1). It falls with noise or changed light even for good matches, so it is not used as a criterion by default. |
| distance from the prediction / drift | how far the match is from where the orientation or the drift of the other points says it should be. |

**Policy.** What happens to a match once it is found (Settings → Matching → Review):

| Policy | What it does |
|---|---|
| **Auto** (default) | simple and fixed: accepts a match that passes the quality thresholds (peak ratio ≥ 1.3) and, **where something can check its position**, agrees with it. In a series that is the transformation of the other points, **only if the image has 4 or more markers**; with fewer, quality only. In a block project, the orientation's prediction. |
| **Advanced** | you choose the **checks** and how they **combine**, and can change the thresholds |
| **Manual** | never accepts: every match waits for review (the criteria are shown as hints) |

A match that is not accepted stays pending, or is rejected if you choose (`--reject-failed`).

**Advanced: the checks.** Switch on any combination (`--checks quality,geometry,temporal`):

- **Quality**: the peak ratio and the score reach their thresholds (*lowest peak ratio*, *lowest
  score*).
- **Geometry** (series): the match is compared with the transformation fitted *without* that point
  from the other points of the image, with the robust fit chosen for the project. It **agrees**
  within 1 px, **disagrees** beyond 3 px, in between it is neutral. It needs *markers needed* (4)
  points in the image and at least two of the others agreeing with each other.
- **Temporal** (series): the match is compared with the same point in its nearest images in time.
  The point's offset from where the other points predict it (their common motion removed) is
  compared with the median offset in up to 3 images before and 3 after that already have it
  measured or accepted. This suits a point that moves steadily *differently* from the others (on
  its own surface), where the geometry check would call every good match a disagreement. It
  agrees within 1 px and disagrees beyond 3 px. It needs one other marker in the image and 2
  neighbours, works from the master outward, and **takes precedence over the geometry check where
  it is available**. It finds *jumps*, not slow errors: a wrong match that follows the same offset
  as its neighbours passes it.

A check that cannot be made (too few markers, no neighbours) is left out, and the review hint
says why; if no check is left, quality decides.

**Advanced: how they combine** (`--combine`):

- **Strict** (`all`): accepted when quality passes and no geometric check disagrees. Otherwise
  pending.
- **Tolerant** (`rescue`): as strict, and also **accepted** when a geometric check *agrees* even if
  quality fails, down to a *lowest peak ratio on geometry* of 1.1 (the reason says "by geometry");
  and **rejected** when quality fails *and* a geometric check disagrees. A strong match that
  disagrees stays for review.

So *Quality only* is `quality` + strict, the old behaviour of auto with geometry is `quality,geometry`
+ strict, and "accept a weaker match that agrees with the others" is `quality,geometry` or
`quality,temporal` + tolerant. The thresholds are not calibrated on real images.

**Needs a decent number of markers.** The geometry check compares a point with the others, and
the transformation of the others is only trustworthy if some of them agree. With fewer than
*markers needed* in the image, or with fewer than two of the others agreeing with each other, the
check is skipped. Track all the points together in one run, or have the others already measured.
With three markers per image the geometry check can do little; lower *markers needed* to 3 only if
your points move rigidly together.

**Other measured points count.** The transformation and the geometry checks use every point of the
project that is measured in both the reference and the target image, not only the points tracked in
this run. Tracking one point on its own is therefore judged against the markers already there.

**Where the transformation comes from.** *Settings, Coregistration, Estimate the transformation
from* (`--transform off|features|markers`, saved in the project; new projects start with *off*):
*image features* use the transforms estimated on request from image features (see below), *markers*
fit one from the points seen in both images at every tracking step, *off* estimates none. With
*off* each point is searched alone in the wide window around its old position, refined around the
result, and accepted on quality only (the policy then works as an advanced one with the quality
check only); use it when the points do not move together, or to see what the matcher finds on its
own. With *image features*, the prediction comes straight from the stored transform (no wide pass
is needed), and the geometry and temporal checks measure against it, so they do not depend on how
many markers an image has. An image with no feature transform is tracked as *off*.

**Where results are saved.** In the project file: the measurements of each point, its
`candidates` (pending and rejected matches), and, for series, the master of each series and
the coregistration transform of each image. Nothing else changes. All positions are in the
pixels of their own image: nothing here moves a stored point.

## 2. Which mode: block or series

| | Block | Series |
|---|---|---|
| Images | oriented by a COLMAP reconstruction | one fixed camera, several epochs |
| Folder layout | anything | one folder per camera: `p2/…`, `p3/…` |
| Needs | reconstruction (extra `colmap`) | nothing but the images |
| The search starts at | the position predicted from the orientation | the old position, shifted by the drift of the other points |
| Reference (template) | the manual measurement with the lowest residual | the master image |
| GUI | key **R** for one image; batch from the command line | *Series* panel, *Track selected points…*, key **R** |
| Command line | `gcp-collimator match PROJECT` | `gcp-collimator match PROJECT --mode series` |

In the GUI the mode follows the **project type** (*Images* panel: auto / series /
block). In a block project the *Series* panel is hidden and **R** works in block mode;
in a series project **R** and *Track selected points…* work in series mode for the images of a
series. The command line does not read the project type: you choose with `--mode`.

---

## 3. Block project: oriented images

### Set up

1. Load the images and the reconstruction (*Load images…*, *Load reconstruction…*, or
   `--reconstruction`). Set **georeferenced** only if the world coordinates are in the
   reconstruction's frame.
2. Measure the point by hand in at least one image; **two or more** give a much better
   prediction. Check the project type is *auto* or *block*.

The search starts at the **predicted position**:

| Prediction | When | Quality |
|---|---|---|
| `triangulated` | two or more measurements | good |
| `world` | georeferenced model with world coordinates, any number of measurements | good |
| `depth` | a single measurement, not georeferenced | a guess along the epipolar curve; often too far off |

### Run it in the GUI

1. Select the point. Open an image where it is not measured (the orange circle is the
   prediction).
2. Optionally set the options in *Settings → Matching* (see [the options](#the-options-panel)).
   Press **R**. The search window is ±40 px around the prediction; the result is a
   yellow dashed ring with its peak ratio, and appears in the *Review* panel. **R** is
   always manual: nothing is accepted without your decision.
3. **Y** accepts, **X** rejects ([5 Review](#5-reviewing-the-matches)).

To process many points and images at once use the command line.

### The options panel

*Settings → Matching* (rail at the bottom left, or the wrench button in the *Template matching*
box) holds the options of **R** and *Track selected points…*; they are kept for the session. They are
in four groups: **Matcher** (method, masks folder), **Review** (match policy, existing matches, re-track measurements),
**Series projects** (template bank) and **Block mode** (template warp, search band, back-check
limit). The last two are grayed out, with the reason, when they do not apply to the project. While a matching runs, the **Match**
panel shows how many point-image pairs are done and a **Cancel** button: it stops after
the current point and keeps what was matched.

| Option | Meaning | Command line |
|---|---|---|
| Method | `robust` (default), `zncc`, `oc` | `--preset` |
| Match policy | `auto` (default), `advanced` (checks and how they combine, thresholds) or `manual` (**R** is always manual); *Estimate a transformation while tracking* | `--policy`, `--checks`, `--combine`, `--no-transform` |
| Existing matches | what to do where the point was already tracked: *skip images that have a match*, *retry the rejected matches* (accepted ones are kept), or *re-track all matches* (every match, accepted, pending or rejected, is replaced) | `--existing keep\|rejected\|all` (`--retry-rejected` = `rejected`) |
| Also re-track measurements | also search where the point is measured by hand or imported, with no match behind it. The measurement is replaced only if the new match is accepted; otherwise the new match waits for review, with its score, and the measurement stays. The master is never matched | `--measurements` |
| Template warp | block: resample the template with a local plane (`facing`, `bisector`, `vertical`); `vertical` for the ground of a georeferenced block | `--warp` |
| Search band | block mode only (needs oriented images), one measurement: distance [px] from the epipolar curve (default 4; 15-40 if the orientation is rough) | `--band-px` |
| Image coregistration model | series projects only: the model fitted to the motion of each image from the markers, to predict the points and coregister the images: auto, translation, similarity or homography; saved in the project (see [the model](#the-coregistration-model)) | `--drift-model` |
| Robust fit | series projects only: how the fit ignores a wrong marker: exhaustive (default), ransac, lmeds, magsac (homography) or least_squares; saved in the project (see [robust fit](#robust-fit)) | `--drift-robust` |
| Template bank | series projects only: also try the templates of this many nearest marked images, keep the best score (0: reference only); see [the template bank](#the-template-bank) | `--bank` |
| Back-check limit | block mode only: the match is searched back in the reference image and must land within this distance [px] of the original point (0: off) | `--max-back-px` |
| Masks folder | folder **on the machine running the app** with one `.png` per image, same relative path (`a/b.jpg` → `a/b.png`); black pixels of the reference are not used | `--masks` |

### Run it from the command line

The project must already contain the image folder, the reconstruction and the
georeferenced flag (set them in the app, or start it once with `--reconstruction`).
Close the app on that project first.

```bash
gcp-collimator match gcps.json --labels gcp.001,gcp.005 --policy manual
gcp-collimator match gcps.json --policy auto                 # all points, accept the good ones
```

Block mode is the default. Without `--labels` all points are processed; without
`--images` every image that lacks the point is tried.

### What is checked

A match is sent to review (or rejected) when: its peak ratio is below 1.3; it is more
than 5 px from the `triangulated` / `world` prediction; with `depth`, it is more than
5 px from the epipolar curve; or a refinement step failed.

### Limits

- Needs a **good prediction**. On the Belvedere stereo pair (two cameras 10 m apart, one
  measurement hidden, no georeferencing) the guess was 20 to 2600 px off and no point was
  found. With georeferenced world coordinates (enrich nadir 2: six hidden projections)
  every match was within 0.6 px of the original manual measurement.
- With **one** measurement the point is searched along the epipolar curve (`band_px`,
  default 4 px: raise it to 15-40 px if the orientation is rough) and the template can be
  warped with a local plane (`--warp facing|bisector|vertical`). The plane must be a good
  assumption (`vertical` for the ground in a georeferenced block): a wrong one fails like
  no warp. Details: `docs/matching_methods.md`, section 8. On a wide-baseline pair of two
  different cameras (Belvedere) it still finds almost nothing: measure the point in a
  second image.

---

## 4. Series project: a fixed camera over time

### Set up

1. **Folder layout.** Put each camera in its own folder below the image folder, with
   the epochs inside:

   ```
   belvedere/
     p2/images/p2_20261016_145940_IMG_3217.JPG     <- epoch 16/10
     p2/images/p2_20261024_135932_IMG_3288.JPG     <- epoch 24/10
     p3/images/…
   ```

   The series of an image is the **first folder of its name**, so choose
   `belvedere/` as the image folder (*Load images…*, or the command-line argument): the
   names are then `p2/images/…`. If you choose `belvedere/p2` the first folder becomes
   `images`, which is not what you want. Images at the top level belong to no series.
   Images are ordered by name, so names should carry the date.
2. **Project type.** In the *Images* panel *project type* is *auto* (series when the
   folders contain series), *series project* or *block project*. A series project
   shows the *Series* panel. Saved in the project.
3. **Measure the points** by hand in one epoch of each camera, the **master**.
   Measure **at least three** points: the drift between epochs is fitted from them
   (see below).
4. **Set the master:** open the master image in the active window and press
   **Set current image as master** in the *Series* panel (again: *Clear master*). It is saved
   in the project and is used by the app, the command line and Python. Without a
   master, the earliest measured image of each point is used.
5. Existing measurements of the same images can be loaded from *Import markers…*; names are
   matched by file stem, so `p2_2026…JPG` finds `p2/images/p2_2026….JPG`.

### Run it in the GUI

- **One image:** select the point, open the image, press **R**. Series mode is used when
  the image is in a series of a series project.
- **The whole series:** select the points (Ctrl+click, Shift+click or Ctrl+A in the
  Points table; if none is selected the active point is used) and press
  **Track selected points…**. Choose the policy first (*manual*: review everything; *auto*:
  accept what passes; see **Policy** above). A confirmation shows the number of points and images; images
  where a point is already measured are skipped. One point over a series of 246 images took
  about 30 s (a repeat run with the images cached; the first run can take longer).
- Then review: [5 Review](#5-reviewing-the-matches). The status line shows the counts
  and the drift found for each image pair.

### Run it from the command line

```bash
# master 16/10, search 24/10, everything waits for review
gcp-collimator match belv.json --mode series \
  --master 'p2/*20261016*' --master 'p3/*2026_10_16*' \
  --images '*20261024*,*2026_10_24*' --policy manual

# all epochs of one camera, accept the good matches
gcp-collimator match belv.json --mode series --labels D63,D66 --policy auto

# measured only at 24/10: the matching runs backwards to 16/10 by itself
gcp-collimator match only24.json --mode series --images '*20261016*,*2026_10_16*'
```

`--master` and `--images` accept names or patterns as shown in the app (quote them so
the shell does not expand them); `--master` can be repeated, one per camera. Close the
app on the project first.

### What happens, per image that lacks the point

1. **Wide search.** Each point is searched near its old position, ±60 px.
2. **Drift.** The shift of the whole image (the camera moved a little between epochs)
   is fitted robustly from those matches and from the points you measured by hand in
   both images. The model grows with the number of points: a translation for 1 or 2, a
   similarity (rotation, scale, shift) for 3 to 5, a homography from 6.
3. **Local search.** Every point is matched again, ±8 px around the position the drift
   predicts. This match must agree with that position (within 3 px), and the drift must
   agree with enough points.
4. The result is stored as pending or accepted, as the policy says. This *tracking drift*
   only guides the run (and the predictions until you reload); it is not saved. The
   transforms that are saved are fitted from your measurements afterwards (next section).

With the policy *auto*, a match is accepted when: peak ratio ≥ 1.3, within 3 px of the
position the other points predict (when two of them agree with each other; otherwise of the
drift prediction), and no refinement step failed. See **Policy** in the basics.

### The transformation from image features

A fixed camera moves a little between epochs; markers alone (three, say) cannot describe that
motion well, and a wrong one bends the fit. Matching local features of each image against its
series master gives hundreds of correspondences, and a robust homography fitted to them is the
transform image -> master. It does not depend on how many markers there are.

1. Draw a **stable-area mask** per series, a PNG or JPEG of any size where **white is used and
   black is ignored**: leave out whatever moves or changes (glacier, snow, vegetation, water, sky).
   A rough mask is enough. Without one the whole image is used.
2. *Settings, Coregistration*: choose *Image features*, type the mask path of each series, press
   **Estimate now**. It runs on all the images with progress and *Cancel* (what is done is kept),
   a few minutes for a few hundred 24 MP images, and caches the matches next to the project
   (`PROJECT.cache/`), so a second run with other model or fit settings is fast. From the command
   line: `gcp-collimator transform PROJECT --mask p2=p2_mask.png --mask p3=p3_mask.png`.
3. Each image gets a transform with its matches, inliers, RMS and **coverage** (share of the image
   inside the hull of the agreeing matches). A fit whose matches cover little of the image
   (*Minimum coverage*) would run away outside them, so only a **shift** is accepted there (flagged
   `concentrated`, `reduced_model`: reliable near its matches only), and if a shift does not agree
   with the matches either, the image gets no transform. An image with too few inliers (*Minimum
   inliers*) gets none either, with the reason (hover the status line, or see the command's output).

Settings: *Method* (SIFT, robust to light and haze; ORB, faster and weaker), working width,
most features, ratio test, **search radius**, local contrast equalisation, *Model* and *Robust
fit* (MAGSAC++, RANSAC, LMedS), tolerance, minimum inliers, minimum coverage. The camera is fixed,
so a feature is matched only to master features within the *search radius* (150 px by default, full
resolution): every farther candidate is wrong, and dropping them gives about ten times more correct
matches in hazy images, where without it most images got no transform at all. *Debug figures:
every N-th image* writes a figure of the matches (agreeing green, others red, the mask outline on
the master) to
`PROJECT_debug/`: look at some to check that the matches lie on stable ground.

**Status.** For each series the Coregistration tab shows whether the transforms are *not estimated*,
*estimated, up to date*, or *settings, mask or master changed since: estimate again* (the button then
reads *Re-estimate now*). It compares what the transforms were estimated with (the settings that
change the result, the mask file, the master) with what is in use now; the debug option does not
count. In the Images table the **Coreg.** column shows `M` for the master, `✓` for an image with a
transform (`✓!` with a warning, `✓?` if stale, hover for the details) and `–` for none; a point is
predicted in an image through its transform, so an image marked `–` has no prediction. Tracking
uses stale transforms as they are, and says so.

### Judging the quality of the transforms

1. **Numbers per transform** (Epochs table, the Coreg. tooltip, the export): matches and inliers,
   RMS of the inliers [px, full resolution], coverage, warnings. Look for hundreds of inliers, RMS
   below the tolerance (about 1 px or less), coverage above the minimum and no warning.
2. **Against your own markers** (the independent check): map each marker measured in an image to
   the master with its transform and compare with its measurement in the master. The export
   (`coregistration-json`) lists this per marker (`residual_px`); a few tenths of a pixel to 1-2 px
   is good. Use markers on stable ground: a marker on a moving surface measures that motion, not
   the transform.
3. **By eye:** the difference view (**D**) warps the master onto the image; a good transform leaves
   no edges. The debug figures show where the matches lie: they should be spread over stable
   ground, not on vegetation or snow.
4. **Coverage and the farthest marker:** a transform is only as good as it is near its matches; the
   error grows towards the parts of the image that have none.

**Limits.** The mask must leave enough textured stable ground: on a hazy day, or with a mask that
keeps mostly snow and grass, few images will pass. A homography describes a camera that turns; a
camera that also shifts leaves parallax on near objects. The features are matched to the master
only: a single master far in time from an image makes matching harder (a nearer reference is a
planned extension). AKAZE is not offered: it is missing from the OpenCV build used here.

### The marker-based transformation

With the source *markers* the transform of each image is fitted from the markers measured in both
the image and the master, and again at every edit. It needs several well spread markers: with
three, a translation or similarity is all that can be checked.

### The coregistration model (markers)


A fixed camera still moves a little between epochs (wind, ground, temperature), so a marker is
at a slightly different pixel in each image. The **transform** of an image maps it onto the
**master** of its series (or, without a master, the first image with a marker):

```text
[u_master, v_master, 1]  ~  H · [u, v, 1]          (H: image → master)
```

A point measured at (u, v) in the image is at H·(u, v) in the master, and **warping the image
with H gives a coregistered image**, with no apparent displacement left. Your measurements are
never changed by it: they stay in the pixels of their own image, and the transform is stored
next to them. Points and images are transformed or warped afterwards, by whoever uses the
[export](usage.md#7-import-and-export).

It is fitted to the markers measured in both images (manual and accepted, not pending), in
the image → master direction so that the residuals are in master pixels, and refitted after
every edit. It is used inside the app only for guesses and display:

- to predict where each point is in an image, so only a small window is searched and a match
  that disagrees with the prediction is flagged;
- for the `series` predictions in the viewer, where the point is not measured;
- for the *Model* columns of the Epochs table, and the difference view (**D**: the image
  coregistered onto the master).

The model is chosen in *Settings → Matching → Series projects → Image coregistration model*,
or with `--drift-model`, and it is saved in the project. Changing it fits the transforms
again from the current markers.

| Model | What it describes | Markers needed |
|---|---|---|
| translation | a shift of the whole image | 1 |
| similarity | a shift, a rotation and one scale | 2 (auto: 3, to have one to check) |
| homography | a full change of view, exact for a camera that only turned or for a flat scene | 4 (auto: 6) |
| **auto** (default) | the simplest model the markers can check, richer only if it fits more markers or the same ones better by at least 0.01 px, and only if plausible for a fixed camera (scale within 10 %, rotation within 10 degrees) | |

With a chosen model the plausibility limits are not applied. With fewer markers than the model
needs, the next simpler one is used; the *Model* column of the Epochs table shows which. Only
what the markers cover is reliable: far from them the transform extrapolates, and a camera that
shifted adds a parallax that one model cannot describe. With three markers a homography cannot
be fitted.

### The Epochs table

One row per image of the series (Series tab). Displacements are image − master, in pixels.

| Column | Meaning |
|---|---|
| **Markers** | points measured in this image (your clicks and accepted matches, all points; not the master's) |
| **Pend.** | matches in this image waiting for review, **all points** together |
| **Score**, **Ratio** | the lowest match score and peak ratio of the points tracked here |
| **Pt dx, Pt dy** | displacement of the **selected point** (the mean if several are selected) |
| **Mean dx, dy, shift**, **Spread** | the same for **all markers** seen in both the image and the master; Spread is how much they differ from their mean (large: rotation, scale or a wrong marker) |
| **Model** | the transform fitted for the image: translation, similarity or homography. A **!** means *minimal* (no marker to spare, the fit cannot be checked) or *by prior* (equal fits, told apart by the fixed-camera prior) |
| **Model dx, dy** | the displacement of the image centre that the transform undoes; same sign as the marker displacements, so they compare |
| **Pts** | *agreeing / used*, e.g. `3/3`, `1/3`: of the markers measured in both the image and the master, how many the transform brings within 3 px of their master position |
| **RMS** | root-mean-square residual of the agreeing markers, in master pixels. It is 0, and says nothing, when they are only as many as the model needs |
| **LOO** | leave-one-out error: each agreeing marker is predicted by the model fitted without it, then the RMS of those errors. Not 0 when RMS is; empty when no marker can be spared |

Trust a row with `3/3`, a small RMS and a small LOO. A row with `1/3`, RMS 0 and a **!** is a fit
through one marker.

### Robust fit

A wrong marker (a bad match, a slip of the mouse) must not bend the transform. A model needs
*k* markers to be fixed exactly (translation 1, similarity 2, homography 4). With *k* + 1 markers
the fit can notice that something disagrees but not which marker; it needs *k* + 2 to find it
(the usual consensus argument of RANSAC; Fischler & Bolles 1981). With the three markers of
a typical series a similarity is on that limit. Choose the method in *Settings → Matching → Series
projects → Robust fit*, or with `--drift-robust`; it is saved in the project and tracking uses the
same one.

| Method | What it does |
|---|---|
| **exhaustive** (default) | tries every minimal subset of markers (up to 500, drawn with a fixed seed beyond that) and keeps the one that the most markers agree with, scored by the MSAC cost (the sum of min(r², tolerance²): of equal counts, the better fit wins). Where two fit equally well, the one that moves the image least beyond a shift wins (a fixed camera does not rotate much): the table then shows *by prior*. The winner is refitted by least squares on its markers. The same result every run |
| ransac | OpenCV RANSAC, random subsets |
| lmeds | OpenCV least median of squares: no pixel tolerance, up to 50 % wrong markers |
| magsac | OpenCV MAGSAC++, for the homography only (the others use *exhaustive*) |
| least_squares | every marker, no rejection: to see what the robust fit removed |

On the three markers of the Belvedere p2 series, with one marker 40 px off in a synthetic test,
OpenCV RANSAC with the similarity kept the wrong marker and dropped a good one, while
*exhaustive* chose right. This is one example, not a benchmark. The references for the methods
(Torr & Zisserman 2000 for MSAC, Rousseeuw 1984 for LMedS, Barath et al. 2020 for MAGSAC++) are
from memory and not yet checked.

### The template bank

By default the template of a point is cut in one image only, the master, and searched in
every other epoch. When the scene changes (snow in one image and bare ground in another,
long shadows at another hour) that one template may not look like the marker any more, and
the match is weak or wrong. The **template bank** gives the search more templates to choose
from.

With a bank of N (*Settings → Matching → Template bank*, `--bank N`), for each image being
matched the program tries:

1. the template of the **reference** (the master), always;
2. plus the templates of up to **N other images** of the series where that point is already
   marked, by hand or by a match you accepted. Each of these templates is cut at the point's
   position in *its own* image.

Every template is searched in the target image around the same expected position, and the
one with the **best score wins**. The winner is stored with the match as its reference, so
you can tell which image the template came from.

Which other images? The **nearest to the target in the list of the series' images**, on
both sides: the images before and after it, counted in images (the list is sorted by file
name, which carries the timestamp), not in hours. The reference and the target itself are
left out; images where the point is not marked are skipped. Example, N = 2, a series of ten
images, the point marked in 01 (the master), 03, 04, 06 and 08, matching image 05:

```
image:    01   02   03   04   [05]  06   07   08   09   10
marked:   M    .    x    x    ?     x    .    x    .    .
templates tried for 05:  01 (master) + 04 + 06   (03 and 08 are further away)
```

When two images are equally near, the earlier name goes first.

Things to know:

- The bank works in the **local search** (step 3 above). The wide search and the drift fit
  use the reference template only.
- It grows as you work: the matches you accept become templates for the next run, so it
  helps most after a first pass has been reviewed.
- Masks apply to the template of each image of the bank, as to the master's.
- It costs time: each point-image pair is searched N + 1 times, so a run takes about
  N + 1 times as long.
- Use it when the appearance changes over the series. For a stable scene the master alone is
  enough. The values to try are small, 2 or 3 as a first guess; this is a suggestion, not a
  calibrated default (the bank has only been tested on synthetic data so far).

### Tips

- **Measure three or more points in the master.** With one point the drift is fitted
  to that same match, so the consistency check cannot catch an error: only the peak ratio
  protects you.
- A master taken in **similar light** to the target images matches better (snow, shadows
  and lighting changes lower the peak ratio).
- If the camera moved more than 60 px between epochs, increase `--series-radius`.
- To start from a different epoch, set it as the master (or `--master`): the templates
  are cut there.
- Matching is useful once you have a few good points; add your corrections as manual
  measurements and run it again: they join the drift fit.

---

## 5. Reviewing the matches

The same in both kinds of project.

- Pending matches of the **active point** are yellow dashed rings with their peak ratio and score
  on the image, and rows in the *Review* panel (peak ratio, score; hover for the reason
  it was not accepted). The *Points* table has a **Pend.** column with the count for each
  point.
- **By point or by epoch** (Series tab). *By point* lists the pending matches of the **selected
  point** in all images of the series; *by epoch* lists those of **all points** in the open image.
  An empty list with a non-zero *Pend.* in the Epochs table means the pending matches belong
  to other points: the Epochs *Pend.* counts all points. Select another point, or review by
  epoch. `]` and `[` jump between images that have pending matches.
- **Y** accepts the pending match in the open image, **X** rejects it; or the ✓ / ✗
  buttons of the *Review* list; *Accept all* / *Reject all of this point*. Click a row
  to open that image.
- Accepting copies the position into your measurements (green cross) and into every
  export; rejecting keeps the match as rejected, so matching again does not propose it
  (use the *retry* option to match those images again).
- **Correcting a match by hand.** Click the yellow ring (or press **M**) to pick it, then drag it
  or nudge it with the arrow keys (0.1 px, Shift: 1 px); clicking elsewhere in the image places the
  point there. Either way the match becomes a **measurement** marked `corrected`: its score and
  ratio are dropped (they described the position the matcher found, not yours), it leaves the
  Review list in both modes, and matching does not propose it again. Deleting a measurement removes
  the match of that image too.

**Targets not found.** A point that was not found in an image is not stored (there is nothing
to review): the log reports how many, and the run's count says "not found". In the app the point
then shows as **predicted (series)**, an orange ring at the position the image's transform
predicts, in the *Images* table of the Points tab (State: measured, pending, predicted). Sort by
State, open each predicted image and press **Space** to accept the ring or click the true
position; **N** goes to the next image. Check the ring first: where a marker disagrees with the
others (a high residual in the export) the prediction is off by that much.

**Judging a match.** Look at the image: the same structure should lie under the ring and
the reference. A higher peak ratio is more reliable. In a check on the Belvedere p2 series
(one point, 244 matches), matches with a peak ratio of 2 or more all looked right in a
sample of eight, and three of three with 1.6 to 1.8 were wrong. This is a small sample;
use it as a hint. The default 1.3 was calibrated on synthetic images and is **not
calibrated on real images**.

---

## 6. Parameters

Defaults, and where each can be set. The GUI has the options panel (section 3), the
master and the points to process.

| Parameter | Default | Meaning | GUI | Command line | Python |
|---|---|---|---|---|---|
| mode | block | `block` or `series` | project type, **R**, *Track selected points…* | `--mode` | `mode=` |
| policy mode | `auto` (default: GUI, command line, Python), `advanced`, `manual` | what accepts a match (see Policy) | Match policy (**R**: always manual) | `--policy` | `AcceptPolicy(mode=)` |
| advanced: checks | quality, geometry | which checks apply: some of `quality`, `geometry`, `temporal` | Advanced policy: checkboxes | `--checks` | `AcceptPolicy(checks=)` |
| advanced: combine | `all` (strict) | `all`, or `rescue` (tolerant) | How the checks combine | `--combine` | `AcceptPolicy(combine=)` |
| geometry: agrees within | 1 px | accepted-by-agreement distance (tolerant) | Geometry: agrees within | `--geo-accept-px` | `AcceptPolicy(geo_accept_px=)` |
| tolerant: lowest peak ratio on geometry | 1.1 | lowest ratio accepted on geometry alone | Tolerant: lowest peak ratio on geometry | `--geo-min-peak-ratio` | `AcceptPolicy(geo_min_peak_ratio=)` |
| geometry: markers needed | 4 | fewest markers in the image for the geometry to be used (auto and advanced) | Geometry: markers needed | `--geo-min-markers` | `AcceptPolicy(geo_min_markers=)` |
| temporal: agrees within | 1 px | accepted-by-agreement distance from the neighbours | Temporal: agrees within | `--temporal-px` | `AcceptPolicy(temporal_px=)` |
| temporal: neighbours | 3 | each side, in series order | Temporal: neighbours on each side | `--temporal-neighbours` | `AcceptPolicy(temporal_neighbours=)` |
| transformation source | project setting (`off`) | series: `off`, `features` or `markers` | Coregistration, Estimate the transformation from | `--transform` (`--no-transform` = off) | `match_points(transform=)` |
| min peak ratio | 1.3 | smallest accepted peak ratio | Lowest peak ratio | `--min-peak-ratio` | `AcceptPolicy(min_peak_ratio=)` |
| min score | 0 (off) | smallest accepted score | Lowest score | `--min-score` | `AcceptPolicy(min_score=)` |
| max distance from prediction | 5 px | block: `triangulated` / `world` | – | `--max-pred-px` | `AcceptPolicy(max_pred_px=)` |
| max distance from epipolar curve | 5 px | block: `depth` | – | – | `AcceptPolicy(max_epipolar_px=)` |
| max distance from the drift | 3 px | series: disagrees with the others from here; also the fit tolerance | Disagrees from | `--max-consensus-px` | `AcceptPolicy(max_consensus_px=)` |
| min points of the drift | 1 | series: points the drift must agree with | – | `--min-drift-points` | `AcceptPolicy(min_drift_points=)` |
| when a criterion fails | pending | auto policy: `pending` or `rejected` | – | `--reject-failed` | `AcceptPolicy(on_fail=)` |
| search radius (block) | 40 px | half range around the prediction | – | `--search-radius` | `params=` |
| wide search (series) | 60 px | first search around the old position | – | `--series-radius` | `series_radius=` |
| local search (series) | 8 px | around the drift prediction | – | `--local-radius` | `local_radius=` |
| method preset | robust | `zncc`, `oc`, `robust` | Method | `--preset` | `params=` |
| template warp | none | block: `none`, `facing`, `bisector`, `vertical` | Template warp | `--warp` | `warp=` |
| search band | 4 px | block, one measurement: distance from the epipolar curve | Search band | `--band-px` | `band_px=` |
| back check | 0 (off) | block: largest distance [px] of the back match from the reference point | Back-check limit | `--max-back-px` | `AcceptPolicy(max_back_px=)` |
| template bank | 0 (reference only) | series: nearest epochs whose templates are also tried | Template bank | `--bank` | `bank=` |
| masks | none | folder of masks, one `.png` per image | Masks folder | `--masks` | `masks_dir=` |
| points | all | which points | selection | `--labels` | `labels=` |
| images | all lacking the point | where to search | – | `--images` | `images=` |
| master | earliest measured image | where the templates are cut | *Set current image as master* | `--master` | `masters=` |
| existing matches | keep | | Existing matches | `--existing` | `existing=` |
| re-track measurements | off | | Also re-track measurements | `--measurements` | `measurements=` |

The defaults live in the `AcceptPolicy` class (`src/gcp_collimator/refine.py`) and in
`match_points`. They are per call: only the master, the project type and the matches
themselves are saved in the project.

**Methods.** `robust` (default) locates the point with the better of two similarity
measures and refines it on locally normalised intensities; `zncc` is plain correlation;
`oc` is orientation correlation. Details and measurements:
[matching_methods.md](matching_methods.md).

**Reading the command-line output:**

```text
12 matches: 12 accepted, 0 pending, 0 rejected, 0 not found
skipped: 1 no measurement in series p2, 1 no measurement in series p3
drift p2/…3217.JPG -> p2/…3288.JPG: homography from 6 of 6 points, rms 0.22 px
  D63 in p2/images/…: pending  peak ratio 1.21 below 1.3
```

Lines after the drift list the matches that were not accepted, with the reason.

## 7. API (placeholder)

> **To be written.** `gcp_collimator.match_points(...)`, `AcceptPolicy`, the review
> helpers and the HTTP endpoints (`/api/match`, `/api/match/review`,
> `/api/series/master`, `/api/project/series`) exist, but have not been tested by the
> author yet, so they are not documented here.

## 8. Troubleshooting

| Message or symptom | Meaning and fix |
|---|---|
| `skipped: N no measurement` (block) / `no measurement in series X` | The point is not measured in any image (of that series): measure it by hand first. |
| `skipped: N no prediction` | Block mode: the point is not predicted in that image (outside the frame, or no orientation loaded). Load the reconstruction; for one measurement set *georeferenced* if the world coordinates fit. |
| `skipped: N rejected before` | You rejected those matches. The command line proposes them again with `--existing rejected`. In the app, R always does; *Track selected points…* follows the **Rejected before** menu of the Series panel: *skip those images* (default) or *match again*. |
| `not found` (`border`, `outside`, `flat`) | The best place is at the edge of the search window (usually a spurious peak: a larger radius rarely helps; a better guess or the epipolar search does), the window leaves the image, or the template has no texture. Measure that point by hand. |
| Matches pending but nothing drawn | Rings are drawn for the **active** point only; select it. The *Pend.* column shows where matches wait. |
| **R** says *select a point first* / *not in a series folder* | Select a point; in a series project the image must be inside a camera folder. |
| The *Series* panel is missing | Project type is *block*, or no folder holds two or more images: see [Set up](#set-up-1). |
| `install gcp-collimator[match]` | OpenCV is missing: `pip install 'gcp-collimator[match]'`. |
| The command changed nothing in the app | Reopen the project: the app keeps its own copy and saves it on every edit. Do not run `gcp-collimator match` while the app has the project open. |
| `collimation.json.bak` has changed | The `match` command saves a backup of the state before it, replacing the old one. Copy it elsewhere first if you need it. |
| Many wrong matches | Increase the minimum peak ratio, measure more points in the master (series), use a master in similar light, or review everything (*manual*). |
| Images missing in a linked folder | The scan does not follow symbolic links: copy or hard-link the images. |

## 9. Cautions

- **Accuracy is not established on real images.** Tests on the Belvedere series checked
  consistency (the same structure under the ring) and, for enrich nadir 2, agreement
  with hidden manual measurements, but there are no manual measurements at 24/10 to
  measure the accuracy of the series matching. Review what you use.
- The **thresholds** (peak ratio 1.3, 5 px, 3 px) were set on synthetic images or are
  initial values; they are uncalibrated on real images.
- **Geometric change** (a camera that turned much, an oblique view) and **strong light
  change** (shadows, snow) lower the peak ratio and cause wrong matches; a warped
  template and further robustness are planned.
- **Repeated patterns** (identical targets in a row) can give a neighbour's position.
- A matched point is only as good as your reference measurement: a master measured
  0.5 px off gives matches off by about the same.
