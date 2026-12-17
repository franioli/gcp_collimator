# Template matching methods

How `gcp_collimator.matching` locates a point of one image in another image.
It covers what is implemented today (phase 1 of [PLAN_MATCHING.md](../plans/PLAN_MATCHING.md)),
why each step is there, what it costs and where it fails. The numbers come from
the synthetic evaluation (section 7): [scripts/synth_matching.py](../scripts/synth_matching.py)
generates the dataset and [scripts/eval_matching.py](../scripts/eval_matching.py)
evaluates it; they are not real-image accuracies.

Needs the optional extra: `pip install 'gcp-collimator[match]'` (OpenCV, headless).

## 1. Pipeline

```
reference image, point (u, v)            target image, guess (u0, v0)
        |                                          |
 template: (2h+1)^2 px window,             search window: integer-aligned,
 centred exactly on (u, v) (bilinear)      (2h+1+2r)^2 px around the guess
        \_______________________  ____________________/
                                \/
              ZNCC surface  rho(i, j), (2r+1)^2 values        (sec. 3)
                                |
              integer peak, score, peak ratio, SNR              (sec. 4)
                                |
         sub-pixel: none | parabola | ECC translation | ECC affine   (sec. 5)
                                |
        optional second stage around (u', v'): `refine`            (sec. 5.4)
                                |
                    matched point (u', v') + flags
```

Before the surface, the chips can be preprocessed (Wallis, CLAHE; sec. 3.2), and
the surface can be an orientation correlation instead of the ZNCC (sec. 3.1), or
the better of the two (sec. 3.3).

`match_point(reference, ref_uv, target, guess_uv, params)` runs all of it;
`match_chip(template, search, params)` starts from two ready-made chips (this is
what the warped templates of the oriented-block case will use).

Parameters (`MatchParams`): `half_template` h (15), `search_radius` r (40),
`similarity` (`zncc` default, `oc`, `auto`), `preprocess` (`none` default,
`wallis`, `clahe`), `subpixel` (`none`, `parabola` default, `ecc_translation`,
`ecc_affine`), `refine` (a second `MatchParams`, default none).
`ROBUST_PARAMS` is the recommended combination for changing light (sec. 6).

## 2. Conventions

- **Pixel coordinates are COLMAP's** (as everywhere in the app): the origin is the
  top-left *corner* of the top-left pixel, whose centre is at (0.5, 0.5); a
  continuous coordinate `u` lies in pixel `floor(u)`
  ([COLMAP output format](https://colmap.github.io/format.html),
  [database format](https://colmap.github.io/database.html)). Internally the engine
  uses array indices (centres at integers, index = coordinate - 0.5) and converts
  back.
- Images are 2D grey arrays (any numeric dtype); chips are cast to `float32`.
  Colour images are rejected (`ValueError`), convert before matching.
- `offset` in a `MatchResult` is the position relative to the centre of the search
  window; `uv` is the same point in target image coordinates.

## 3. Similarity surface: zero-mean normalised cross-correlation (ZNCC)

The template $T$ (size $w\times h$) is compared with the window of the search
image $S$ whose top-left corner is at $(i, j)$:

$$
\rho(i,j)=\frac{\sum_x \big(T(x)-\bar T\big)\big(S_{ij}(x)-\bar S_{ij}\big)}
{\sqrt{\sum_x \big(T(x)-\bar T\big)^2}\;\sqrt{\sum_x \big(S_{ij}(x)-\bar S_{ij}\big)^2}}\in[-1,1]
$$

where $S_{ij}(x)=S(x+(j,i))$ and bars are means over the window. It is the cosine
of the angle between the two mean-subtracted vectors, hence **invariant to a gain
and an offset of the whole window** ($S\to aS+b$, $a>0$), and **not** invariant to
a change that varies inside the window, such as a shadow edge crossing the
template (section 9).

Implementation: OpenCV `matchTemplate` with `TM_CCOEFF_NORMED`
([OpenCV docs](https://docs.opencv.org/5.0/py_tutorials/py_imgproc/py_template_matching/py_template_matching.html)),
which follows Lewis: the numerator is a correlation computed in the Fourier
domain, the denominator from running sums (integral images) of $S$ and $S^2$,
instead of recomputing every window
([Lewis 1995](https://www.scribblethink.org/Work/nvisionInterface/nip.html)).

Two guards on top of OpenCV, because the normalisation divides by a window
standard deviation:

- windows whose standard deviation is below $10^{-3}$ of the search chip's are
  scored 0 (OpenCV returns arbitrary values or `inf` there);
- values are clipped to $[-1,1]$ and NaNs set to 0.

**Template extraction.** The template is cut with `getRectSubPix` (bilinear) so it
is centred *exactly* on the sub-pixel reference point. The search window is cut
from integer pixels around `floor(guess)` without resampling. A match at integer
offset $d$ then means $\text{ref} \leftrightarrow \text{search centre}+d$, with no
rounding error from the reference point.

### 3.1 Orientation correlation (`similarity="oc"`)

Instead of the intensities, the gradient *direction* is compared. Every pixel is
replaced by the unit complex number $o=(g_x+i g_y)/\lvert g\rvert$ of its Sobel
gradient and the real part of the complex correlation is taken (Fitch, Kadyrov,
Christmas & Kittler 2002):

$$
\rho_{oc}(i,j)=\frac{\sum_x \operatorname{Re}\big(\overline{o_T(x)}\;o_{S}(x+(j,i))\big)}{\sum_x \lvert o_T(x)\rvert}
$$

i.e. the mean cosine of the orientation difference over the template, in
$[-1,1]$, computed with two OpenCV correlations (real and imaginary parts). The
orientation does not change with a gain, an offset or a smooth illumination
change, and a shadow edge only affects the pixels on the edge, so it is far less
sensitive to shadows than the ZNCC (section 7); correlation-based matching methods
are compared on glacier images, with snow and illumination changes, by Heid & Kääb
(2012). Costs: a sharper but noisier peak
(every pixel counts equally, including flat noisy ones, whose orientation is
random), no tolerance to rotation or scale. The 1 px frame of both chips is set to
zero (the gradient is unreliable there) and the gradient magnitude is floored at
$10^{-3}$ of the chip maximum.

### 3.2 Preprocessing (`preprocess`)

Applied to both chips before the similarity (8-bit grey levels assumed). The
template is cut with a margin of context pixels, preprocessed with the search
window's statistics in mind, and cropped, so its borders are not biased.

- `wallis`: local contrast normalisation
  $(I-\mu)/(\sigma+c)$ with $\mu,\sigma$ the Gaussian-weighted (5 px) local mean and
  standard deviation and $c=4$ grey levels to limit the amplification of flat
  areas (Wallis 1976). Removes slowly varying illumination and contrast.
- `clahe`: contrast limited adaptive histogram equalisation (Zuiderveld 1994,
  OpenCV `createCLAHE`, clip limit 2, tiles of about 16 px). The tile grids of the
  template and the search window are not aligned, which is a weakness here.

### 3.3 Choosing between ZNCC and orientation correlation (`similarity="auto"`)

Both surfaces are computed and the one whose peak has the larger **peak ratio**
(section 4) is kept. The peak ratio was the best single indicator of a wrong
match on the evaluation dataset (section 7), and the two measures fail in
different situations (OC under rotation, ZNCC under shadows).

## 4. Peak and quality measures

The integer peak $(i^*, j^*)$ is the maximum of $\rho$. Reported with every match:

| value | definition | use |
|---|---|---|
| `score` | $\rho_{\max}$ | how well the template is found; falls under shadows, blur, change of the scene |
| `peak_ratio` | $\rho_{\max}/\rho_{2}$, with $\rho_2$ the highest value outside a $\pm3$ px box around the peak (`inf` if $\rho_2\le 0$) | uniqueness: ~1 means a rival peak (repetitive pattern) |
| `snr` | $\rho_{\max}/\operatorname{mean}\lvert\rho\rvert$ | peak above the background of the surface; same quantity as in the ImGRAFT-derived code used before ([Messerli & Grinsted 2015](https://doi.org/10.5194/gi-4-23-2015); I did not re-check their exact definition) |

Failures (no position returned, `ok` is False):

- `outside`: the template or the search window leaves an image;
- `flat`: the template has no texture (std < $10^{-6}$ of its mean level);
- `border`: the peak is on the edge of the search window, so the true peak may be
  outside it. Raise `search_radius` or fix the guess.

These values feed the accept / reject policy (not implemented yet): thresholds on
`score`, `peak_ratio`, and later on consistency with the epoch drift or the
epipolar geometry.

## 5. Sub-pixel refinement

The integer peak has an error up to 0.5 px per axis (rms about 0.4 px in the
evaluation). Three options, selected by `subpixel`:

### 5.1 `none`

Integer peak, nothing else. Reference value for the error budget.

### 5.2 `parabola` (default)

A parabola is fitted per axis through the peak and its two neighbours,
$c(d)=a d^2+b d+c_0$ with samples at $d=-1,0,1$:

$$
a=\tfrac12(c_{-1}-2c_0+c_{1}),\quad b=\tfrac12(c_1-c_{-1}),\quad
d^*=-\frac{b}{2a}=\frac{c_{-1}-c_1}{2\,(c_{-1}-2c_0+c_1)}
$$

If the curvature is not negative ($c_{-1}-2c_0+c_1\ge0$) the fit has no maximum
and the offset is 0; $d^*$ is clipped to $\pm0.5$. Needs the peak not on the
surface edge. Cost: negligible.

It is a model of the *surface*, which is not parabolic near its top, so the result
is slightly biased towards integer positions. Strategies to locate a correlation
peak (parabola, Gaussian, bicubic interpolation) and the alternative of
interpolating the images before matching are compared for NCC in
Debella-Gilo & Kääb (2011) (see references).

### 5.3 `ecc_translation`, `ecc_affine`: enhanced correlation coefficient alignment

ECC ([Evangelidis & Psarakis 2008](https://doi.org/10.1109/TPAMI.2008.113)) does not
interpolate the surface: it maximises the same correlation coefficient over
*continuous* warp parameters $\mathbf p$, using the image gradients:

$$
\rho(\mathbf p)=\frac{\bar{\mathbf t}^{\top}\bar{\mathbf s}(\mathbf p)}
{\lVert\bar{\mathbf t}\rVert\,\lVert\bar{\mathbf s}(\mathbf p)\rVert},\qquad
\mathbf s(\mathbf p)=\big[S(\varphi(x;\mathbf p))\big]_{x\in T}\ \text{(bilinear)}
$$

with $\bar{\cdot}$ the mean-subtracted vectors. Each iteration linearises
$\mathbf s(\mathbf p)$ and solves for the parameter update; the paper derives a
closed form that avoids the problems of a plain Gauss-Newton step on this
normalised criterion (I have not re-derived it; see the paper for the update
equations). Being zero-mean and normalised, it is invariant to gain and offset
like ZNCC.

Our use (`ecc_offset`, OpenCV `findTransformECC`,
[docs](https://docs.opencv.org/4.3.0/dc/d6b/group__video__track.html)):

1. Start from the integer peak, plus the parabola estimate to check against.
2. The warp maps template coordinates (pixel indices of the template) into
   search-window coordinates; it starts as a pure translation to the integer peak.
3. At most 50 iterations, stop when the criterion changes by less than $10^{-5}$;
   OpenCV smooths both images with a $5\times5$ Gaussian first.
4. The refined point is the warp applied to the **template centre**,
   $\mathbf u=W\,[\tfrac{w-1}{2},\tfrac{h-1}{2},1]^{\top}$.
5. If the iteration does not converge, or ends more than 2 px from the parabola
   estimate, the parabola estimate is returned and the flag `ecc_failed` is set.

The two motion models, the two ECC values of `subpixel`:

| | `ecc_translation` | `ecc_affine` |
|---|---|---|
| Warp $\varphi(x;\mathbf p)$ | $x+t$ | $Ax+t$, $A$ a $2\times2$ matrix |
| Parameters | 2 | 6 |
| Absorbs | a shift | shift, rotation, scale, shear (a locally planar surface seen from another direction) |
| Risk | none beyond ZNCC's | the extra 4 parameters also fit non-geometric differences (a shadow edge), which then move the estimated centre |

`ecc_translation` is the continuous version of the ZNCC peak search. It is more
accurate than the parabola on clean data because it maximises $\rho$ itself instead
of fitting a model to its samples. `ecc_affine` is meant for templates whose geometry
really differs (oblique views in an aerial block, or a rotated camera); section 7
measures its gain on warped images and its cost under shadows.

### 5.4 Second stage (`refine`)

`refine` is a second `MatchParams` applied around the position found by the first
stage, normally with a small `search_radius`. It combines a robust locator with a
precise estimator: e.g. orientation correlation (or `auto`) to find the point
among a wide window, then ZNCC on Wallis-normalised chips in a 3 px window to
place it precisely. If the second stage finds nothing, the first-stage position is
kept and the flag `refine_failed` is set. The quality values (`score`,
`peak_ratio`, `snr`) are those of the first stage.

`ROBUST_PARAMS = MatchParams(similarity="auto", refine=MatchParams(search_radius=3,
preprocess="wallis"))` is the combination evaluated in section 7 as `robust`.

## 6. Choosing a method

| situation | use | why (section 7) |
|---|---|---|
| default, unknown conditions | `parabola` (ZNCC) | simplest, 0.24 ms |
| shadows or changing light (series of a fixed camera) | `ROBUST_PARAMS` | shadow: 2.5 % outliers and median 0.13 px, against 37.5 % and 0.67 px |
| same camera, stable light, sharp target | `ecc_translation` | inlier NMAD 0.016 vs 0.024 px on the `easy` condition |
| the target is rotated / scaled / sheared between images | ZNCC + `ecc_affine` | inlier NMAD 0.029 vs 0.216 px on `affine`; OC and `auto` fail more often there |

`ROBUST_PARAMS` is not better everywhere: on clean images it costs 0.007 px of
precision (median 0.036 vs 0.029 px), with blur it has more outliers (3.8 vs
1.2 %) and with large rotations slightly more (45.6 vs 43.8 %).

## 7. Evaluation

Two scripts, decoupled by files on disk:

- `python scripts/synth_matching.py` writes a synthetic dataset
  (`eval_out/synthetic`: PNG pairs, `pairs.csv` with the ground truth,
  `dataset.json`; deterministic, 1600 pairs, about 180 MB, 80 s);
- `python scripts/eval_matching.py` reads any dataset with the `pairs.csv`
  columns documented in its docstring (so real pairs with manual measurements
  work too) and writes `eval_out/matching/report.html`, `results.csv`,
  `summary.csv`, `discrimination.csv`. Option `--outlier-px` sets the outlier
  threshold, `--search-radius` the search window.

**Dataset.** Each pair is a clean reference and a degraded target; the true point
in the target is known exactly because the warp (shift plus affine / perspective
about the point) is applied analytically to both the background and the
anti-aliased shapes (4x4 sub-pixels, camera blur $\sigma=0.8$ px). Scenes:
`texture` (random texture), `target` (checker, disc, ring or cross with random
size, rotation and oblique aspect on a weak background), `mixed` (a target on a
strong texture with three distractor shapes), `repeated` (a lattice of identical
targets, rival correlation peaks). Conditions, applied to the target image only
(the reference is clean):

| condition | displacement of the point | initial guess error | degradation |
|---|---|---|---|
| `easy` | up to 6 px per axis | up to 2 px | noise 3, contrast x1.15 |
| `noisy` | 15 | 8 | noise 45 + signal dependent |
| `lowcontrast` | 15 | 8 | contrast x0.1, noise 5 |
| `haze` | 15 | 8 | 85 % haze |
| `blur` | 15 | 8 | extra blur 4 px |
| `shadow` | 15 | 8 | shadow x0.45, 6 px penumbra |
| `affine` | 15 | 8 | rotation $\pm45^\circ$, scale $\pm30\%$, shear $\pm20^\circ$ |
| `perspective` | 15 | 8 | rotation $\pm15^\circ$, scale $\pm15\%$, perspective |
| `hard` | 30 | 15 | all but the shadow: noise, low contrast, haze, blur, rotation $\pm25^\circ$, scale, shear, perspective, rain streaks, sharpening |
| `extreme` | 50 | 25 | `hard` plus a shadow, rotation $\pm60^\circ$; deliberately beyond the current methods |

The guess error is the distance of the initial guess from the truth (random
direction); in the `repeated` scene it is up to 0.45 of the lattice spacing. The
search radius (40 px) is larger than every guess error, so the truth is always
inside the search window and a failure is a real matching failure, not a window
limit. Degradations and ranges follow the augmentations used to train the GCP
detector of Blanch et al.
([AI_GCP](https://github.com/xabierblanch/AI_GCP); ideas and parameter ranges
only, no code).

**Error classes and statistics.** An error above 1 px is *inaccurate* (the point
is matched, badly); an error above the outlier threshold (5 px by default) or no
match at all is an *outlier*, a complete error. The accuracy statistics are
computed on the *inliers* (error up to the outlier threshold), so that a few
gross errors do not hide the precision of the matches that worked:

- radial error: `mean`, `RMSE`, `min`, `max`, and `median` / `p90` over all
  matches;
- per axis, pooled over x and y: `std` and `NMAD`, the normalised median absolute
  deviation $1.4826\,\operatorname{median}\lvert x-\operatorname{median}(x)\rvert$ of
  the signed errors, a robust standard deviation equal to $\sigma$ for normally
  distributed errors (Höhle & Höhle 2009, see references);
- `bias_x`, `bias_y`: mean of the signed errors;
- rates of outliers and of inaccurate matches, and, for target scenes, the
  median error as a percentage of the target size (in the spirit of the
  size-normalised distance of AI_GCP; their exact definition is not in the
  repository).

The report (`eval_out/matching*/report.html`) is organised as: the parameters of
every method; an "at a glance" part with a ranking and methods x conditions tables
of outliers, median error and inlier NMAD; the effect of each choice (first stage,
preprocessing, final step, averaged over the methods that share it); scene x
condition tables, error distributions, capture range and error vectors of the
plotted methods; the quality-value AUC table; examples; box plots (log axis) of all
errors per condition and per scene; and the full table. `methods.csv` lists the
parameters of every method.

**Results.** Pooled over the four scenes, 40 pairs per case (160 per row), template
31 px, search radius 40 px. Median error [px] / inlier NMAD [px] / outliers [%]
(error above 5 px or no match):

| condition | parabola | ECC translation | ECC affine |
|---|---|---|---|
| easy | 0.029 / 0.024 / 1.9 | 0.020 / 0.016 / 1.9 | 0.021 / 0.016 / 1.9 |
| noisy | 0.192 / 0.143 / 18.1 | 0.203 / 0.146 / 18.1 | 0.207 / 0.145 / 18.1 |
| lowcontrast | 0.250 / 0.165 / 16.9 | 0.211 / 0.154 / 16.9 | 0.236 / 0.157 / 16.9 |
| haze | 0.131 / 0.102 / 8.1 | 0.152 / 0.128 / 8.1 | 0.165 / 0.132 / 8.1 |
| blur | 0.173 / 0.143 / 1.2 | 0.173 / 0.136 / 1.2 | 0.233 / 0.212 / 1.2 |
| shadow | 0.673 / 0.400 / 37.5 | 1.042 / 0.465 / 37.5 | 1.299 / 0.559 / 37.5 |
| affine | 1.337 / 0.216 / 43.8 | 0.902 / 0.193 / 43.8 | **0.197 / 0.029** / 44.4 |
| perspective | 0.371 / 0.265 / 14.4 | 0.374 / 0.261 / 14.4 | 0.277 / 0.223 / 14.4 |
| hard | 1.617 / 0.558 / 43.8 | 1.498 / 0.620 / 43.1 | 1.491 / 0.503 / 43.8 |
| extreme | 23.9 / 1.58 / 83.8 | 23.9 / 1.51 / 84.4 | 24.0 / 1.62 / 83.8 |

What it shows:

- **Complete errors do not depend on the sub-pixel method.** The outlier rates of
  the three methods are the same to a fraction of a percent (e.g. 18.1 % in
  `noisy`): an outlier is a wrong integer ZNCC peak, which all of them share. The
  refinement only changes the precision of the matches that succeeded, so a more
  robust matcher has to improve the first stage (search, similarity measure).
- **Photometric degradations cost both precision and matches at these levels:**
  noise 45, contrast x0.1 and haze 85 % give 8-18 % outliers and an inlier NMAD of
  0.10-0.17 px (0.024 on `easy`); blur only affects precision (1.2 % outliers).
- **A shadow edge** gives 37.5 % outliers and the worst inlier precision, with ECC
  worse than the parabola (median 1.04 / 1.30 vs 0.67 px).
- **A geometric change** (`affine`) gives 44 % outliers, because rotations up to
  45 degrees leave the capture range of the correlation, but where the point is
  found, ECC affine is 7x more precise (NMAD 0.029 vs 0.216 px, median 0.20 vs
  1.34 px). `perspective`: 0.277 vs 0.371 px median.
- **`hard` and `extreme` break every method** (about 44 % and 84 % outliers); they
  are the benchmark for more robust algorithms.

**First-stage and preprocessing options.** Same data and metrics (median error [px]
/ inlier NMAD [px] / outliers [%]); `python scripts/eval_matching.py --methods
none,parabola,oc,auto,robust`. A method is a preset alias (`none, parabola,
ecc_translation, ecc_affine, oc, wallis, clahe, oc-wallis, auto, robust`) or a spec
`first stage / preprocessing / sub-pixel [/ second stage]` such as
`oc/wallis/ecc_translation` or `auto/none/parabola/wallis3`; `--grid` runs all
combinations of first stage (zncc, oc, auto) x preprocessing (none, wallis, clahe)
x final step (parabola, ecc_translation, second stage `wallis3`) plus the
integer-peak baseline (28 methods, 40 s). Up to four methods are drawn in the
figures (`--plot`, default the four best); the report lists the parameters of every
method and compares all of them in tables:

| condition | parabola (ZNCC) | oc | auto | robust |
|---|---|---|---|---|
| easy | 0.029 / 0.024 / 1.9 | 0.087 / 0.076 / 0 | 0.079 / 0.072 / 0 | 0.036 / 0.031 / 0 |
| noisy | 0.192 / 0.143 / 18.1 | 0.505 / 0.369 / 13.8 | 0.322 / 0.234 / 15.6 | 0.205 / 0.148 / 15.6 |
| lowcontrast | 0.250 / 0.165 / 16.9 | 0.586 / 0.412 / 19.4 | 0.388 / 0.246 / 17.5 | 0.254 / 0.174 / 17.5 |
| haze | 0.131 / 0.102 / 8.1 | 0.346 / 0.258 / 6.9 | 0.268 / 0.207 / 6.2 | 0.118 / 0.097 / 6.2 |
| blur | 0.173 / 0.143 / 1.2 | 0.587 / 0.515 / 5.6 | 0.398 / 0.276 / 3.8 | 0.275 / 0.215 / 3.8 |
| shadow | 0.673 / 0.400 / 37.5 | 0.161 / 0.129 / 2.5 | 0.161 / 0.127 / 2.5 | **0.133 / 0.109 / 2.5** |
| affine | 1.337 / 0.216 / 43.8 | 13.7 / 0.565 / 57.5 | 1.405 / 0.301 / 45.6 | 1.753 / 0.267 / 45.6 |
| perspective | 0.371 / 0.265 / 14.4 | 0.439 / 0.363 / 6.9 | 0.366 / 0.327 / 4.4 | 0.355 / 0.308 / 4.4 |
| hard | 1.617 / 0.558 / 43.8 | 2.356 / 0.916 / 45.0 | 1.617 / 0.626 / 41.9 | 1.618 / 0.587 / 42.5 |
| extreme | 23.9 / 1.58 / 83.8 | 18.8 / 1.31 / 73.1 | 19.4 / 1.37 / 73.1 | 19.0 / 1.20 / 72.5 |
| mean outliers over the 10 conditions | 27.0 | 23.1 | 21.1 | 21.1 |

- **Orientation correlation removes most shadow failures** (37.5 → 2.5 %, median
  0.67 → 0.16 px) and some of the noise / haze / perspective ones, at the price of
  a 3x lower precision on clean images, more outliers with blur (5.6 %) and a
  collapse under large rotations (57.5 %).
- **`auto` keeps the shadow gain** (2.5 %) and mostly avoids the rotation loss
  (45.6 %), because the ZNCC peak is chosen when it is more unique; the precision
  stays between the two (0.08 px on `easy`).
- **`robust` (auto + Wallis refinement) restores the precision**: 0.036 px median on
  `easy` (ZNCC 0.029), and the best shadow result (0.133 px).
- **Variants** (`--methods none,parabola,wallis,clahe,oc-wallis`): `wallis` alone
  lowers the shadow outliers to 24.4 % (precision 0.17 px) but has more outliers
  under rotation (53.8 %) and blur (4.4 %); `clahe` reduces the outliers in some
  conditions (shadow 27.5 %, noisy 15.0 %) but is 2-3x less precise on clean images
  (median 0.075 px) and worse with blur (7.5 %), rotation (50.0 %) and `hard`
  (51.2 %); `oc-wallis` (OC without the ZNCC alternative) behaves like `robust` on
  shadows (2.5 %) but loses more under rotation (56.2 %).
- **Per scene** (report heat maps): the `repeated` lattice fails with every method
  under heavy noise or low contrast (median error about 21 px: a neighbouring
  cell is chosen), and the textures under rotation / `hard` fail everywhere;
  orientation correlation helps most on isolated targets under shadow.
- **Full grid** (`--grid`, mean over the 10 conditions, 28 methods; report section
  "Effect of each choice"): the *first stage* decides the outliers (ZNCC 27 %,
  orientation correlation 26 %, `auto` 23 %), the *preprocessing* of the first stage
  does not help on average (none 24 %, CLAHE 25 %, Wallis 27 %), and the *final
  step* (parabola, ECC translation, Wallis second stage) leaves the outlier rate
  unchanged (26, 25, 26 %) and only moves the precision (geometric-mean median
  0.80, 0.66, 0.58 px; the Wallis second stage is the best of the three). The best
  three methods are `auto/none/ecc_translation`, `auto/none/parabola/wallis3` (the
  `robust` preset) and `auto/none/parabola`, all at 21.1 % mean outliers.
- None of this changes the conclusion that what no method here can do (`hard`,
  `extreme`, large rotations) needs the template warp or other algorithms.

**Quality values and rejection.** `discrimination.csv` gives, per condition, the
AUC of `score`, `peak_ratio` and `snr` (parabola method) for telling good matches
(error up to the outlier threshold) from outliers (1 = perfect, 0.5 = chance);
only with at least 5 of each:

| condition | outliers / 160 | score | peak ratio | SNR |
|---|---|---|---|---|
| noisy | 29 | 0.63 | **0.98** | 0.95 |
| lowcontrast | 27 | 0.71 | **0.98** | 0.92 |
| haze | 13 | 0.75 | **0.98** | 0.85 |
| shadow | 60 | **0.22** | 0.93 | 0.56 |
| affine | 70 | 0.90 | 0.79 | 0.80 |
| perspective | 23 | 0.70 | **0.98** | 0.76 |
| hard | 70 | 0.75 | 0.86 | 0.83 |
| extreme | 134 | 0.70 | 0.79 | 0.75 |
| all conditions | 431 | 0.79 | 0.90 | 0.83 |

The peak ratio is the best single indicator in most conditions, the score is
*inverted* under shadows (outliers score higher than good matches), and nothing is
reliable for the geometric and combined conditions. The initial thresholds of the
plan (score 0.7, peak ratio 1.2) flag every outlier but also reject 24-100 % of the
good matches (`easy` 24 %, `noisy` 92 %, `hard` 100 %), so they are far too strict
and must be calibrated on data like this; consistency checks (drift consensus for
series, epipolar and re-triangulation residuals for blocks, forward-backward
matching) remain necessary.

Median time per match (31 px template, 40 px search radius, 111 x 111 px window):
0.24 ms parabola, 0.40 ms ECC translation, 0.59 ms ECC affine (1.1 ms on the
`hard` and `extreme` pairs, 95th percentile 2 ms).

## 8. One measurement in an oriented block: search along the epipolar curve

Code: `match_band` (`matching/core.py`), `match_block_point`, `plane_homography`,
`depth_curves` (`block.py`). Used by `match_points(mode="block")` when the point has
a **single** oriented measurement and `warp`, `band_px` say how.

### 8.1 Why the window search is not enough

With two or more measurements the point is triangulated and projected into the
other images: the prediction is good to a few pixels and a window of radius $r$
around it is searched (sections 1-5). With one measurement $x_r$ in the reference
image the 3D point is only known to lie on the ray
$X(d)=C_r+d\,\mathbf{r}$, $d\in[d_{\min},d_{\max}]$ ($C_r$ the camera centre,
$\mathbf r$ the unit direction of $x_r$). The app guesses a depth $\hat d$ (median distance of the
nearby tie points) and projects $X(\hat d)$; if $\hat d$ is wrong by 20 % in a
10 m baseline the prediction is hundreds of pixels off, and no window around it
contains the point (Belvedere: 20-2600 px off).

### 8.2 The epipolar curve

The image of the ray in the target camera, $\ell=\{\pi_t(X(d))\}$, is the
epipolar line (Hartley & Zisserman 2nd ed., ch. 9); it is a straight line for a
pinhole camera and a slightly curved one with lens distortion, which is why the
app samples it through the orientation (`project`, so distortion is included)
instead of using $F$. The sampling is by depth, geometrically spaced between the
depth range of the scene, and gives a polyline. **The point is on this curve; its
position along it (the depth) is the unknown**: the search is one-dimensional
plus a tolerance across.

### 8.3 Search

1. The polyline is cut into pieces of about 300 px of length.
2. For each piece the target is cropped around its bounding box, enlarged by
   `band_px` and the template half size, and the similarity surface $\rho(i,j)$
   of section 3 is computed over the crop (one `matchTemplate`).
3. A **band mask** is drawn: the piece rasterised with a thickness of
   $2\,\text{band\_px}+1$. Only positions of $\rho$ under the mask compete for the peak
   (the others are set to $-1$, below any similarity). So the search covers the
   curve $\pm$ `band_px` and nothing else. Pieces are processed separately only
   to bound the size of the surface (a curve across a 6000 px image would
   otherwise need a surface of the whole image).
4. The best peak over all pieces wins; it gets the sub-pixel refinement of
   section 5 as usual. A peak on the edge of a crop is not a `border` failure
   here (the mask, not the crop, defines the search area), it only loses the
   parabola step.
5. **Peak ratio**: first peak over the best peak of the other pieces that is not in
   its $\pm3$ px neighbourhood, and over the second peak inside its own piece.
   Thousands of positions compete, so a unique peak is much more demanding than in
   a window of radius 40: noise alone reaches $\rho\approx0.3$ on a smooth texture.

`band_px` must cover the error of the orientation and of the click, not only the
sub-pixel noise: on Belvedere the true point was up to 41 px from the curve of the
reference click, and a band of 4 px cannot find it. A wider band costs
discrimination (more positions) and time.

### 8.4 Warping the template

A view from another direction changes the appearance of the template, by a
projective transformation if the surface around the point is locally a plane
$\Pi$ with unit normal $n$ at distance $\delta$ from the reference camera:

$$ H = K_t\Big(R - \frac{t\,n^{\top}}{\delta}\Big)K_r^{-1} $$

(Hartley & Zisserman, 2nd ed., sec. 13.1; $R,t$ the relative pose). Instead of
this closed form the code builds $H$ numerically: a $5\times5$ grid of points of
$\Pi$ covering the template footprint is projected into both images through the
orientation (lens distortion included) and $H$ is fitted by DLT
(`homography_dlt`). The reference image is then resampled with $H$, translated so
that the chip centre is exactly $H(x_r)$; the chip is the template, now in the
target's geometry (including its scale, e.g. two different lenses). A warp that
squeezes or stretches the template by more than 8x (a plane seen edge-on) is
dropped.

What is not known is the plane. `warp` chooses it: `facing` (normal towards the
reference camera), `bisector` (halfway between the two cameras), `vertical`
(world up; needs a georeferenced orientation, otherwise it becomes `bisector`).
**A wrong plane fails like no warp at all**: in the synthetic test the horizontal
ground seen at 70 degrees is matched to 0.01-0.05 px with `vertical` and missed by
hundreds of pixels with a plane that is 20-30 degrees off.

### 8.5 The depth also changes the warp

$H$ depends on the depth $\delta$, and along the curve the depth is the unknown.
A single warp, made at the guessed depth, is wrong for most of the curve (a 20 %
error in the depth is a 20 % error in scale, enough to decorrelate a 31 px
template). So:

1. The depth range is divided into intervals with a ratio of 1.3 between the ends
   (`depth_curves`); each interval is the part of the curve between its two
   depths, warped with the plane through the point of the ray at the geometric
   mean depth. Each part is searched with its own template
   (`match_band(..., warps=[...])`); the best peak over all parts wins.
2. With the position found, the two rays $(x_r, x_t)$ are intersected
   (`triangulate_rays`; skipped if they are within 1 degree of parallel, which
   fixes no depth), the plane is moved to that point and the match is repeated in
   a window of 6 px around the result with the new warp. This second pass is the
   one that gives the final position and sub-pixel precision.

### 8.6 Checks

- `max_epipolar_px`: distance from the curve (the band makes it small by
  construction, so it mostly flags a second-pass move).
- `max_back_px` (off by default): the target template, warped with $H^{-1}$, is
  matched back into the reference around $H^{-1}(x_t)$; the result must be within
  that many pixels of $x_r$ (forward-backward check; it catches matches on a
  repetitive structure whose reverse match goes elsewhere). Costs one more match.
- `peak_ratio` as always (section 4); the automatic policy needs
  $\ge1.3$.

### 8.7 Measured behaviour

Real aerial block (enrich nadir 2, 39 images, almost pure translation; world
coordinates ignored, band 8 px): with 1 / 2 / 3 manual clicks kept per point
(117 / 100 / 83 hidden measurements), within 5 px 76 / 83 / 80 % without warp and
90 / 96 / 95 % with `vertical`, median error 0.06-0.08 px. One wrong match was
accepted, with a single click and `vertical` (the true point on the image edge);
none otherwise. Earlier figures (74 vs 86-89 %) used the georeferenced world
coordinates as the prediction instead of the band search. Belvedere stereo pair (7 points, two
different cameras 10 m apart): 0-2 of 7 within 5 px for every setting tried. With the
exact depth, 4 of 7 points score only 0.0-0.2 at the true position (viewpoint and
sensor differences on a rock face), and the others, 0.4-0.9, are lost among the
candidate positions of a long curve. Template matching, even warped, does not
replace several measurements or a feature matcher for such pairs
(`scripts/eval_block_real.py` reproduces the numbers).

## 9. Limitations

- **Lighting that varies inside the template** (shadow edges), **large
  geometric change** and **extreme noise or low contrast** produce complete
  errors in the first (integer) stage; the plain correlation methods here do not
  handle them completely. Orientation correlation and the Wallis refinement
  (section 3, 5.4) remove most shadow failures; large geometric change needs the
  template warp from the camera poses (section 8).
- **Repetitive patterns** (a lattice of identical targets) give rival peaks.
- **The evaluation is synthetic.** The warps are exact and smooth, the noise is
  Gaussian / signal dependent, shadows are smooth edges; compression, vegetation
  moving in the wind, specular surfaces and lens effects are not modelled, and the
  severity of the conditions is chosen to break the methods, so the outlier rates
  are not expectations for real images. Real accuracy has not been measured and
  must be checked on real series with reference measurements. 40 pairs per case
  give rough rates (steps of 2.5 % per case).
- The AUC figures are given only where each group has at least 5 pairs.

## References

- Lewis, J. P. (1995). *Fast Normalized Cross-Correlation.* Vision Interface '95
  (expanded version online): <https://www.scribblethink.org/Work/nvisionInterface/nip.html>
- Evangelidis, G. D., & Psarakis, E. Z. (2008). Parametric image alignment using
  enhanced correlation coefficient maximization. *IEEE Transactions on Pattern
  Analysis and Machine Intelligence*, 30(10), 1858-1865.
  <https://doi.org/10.1109/TPAMI.2008.113>
- Debella-Gilo, M., & Kääb, A. (2011). Sub-pixel precision image matching for
  measuring surface displacements on mass movements using normalized
  cross-correlation. *Remote Sensing of Environment*, 115(1), 130-142. (DOI not
  verified here; look it up on [Crossref](https://search.crossref.org/?q=Debella-Gilo+K%C3%A4%C3%A4b+sub-pixel+precision+image+matching+normalized+cross-correlation).)
- Höhle, J., & Höhle, M. (2009). Accuracy assessment of digital elevation models
  by means of robust statistical methods. *ISPRS Journal of Photogrammetry and
  Remote Sensing*, 64(4), 398-406. (NMAD; cited from memory, DOI not verified.)
- Fitch, A. J., Kadyrov, A., Christmas, W. J., & Kittler, J. (2002). Orientation
  correlation. *Proceedings of the British Machine Vision Conference*, 11.1-11.10.
  <https://doi.org/10.5244/C.16.11>
- Heid, T., & Kääb, A. (2012). Evaluation of existing image matching methods for
  deriving glacier surface displacements globally from optical satellite imagery.
  *Remote Sensing of Environment*, 118, 339-355. (Compares normalised
  cross-correlation, phase and orientation-based correlation methods; DOI not
  verified here.)
- Wallis, R. (1976). An approach for the space variant restoration and enhancement
  of images. *Proc. Symposium on Current Mathematical Problems in Image Science*,
  Monterey. (Cited from secondary sources; not accessed.)
- Zuiderveld, K. (1994). Contrast limited adaptive histogram equalization. In P. S.
  Heckbert (Ed.), *Graphics Gems IV* (pp. 474-485). Academic Press.
- Messerli, A., & Grinsted, A. (2015). Image georectification and feature tracking
  toolbox: ImGRAFT. *Geoscientific Instrumentation, Methods and Data Systems*, 4,
  23-34. <https://doi.org/10.5194/gi-4-23-2015>
- OpenCV: [template matching](https://docs.opencv.org/5.0/py_tutorials/py_imgproc/py_template_matching/py_template_matching.html),
  [`findTransformECC`](https://docs.opencv.org/4.3.0/dc/d6b/group__video__track.html).
- COLMAP: [output format](https://colmap.github.io/format.html) and
  [database format](https://colmap.github.io/database.html) (pixel coordinate
  convention).
