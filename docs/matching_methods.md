# Template matching methods

How `gcp_collimator.matching` locates a point of one image in another image.
It covers what is implemented today (phase 1 of [PLAN_MATCHING.md](../PLAN_MATCHING.md)),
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
                    matched point (u', v') + flags
```

`match_point(reference, ref_uv, target, guess_uv, params)` runs all of it;
`match_chip(template, search, params)` starts from two ready-made chips (this is
what the warped templates of the oriented-block case will use).

Parameters (`MatchParams`): `half_template` h (15), `search_radius` r (40),
`subpixel` (`none`, `parabola` default, `ecc`), `ecc_motion` (`translation`
default, `affine`).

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
template (section 8).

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

### 5.3 `ecc`: enhanced correlation coefficient alignment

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

The two motion models, `ecc_motion`:

| | `translation` (default) | `affine` |
|---|---|---|
| Warp $\varphi(x;\mathbf p)$ | $x+t$ | $Ax+t$, $A$ a $2\times2$ matrix |
| Parameters | 2 | 6 |
| Absorbs | a shift | shift, rotation, scale, shear (a locally planar surface seen from another direction) |
| Risk | none beyond ZNCC's | the extra 4 parameters also fit non-geometric differences (a shadow edge), which then move the estimated centre |

`translation` is the continuous version of the ZNCC peak search. It is more
accurate than the parabola on clean data because it maximises $\rho$ itself instead
of fitting a model to its samples. `affine` is meant for templates whose geometry
really differs (oblique views in an aerial block, or a rotated camera); section 7
measures its gain on warped images and its cost under shadows.

## 6. Choosing a method

| situation | use | why (section 7) |
|---|---|---|
| default, unknown conditions | `parabola` | robust, 0.2 ms; ECC is not better under shadows |
| same camera, stable light, sharp target | `ecc` + `translation` | inlier NMAD 0.016 vs 0.024 px on the `easy` condition |
| strong shadows or lighting change | `parabola` | median 0.67 px vs 1.04 (ECC translation) and 1.30 (ECC affine) |
| the target is rotated / scaled / sheared between images | `ecc` + `affine` | inlier NMAD 0.029 vs 0.216 px on the `affine` condition |

None of the three changes *whether* the point is found: that is decided by the
integer ZNCC peak (section 7).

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

The report ends with box plots (log axis) of all errors per condition and per
scene.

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

## 8. Limitations

- **Lighting that varies inside the template** (shadow edges), **large
  geometric change** and **extreme noise or low contrast** produce complete
  errors in the first (integer) stage; the plain correlation methods here do not
  handle them. Planned: orientation correlation (phase 3, as in ImGRAFT,
  [Messerli & Grinsted 2015](https://doi.org/10.5194/gi-4-23-2015)) and the
  template warp from the camera poses (phase 4).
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
- Messerli, A., & Grinsted, A. (2015). Image georectification and feature tracking
  toolbox: ImGRAFT. *Geoscientific Instrumentation, Methods and Data Systems*, 4,
  23-34. <https://doi.org/10.5194/gi-4-23-2015>
- OpenCV: [template matching](https://docs.opencv.org/5.0/py_tutorials/py_imgproc/py_template_matching/py_template_matching.html),
  [`findTransformECC`](https://docs.opencv.org/4.3.0/dc/d6b/group__video__track.html).
- COLMAP: [output format](https://colmap.github.io/format.html) and
  [database format](https://colmap.github.io/database.html) (pixel coordinate
  convention).
