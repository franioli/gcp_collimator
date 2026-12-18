# Image quality: what exists, what was found, what is open

Status (2026-12-18): a built-in, series-relative quality score exists. A learned detector was
tested and works much better, but is **not** part of this package: the decision is to build a better
detector externally and plug it in through a small interface (section 5), so that this package stays
small.

## 1. What is built

- `src/gcp_collimator/quality.py`: seven statistics per image (blur, local contrast, dark channel,
  1-99 % luminance range, clipped shares), each normalised against the **other images of the same
  series** (median and MAD). Score = mean of the two lowest of `sharp`, `contrast`, `haze`,
  `range`: 0 is typical, negative is worse. No model, no training, about 16 s for 437 images.
- Statistics stored in the project (`series.<key>.quality`), threshold in `settings.quality`; the
  score is computed from them. Images taken out of the project keep their statistics as the reference
  population (otherwise removing the worst images moves the median and the next worst fall under the
  threshold in turn). Scores and candidates cover only the images in the project now.
- UI: Series tab, Epochs: *Assess quality*, a sortable **Quality** column, *reject below*,
  *Remove below threshold…* (and an option to remove right after assessing). Export tab: *Move
  removed images…*. CLI: `gcp-collimator quality PROJECT [--series] [--reject-below X] [--apply]`.

## 2. How good it is (Belvedere, 579 labelled images)

Ground truth: the images moved by hand to `images_excluded_bad_quality/` (bad) versus those kept.

| | p2 | p3 |
|---|---|---|
| AUC, built-in score | 0.90 | 0.82 |
| bad found at threshold -1.5 | 61 % | 48 % |
| kept lost at -1.5 | 1 % | 1 % |

Score of the *remaining* images in the folder: only 2 are below -1.5, 36 below -1.0 (23 p2, 13 p3).
The clearly bad ones are gone; what is left scores between -0.8 and -1.5, mixed with good ones.

## 3. Problems found

1. **Local artefacts are invisible to global statistics.** Rain drops on the lens
   (`p2_2026-10-19_045938.jpg`: dozens of round drops, score -0.83) and lens flare
   (`p2_2026-10-14_075942.jpg`: low sun, ghost discs, veiling) average out in the frame statistics.
2. **Hand-made local detectors failed.** Blob counts (DoG), Hough circles, round texture-free discs,
   saturated regions, and a comparison with the series' median image (wind-blown grass and small
   misalignments make the reference noisy) all ranked the rain image about 100th of 241: the
   rock and grass texture of the scenes looks "blobby" too.
3. **The score is relative.** On a series already cleaned of its bad images it still flags its worst
   few per cent; a series where most images are bad has no typical image to compare with. The
   threshold -1.5 was judged on a series that still contained the bad images.
4. **Labels are noisy.** The "kept" set contains rain and flare images (a labelled-by-removal set can
   only hold what was removed). Flare images look alike across days (clear mornings, 06:59 and 07:59
   UTC, 11-17 October), so a classifier trained on the present labels learns that they are fine.
5. **Time of day is not a rule.** Flare depends on the sun position *and* on clouds: the share of bad
   images is flat across the day (25-50 % in every slot). At most a weak prior next to an image-based
   detector.
6. Image statistics of files that left the folder were once counted as images of the project (65 of
   67 "candidates" were missing files); fixed, kept as reference only.

## 4. The learned detector that was tested (not integrated)

Frozen DINOv2-base (448 px input, CLS plus mean patch tokens, 1536 numbers per image) and a
standardised logistic regression with balanced classes, trained on the 579 labelled images and tested
**leaving whole days out** (8 folds):

- AUC **0.967** (p2 0.92, p3 0.99), at p > 0.5: 88 % of the bad found, 8-10 % of the kept flagged.
- The rain image: probability of bad 0.91-1.00, the **most suspicious of all 281 kept images**
  although it was held out.
- 22-27 kept images above 0.5, mostly genuinely poor (p3 06:00/07:00 on 6, 12 and 17 October; p2
  on 19 October).
- The flare image: 0.02-0.06, not found. Its nearest neighbours in the embedding are the 07:59 and
  06:59 frames of 11-17 October, all in the kept set, so they act as negative examples.
- Cost: torch and transformers (about 200 MB wheels, CPU) plus the 350 MB model; about 0.3 s per
  image on 16 cores. The trained model is small (about 25 KB).
- Limits: trained on one camera and one season, 579 labels, cross-validation and not a fresh test
  set; other cameras or years need their own labels.

The standalone project `/home/francesco/dev/imge-quality` (`iqclass`) is the natural home: it has the
embedding cache, the DINOv2 pipeline, the labelling workflow, and a plan for handcrafted features,
heads, evaluation and a per-image JSON sidecar. It currently has the data-preparation steps only
(scan, sample, embed, dedup, cluster), and its 30 clusters are not labelled.

## 5. Interface proposed between the two packages (not built here)

The external detector writes one table; gcp-collimator reads it. Nothing else is shared.

```
image,score,label,reason,model
p2/p2_2026-10-19_045938.jpg,0.02,rain_drops,drops on the lens,iqclass-dinov2-base/2026-12
p2/p2_2026-10-14_075942.jpg,0.10,flare,sun flare,iqclass-dinov2-base/2026-12
```

- `image`: the name relative to the project's image folder (as in the project file).
- `score`: P(usable) in [0, 1], higher is better (the `usable_score` of the `iqclass` sidecar);
  optional `label` (`clear`, `cloudy`, `fog`, `blur`, `dark`, `overexposed`, `rain_drops`, `flare`,
  `corrupt`, ...), `reason` and `model` are text.
- In this package: `gcp-collimator quality PROJECT --import scores.csv` and an *Import scores…*
  button store them as a second source (`series.<key>.quality_external`), show a second column
  (*Usable*) and a *Reason* tooltip, and let *Remove below threshold…* work on either score or both
  (a threshold per score). An image missing from the file is simply unscored.
- Names must match the project's; an image renamed or moved needs re-importing.

## 6. Open topics

1. Build the external detector (or finish `iqclass` phases 2-3): label the clusters, add rain and
   flare as classes, retrain on corrected labels. The 11-17 October 06:59 and 07:59 p2 frames, and
   the kept images above 0.5, are the first candidates to review.
2. Implement the import interface of section 5 here (small: a CSV reader, one project field, one
   column, one threshold).
3. Use the quality in tracking instead of only removing: skip or down-weight poor images, or require
   a higher match score in them.
4. A "restore removed images" list (the removed list is emptied when the files are moved; moving them
   back brings them back into the project).
5. Whether the built-in score stays once an external one exists: it is cheap and needs no labels, a
   reasonable pre-filter; its threshold should be re-checked on each new series.
6. A localised drop and flare detector without a learned model: not found in the tests above; a
   likely direction is a detector trained on synthetic drops or on labelled patches, which is the
   external package's job.
