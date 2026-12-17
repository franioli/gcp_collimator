# TODO

What I have to finish soon. Everything else is in [ROADMAP.md](ROADMAP.md).

0. **Transformation from image features** (plan written, waiting for the answers to its open
   questions): [PLAN_FEATURE_COREGISTRATION.md](plans/PLAN_FEATURE_COREGISTRATION.md).

1. **Smaller stored transforms.** The project file grew (815 KB vs 596 KB for Belvedere)
   because every image stores a 3x3 matrix. Write them compactly or not at all
   ([PLAN_COREGISTRATION.md](plans/PLAN_COREGISTRATION.md), "Implementation notes").
2. **Check the coregistration on a real full matching run:** compare the robust methods,
   and look at the D66 master measurement (it disagrees by ~6 px in 141 of 178 p2 images).
3. **Template matching: validate on real data** (thresholds, bank, masks, the "not found
   (border)" cases) and click through the options panel in a browser
   ([PLAN_MATCHING.md](plans/PLAN_MATCHING.md), "Status and what is still to do").
4. **CI** on every push: tests, ruff, mypy (today only the demo and the release run).
