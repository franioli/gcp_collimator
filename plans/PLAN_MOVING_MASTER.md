# Moving master for long series

**Status:** idea, not started; out of scope of [PLAN_COREGISTRATION.md](PLAN_COREGISTRATION.md). Roadmap: [ROADMAP.md](../ROADMAP.md).

Today every image of a series is coregistered to one fixed master
(PLAN_COREGISTRATION.md). Over a long series the scene
changes: snow, light, a glacier that moves. Images far in time from the master may then
match it poorly, while their neighbours in time would match well.
- **Idea:** coregister each image to a nearby reference (the previous image, or a
  master per period). Reach the series master by chaining the transforms:
  `H_I→M = H_R→M · H_I→R`.
- **Cost:** errors add up along a chain, so a long chain drifts. Ways to limit it: chain
  only between periods (a few masters), or fit all transforms of a series together so
  they stay consistent around loops.
- **Start when** templates from the master fail on images far from it in time and
  several masters per series are needed.
- **Open:** how the references are chosen (by time, by match quality); how the export
  shows a chained transform and its accumulated uncertainty.
