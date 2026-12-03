# TODO

The most important things to do, in order. Details, and the longer-term ideas
(bundle adjustment, SQLite storage, per-point accuracy, ...), are in [PLAN.md](PLAN.md).

1. **Template matching: finish and test.** Block mode with one measurement: **search
   along the epipolar band** (missing today: the curve only checks the result), then
   template warp; masks and template bank; validation on real data with
   ground truth; look into "not found (border)"; progress and cancel for long runs.
2. **Interoperability with other software:** OpenDroneMap, Ames Stereo Pipeline,
   MicMac v2, starting from real files.
3. **More orientation sources:** start from a Metashape orientation (camera XML);
   OpenCV calibration + poses; Sim3 to the world frame.
4. **Packaging and publishing:** PyPI package, CI, changelog, quickstart.
5. **UI:** workflow hints, accessibility, narrow-screen layout (PLAN.md, part B).
