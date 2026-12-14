# TODO

The most important things to do, in order. Details, and the longer-term ideas
(bundle adjustment, SQLite storage, per-point accuracy, ...), are in [PLAN.md](PLAN.md).

- **Template matching: finish.** Engine, review UI, options panel, progress and cancel
   are done. Left, in order (details in PLAN_MATCHING.md): click through the options panel
   in a browser; choose the warp plane per point; re-triangulate with all matches;
   validate on real data (bank, masks, thresholds, the border cases); single-click
   wide-baseline pairs (Belvedere: 0-2 of 7) need several measurements or a feature matcher.
- in the csv export, sort the rows by image, not by marker (or even better, create a option button for the export to choose the sorting method).
- possibility to add the maker world coordinates in the GUI (in addition to csv import) for prediction and for export in the csv file
- **Interoperability with other software:** OpenDroneMap, Ames Stereo Pipeline,
   MicMac v2, starting from real files.
- **More orientation sources:** start from a Metashape orientation (camera XML);
   OpenCV calibration + poses; Sim3 to the world frame.
- **Packaging and publishing:** PyPI package, CI, changelog, quickstart.
- **UI:** workflow hints, accessibility, narrow-screen layout (PLAN.md, part B).
