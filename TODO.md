# TODO

The most important things to do, in order. Details, and the longer-term ideas
(bundle adjustment, SQLite storage, per-point accuracy, ...), are in [PLAN.md](PLAN.md).

- **Template matching: UI and the hard case.** Engine done (epipolar band, plane warp,
   masks, template bank, back check, progress / cancel; PLAN_MATCHING.md, phase 4). Left:
   the review UI and options panel (`warp`, `band_px`, masks, cancel button); single-click
   wide-baseline pairs such as Belvedere (0-2 of 7 found) need several measurements or a
   feature matcher; a way to choose the plane (`warp`) per point.
- in the csv export, sort the rows by image, not by marker (or even better, create a option button for the export to choose the sorting method).
- possibility to add the maker world coordinates in the GUI (in addition to csv import) for prediction and for export in the csv file
- **Interoperability with other software:** OpenDroneMap, Ames Stereo Pipeline,
   MicMac v2, starting from real files.
- **More orientation sources:** start from a Metashape orientation (camera XML);
   OpenCV calibration + poses; Sim3 to the world frame.
- **Packaging and publishing:** PyPI package, CI, changelog, quickstart.
- **UI:** workflow hints, accessibility, narrow-screen layout (PLAN.md, part B).
