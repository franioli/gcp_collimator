# Demo dataset

The images in `demo/images/` (used by the online demo) are **not** the work of
this project. They come from the **ENRICH** dataset, and they are not covered
by this repository's MIT license.

## Export in the demo

Export works in the demo: the CSV, Metashape XML and Metashape text files and the
quality report (CSV) are built in your browser and downloaded to your computer. Nothing is stored on the
site. Importing is disabled in the demo (images, reconstruction, project file and
markers): the images and the reconstruction are already loaded in the
background, and users can only create new markers, collimate them and export
them. Use a local run to import your own data.

## Source and modifications

- **Original dataset:** ENRICH-Aerial, nadir-2 block, from the ENRICH
  multi-purpose dataset: <https://board.unimib.it/datasets/md7f7c5pzn/1>
  (DOI [10.17632/md7f7c5pzn.1](https://doi.org/10.17632/md7f7c5pzn.1)).
- **What was changed:**
  - the images were **downsampled** (longest side 1500 px) and all metadata was
    removed, so the files are not the originals;
  - a **small portion** of the images was chosen by hand, for demo purposes only.
- **Ground control points:** the GCPs used in the demo come from the same
  dataset.
- **Reconstruction:** the demo uses the **`sparse_georef/`** model, a bundle
  adjustment of the downscaled images with the GCPs as constraints (see below), so
  predictions and world errors are shown. The static demo uses the poses, the
  camera intrinsics and, per image, a subsample of the tie points (pixel and
  distance from the camera); they are stored in `reconstruction.json`
  (`export_reconstruction.py`). A new point shows predictions in the other
  images once it is measured in two images; with one measurement it shows the
  epipolar lines and a depth-based guess, as the full app does.

## Camera and GCPs

- **True camera (original dataset):** `1 SIMPLE_PINHOLE 6016 4016 5865.4581785822538 3008 2008`
  (width, height, f, cx, cy). The downsampling scales every value:
  `fx = f * 1500/6016`, `fy = f * 1001/4016`, `cx = cx * 1500/6016`,
  `cy = cy * 1001/4016`. Because the downscale is not exactly isotropic, the
  two focal lengths differ slightly.
- **Reconstruction used by the demo** (`sparse_georef/`): the bundle adjustment of
  the downscaled images with the GCPs as constraints. Its camera is
  `1 SIMPLE_PINHOLE 1500 1001 1462.4646 750 500.5` (the true values above, scaled),
  and it registers all 21 images of the demo. The GCP world error is about 6 cm
  (median) and 8 cm (maximum). This is the model the demo project uses.
- **GCPs:** `collimation.json` is the project file of the demo (it points to
  `sparse_georef/`): the 17 GCPs with their survey coordinates and their image
  measurements, rescaled to the downscaled images with the same
  factors (`u * 1500/6016`, `v * 1001/4016`). The static demo starts with these
  GCPs. To use the project with the local app:
  `gcp-collimator demo/collimation.json`.

## Warning: not for reference

The reconstruction and all measurements that come from this subset **have lost
accuracy** through the downsampling, the removal of images and the manual
selection. The predictions and errors shown in the demo are therefore only for
checking how the app behaves, not for judging accuracy. They are only for testing the functionality of the collimator app,
and must **never** be used as a reference for accuracy or for any other purpose.
For any reference work, use the original ENRICH dataset.

## License and credits

ENRICH is distributed under **CC BY-NC 3.0** (Creative Commons
Attribution-NonCommercial 3.0). It may be used, copied and modified
without written agreement, provided the copyright notice below appears in all
copies. Any commercial distribution or publication of the data, in original or
modified form, requires prior written permission from the copyright owners.
This demo's images are modified versions, so the same non-commercial conditions
apply to them.

Copyright notice, as required by the license:

> © 2022 Imaging and Vision Laboratory (IVL) - University of Milano-Bicocca,
> 3D Optical Metrology (3DOM) unit - Bruno Kessler Foundation (FBK).
> All rights reserved.

**Authors of the dataset:** Davide Marelli, Luca Morelli, Elisa Mariarosaria
Farella, Simone Bianco, Gianluigi Ciocca, Fabio Remondino.

**Institutions:** University of Milano-Bicocca (Department of Informatics,
Systems and Communication) and Fondazione Bruno Kessler, 3DOM research unit.

Dataset version 1, published 13 March 2023 (DOI 10.17632/md7f7c5pzn.1).

## Reference paper

The dataset is described in:

> D. Marelli, L. Morelli, E. M. Farella, S. Bianco, G. Ciocca, F. Remondino.
> ENRICH: Multi-purposE dataset for beNchmaRking In Computer vision and
> pHotogrammetry. ISPRS Journal of Photogrammetry and Remote Sensing, 198,
> 84–98 (2023). DOI: <https://doi.org/10.1016/j.isprsjprs.2023.03.002>

## Using the original dataset

If you use these images, please cite the ENRICH dataset and its paper, and go
to the original dataset above for any reference, accuracy or evaluation work.

## Files in this folder

- `images/`: the 21 downscaled images (the subset used).
- `collimation.json`: the GCP project (open it with `gcp-collimator demo/collimation.json`).
- `sparse_georef/`: the reconstruction the project points to.
- `reconstruction.json`: the poses and tie points used by the static demo (made from `sparse_georef/` by `export_reconstruction.py`).
- `demo.js`: the in-browser stand-in for the server API.
- `gcp_world.csv` and `gcp_observations.csv`: sample CSV files to learn the import
  format: GCP survey coordinates and their image measurements in the demo images. Only the GCPs visible in the demo images are included. In a local run
  use *Markers…* to import them (world first, then observations); the static demo has imports disabled.
- `build_site.py`: builds the static site (see the main README).

The tools that prepared the dataset (downscaling, exports, GCP rescaling) and the
source files are kept outside the repository.

