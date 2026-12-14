"""Build the static demo site (for GitHub Pages) from the committed demo files.

    uv run --with pillow python demo/build_site.py [OUT_DIR]   (default: demo/_site)

Inputs (all in demo/): images/, reconstruction.json (camera poses), collimation.json
(the GCP project), demo.js (in-browser stand-in for the server API) and the front end
of src/gcp_collimator/static. The output is plain files in demo/_site/ by default
(git-ignored: the GitHub workflow builds it at each release).
Nothing is sent anywhere and nothing is saved by the demo itself.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DEMO = Path(__file__).resolve().parent
STATIC = ROOT / "src" / "gcp_collimator" / "static"

BANNER = (
    '<div id="demo-banner">DEMO: this is a static demo of gcp-collimator. '
    "Nothing you do is saved or sent anywhere, and reloading the page resets "
    "everything. The images are a downscaled subset of the ENRICH dataset (see "
    "demo/README.md). Importing images, a reconstruction or markers is "
    "disabled: the images and the reconstruction are already loaded in the "
    "background. Create new markers, collimate them and export them.</div>"
)

BANNER_CSS = (
    "<style>#demo-banner{position:fixed;top:0;left:0;right:0;z-index:1000;"
    "padding:4px 10px;background:#b36b00;color:#fff;"
    "font:600 12px system-ui,sans-serif;text-align:center}"
    "body{padding-top:26px;box-sizing:border-box}"
    "button:disabled{opacity:.35;cursor:not-allowed}</style>"
)


NOTICE = """<section id="data-notice" class="small">
<h2>Sample data</h2>
<p>Images, GCPs and camera poses come from the ENRICH dataset (CC BY-NC 3.0),
downscaled, with metadata removed, a subset selected and the reconstruction
recomputed for this demo. Please use the original dataset for any reference work.</p>
<p>&copy; 2022 Imaging and Vision Laboratory (IVL) - University of Milano-Bicocca,
3D Optical Metrology (3DOM) unit - Bruno Kessler Foundation (FBK).
All rights reserved.</p>
<p>Authors: D. Marelli, L. Morelli, E. M. Farella, S. Bianco, G. Ciocca, F. Remondino.
Dataset: <a href="https://board.unimib.it/datasets/md7f7c5pzn/1">dataset page</a>
(DOI 10.17632/md7f7c5pzn.1). Paper:
<a href="https://doi.org/10.1016/j.isprsjprs.2023.03.002">doi.org/10.1016/j.isprsjprs.2023.03.002</a>.</p>
<p>Non-commercial use only:
<a href="https://creativecommons.org/licenses/by-nc/3.0/">CC BY-NC 3.0</a>.</p>
</section>
"""


def image_list(recon: dict) -> list[dict]:
    """Name, size and orientation of each demo image (sizes read from the files)."""
    out = []
    for f in sorted((DEMO / "images").glob("*.jpg")):
        with Image.open(f) as im:
            width, height = im.size
        pose = recon["images"].get(f.name)
        out.append(
            {
                "name": f.name,
                "width": width,
                "height": height,
                "oriented": pose is not None,
                "focal": pose["fx"] if pose else None,
            }
        )
    return out


def build(out: Path) -> None:
    """Write the static site to `out`."""
    if out.exists():
        shutil.rmtree(out)
    (out / "static").mkdir(parents=True)
    for f in STATIC.iterdir():
        if f.suffix in {".css", ".js"} and f.name != "app.js":
            shutil.copy(f, out / "static" / f.name)
    # relative URLs: GitHub Pages project sites live under a sub-path
    app = (STATIC / "app.js").read_text().replace('"/api/images/"', '"images/"')
    (out / "static" / "app.js").write_text(app)
    shutil.copy(DEMO / "demo.js", out / "static" / "demo.js")
    shutil.copytree(DEMO / "images", out / "images")
    # sample CSVs to import from Markers… (gcp_world.csv, gcp_observations.csv)
    csvs = sorted(DEMO.glob("gcp_*.csv"))
    if csvs:
        (out / "examples").mkdir()
        for f in csvs:
            shutil.copy(f, out / "examples" / f.name)

    recon = json.loads((DEMO / "reconstruction.json").read_text())
    images = image_list(recon)
    (out / "static" / "demo_images.js").write_text(
        "window.DEMO_IMAGES = " + json.dumps(images, indent=1) + ";\n"
    )
    (out / "static" / "demo_recon.js").write_text(
        "window.DEMO_RECON = " + json.dumps(recon) + ";\n"
    )
    project = json.loads((DEMO / "collimation.json").read_text())
    (out / "static" / "demo_points.js").write_text(
        "window.DEMO_POINTS = " + json.dumps(project["points"]) + ";\n"
    )

    html = (STATIC / "index.html").read_text()
    html = html.replace('href="/static/style.css"', 'href="static/style.css"')
    html = html.replace(
        "<title>GCP collimator</title>", "<title>[DEMO] GCP collimator</title>"
    )
    html = html.replace(
        '<script src="/static/app.js"></script>',
        '<script src="static/demo_images.js"></script>\n'
        '  <script src="static/demo_points.js"></script>\n'
        '  <script src="static/demo_recon.js"></script>\n'
        '  <script src="static/demo.js"></script>\n'
        '  <script src="static/app.js"></script>',
    )
    # fixed bar: <body> is a flex row, so an in-flow banner would squeeze the layout
    # the sample-data notice goes at the end of the Export panel
    marker = '      <p id="export-hint" class="muted small hint"></p>\n    </section>'
    assert marker in html, "export panel not found in index.html"
    html = html.replace(marker, marker + "\n" + NOTICE, 1)
    html = html.replace("</head>", BANNER_CSS + "</head>", 1)
    html = html.replace("<body>", "<body>\n" + BANNER, 1)
    # GitHub Pages lets browsers cache the files for minutes: a version in each URL
    # makes a new page load its own scripts and styles, never older cached copies
    digest = hashlib.sha256()
    for f in sorted((out / "static").iterdir()):
        digest.update(f.read_bytes())
    version = digest.hexdigest()[:10]
    html = re.sub(
        r'((?:src|href)="static/[^"]+\.(?:js|css))"', rf'\1?v={version}"', html
    )
    (out / "index.html").write_text(html)
    (out / ".nojekyll").write_text("")


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else DEMO / "_site"
    build(target)
    print("site written to", target)
