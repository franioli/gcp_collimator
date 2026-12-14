"""Add the tie-point depths of `sparse_georef/` to `reconstruction.json`.

The static demo draws epipolar lines for a point measured in one image only.
Their extent (`range`) and the guessed depth of the point (`tie`: the sparse
points seen by the image, as pixel and distance from the camera) come from the
sparse points, as in `ColmapOrientation`. Needs pycolmap. Run from the repo root:
`uv run python demo/export_reconstruction.py`.
"""

from __future__ import annotations

import json
from pathlib import Path

from gcp_collimator.orientation import ColmapOrientation

DEMO = Path(__file__).parent
MAX_TIE = 400  # tie points kept per image (keeps the file small)


def main() -> None:
    """Rewrite `reconstruction.json` with `range` and `tie` per image."""
    orient = ColmapOrientation(str(DEMO / "sparse_georef"))
    path = DEMO / "reconstruction.json"
    data = json.loads(path.read_text())
    for name, entry in data["images"].items():
        rng = orient.depth_range(name)
        uv, dist = orient._tie[name]
        step = max(1, len(dist) // MAX_TIE)
        entry["range"] = [round(v, 3) for v in rng] if rng else None
        entry["tie"] = [
            [round(float(a), 1), round(float(b), 1), round(float(d), 2)]
            for (a, b), d in zip(uv[::step], dist[::step], strict=True)
        ]
    path.write_text(json.dumps(data, indent=1) + "\n")


if __name__ == "__main__":
    main()
