"""Restore the project's image names in a Metashape COLMAP export.

Metashape names exported images `<name>_<N>.jpg`; the app matches images by
exact name. This rewrites only `sparse/0/images.txt`, and only where the
project's image folder has the name without the `_<N>` suffix.

Usage:
    uv run python scripts/metashape_colmap_names.py colmap/ path/to/images

`colmap/` is the folder that contains `sparse/0/`. Run it once per export.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

SUFFIX = re.compile(r"(.+)_\d+(\.\w+)")


def restore_names(export: Path, image_dir: Path) -> int:
    """Rename the images of `export/sparse/0/images.txt`; returns the count."""
    names = {p.name for p in image_dir.iterdir()}
    path = export / "sparse" / "0" / "images.txt"
    out: list[str] = []
    renamed = 0
    pose_line = True  # COLMAP writes a pose line, then a points line, per image
    for line in path.read_text().splitlines():
        if line.startswith("#") or not line.strip():
            out.append(line)
            continue
        if pose_line:
            fields = line.split()
            m = SUFFIX.fullmatch(fields[9])
            if m and m.group(1) + m.group(2) in names:
                fields[9] = m.group(1) + m.group(2)
                line = " ".join(fields)
                renamed += 1
        out.append(line)
        pose_line = not pose_line
    path.write_text("\n".join(out) + "\n")
    return renamed


def main() -> None:
    """Command line."""
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("export", type=Path, help="folder containing sparse/0")
    p.add_argument("image_dir", type=Path, help="project image folder")
    args = p.parse_args()
    n = restore_names(args.export, args.image_dir)
    print(f"renamed {n} images in {args.export / 'sparse/0/images.txt'}")


if __name__ == "__main__":
    main()
