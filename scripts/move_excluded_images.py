"""Move (or delete) the images excluded in a gcp-collimator project.

Image names come from the project JSON (`excluded_images`) or a text file with one
name per line. Names are relative to the image directory, so the directory tree is
kept under the destination.

    python scripts/move_excluded_images.py project.json --dest images_excluded
    python scripts/move_excluded_images.py --list names.txt --image-dir images --delete

Dry run by default; pass `--apply` to touch files. With a project JSON, `--apply` then
removes the handled names from its `excluded_images` list (the originals are saved as
`<project>.json.bak`), so those images are no longer excluded; pass `--keep-list` to
leave the list alone. Close the project in gcp-collimator first, or its next save
will write the old list back.
"""

import argparse
import json
import re
import shutil
from pathlib import Path


def names_from_project(project: Path) -> tuple[list[str], Path]:
    """Excluded image names and the image directory of a project JSON."""
    data = json.loads(project.read_text())
    image_dir = (project.parent / data["sources"]["image_dir"]).resolve()
    return list(data.get("excluded_images", [])), image_dir


def names_from_list(path: Path) -> list[str]:
    lines = (line.strip() for line in path.read_text().splitlines())
    return [line for line in lines if line and not line.startswith("#")]


def remove_from_project(project: Path, handled: set[str]) -> int:
    """Drop `handled` from `excluded_images` in the JSON text, keeping its layout.

    Saves the original as `<project>.bak`. Returns the number of names removed.
    """
    text = project.read_text()
    match = re.search(r'^( *)"excluded_images": (\[.*?\]),?\n', text, re.S | re.M)
    if match is None:
        return 0
    names = json.loads(match.group(2))
    kept = [n for n in names if n not in handled]
    indent = match.group(1)
    if kept:
        body = ",\n".join(f"{indent}  {json.dumps(n)}" for n in kept)
        new = f'{indent}"excluded_images": [\n{body}\n{indent}],\n'
    else:
        new = ""  # gcp-collimator omits an empty list
    shutil.copy(project, project.with_name(project.name + ".bak"))
    project.write_text(text[: match.start()] + new + text[match.end() :])
    return len(names) - len(kept)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("project", nargs="?", type=Path, help="gcp-collimator project JSON")
    parser.add_argument("--list", type=Path, help="text file of image names (instead of the project's)")
    parser.add_argument("--image-dir", type=Path, help="image root (default: from the project)")
    parser.add_argument("--dest", type=Path, help="folder to move the images into")
    parser.add_argument("--delete", action="store_true", help="delete instead of moving")
    parser.add_argument("--keep-list", action="store_true", help="leave excluded_images in the project JSON")
    parser.add_argument("--apply", action="store_true", help="actually do it (default: dry run)")
    args = parser.parse_args()

    if args.project is None and args.list is None:
        parser.error("give a project JSON or --list")
    if args.delete == (args.dest is not None):
        parser.error("give exactly one of --dest or --delete")

    image_dir = args.image_dir
    if args.project is not None:
        project_names, project_dir = names_from_project(args.project)
        image_dir = image_dir or project_dir
    names = names_from_list(args.list) if args.list else project_names
    if image_dir is None:
        parser.error("--image-dir is required with --list and no project")

    done = missing = 0
    handled: set[str] = set()
    for name in names:
        src = image_dir / name
        if not src.is_file():
            missing += 1
            continue
        if args.apply:
            if args.delete:
                src.unlink()
            else:
                dst = args.dest / name
                dst.parent.mkdir(parents=True, exist_ok=True)
                shutil.move(src, dst)
        handled.add(name)
        done += 1

    verb = "deleted" if args.delete else f"moved to {args.dest}"
    prefix = "" if args.apply else "[dry run] would have "
    print(f"{prefix}{verb}: {done} images; {missing} not found in {image_dir}")

    if args.project is not None and not args.keep_list:
        if args.apply:
            n = remove_from_project(args.project, handled)
            print(f"removed {n} names from excluded_images in {args.project} (backup: .bak)")
        else:
            print(f"[dry run] would remove {done} names from excluded_images in {args.project}")


if __name__ == "__main__":
    main()
