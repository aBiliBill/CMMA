"""Prepare the fixed CMMA split from the SUES-200-512x512 release."""

import argparse
import json
import os
import shutil
from pathlib import Path


SPLIT = Path(__file__).with_name("sues_split.json")
HEIGHTS = ("150", "200", "250", "300")


def read_split():
    split = json.loads(SPLIT.read_text(encoding="utf-8"))
    expected = {f"{i:04d}" for i in range(1, 201)}
    if (len(split["train"]) != 120 or len(split["test"]) != 80
            or set(split["train"] + split["test"]) != expected):
        raise ValueError("Expected 120 training sites and 80 disjoint test sites")
    return split


def check_entries(folder, names, directories):
    """Check the released filenames. Ignore non-image metadata files."""
    names = set(names)
    found = set()
    with os.scandir(folder) as files:
        for file in files:
            if file.name.startswith("."):
                continue
            if file.is_symlink():
                raise ValueError(f"Expected a regular dataset entry: {file.path}")
            if directories and file.is_dir():
                found.add(file.name)
            elif not directories and file.is_file() and file.name.lower().endswith(
                    (".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff")):
                if not file.stat().st_size:
                    raise ValueError(f"Empty image: {file.path}")
                found.add(file.name)
    if found != names:
        missing, extra = sorted(names - found)[:5], sorted(found - names)[:5]
        raise ValueError(f"{folder}: missing {missing}, unexpected {extra} (first five)")


def plan(source, split):
    """Validate all source entries and list source/destination directory pairs."""
    satellites, drones = source / "satellite-view", source / "drone_view_512"
    ids = split["train"] + split["test"]
    for base in (satellites, drones):
        check_entries(base, ids, directories=True)
    frames = tuple(f"{i}.jpg" for i in range(50))
    test = set(split["test"])
    folders = []
    for site in ids:
        check_entries(satellites / site, ["0.png"], directories=False)
        check_entries(drones / site, HEIGHTS, directories=True)
        prefixes = ("query_", "gallery_") if site in test else ("",)
        tree = "Testing" if site in test else "Training"
        for h in HEIGHTS:
            check_entries(drones / site / h, frames, directories=False)
            for prefix in prefixes:
                target = Path(tree) / h
                folders.append((satellites / site, target / (prefix + "satellite") / site, ("0.png",)))
                folders.append((drones / site / h, target / (prefix + "drone") / site, frames))
    return folders


def prepare(source, output, mode="hardlink", check_only=False):
    if mode not in {"copy", "hardlink"}:
        raise ValueError("Unknown file creation mode")
    source, output = Path(source).resolve(strict=True), Path(output)
    if output.is_symlink():
        raise FileExistsError(output)
    output = output.resolve()
    if source == output or source in output.parents or output in source.parents:
        raise ValueError("Source and output must be separate directories")
    if not check_only and output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")
    folders = plan(source, read_split())
    count = sum(len(names) for _, _, names in folders)
    if check_only:
        return count
    if mode == "hardlink":
        parent = next(p for p in output.parents if p.exists())
        if source.stat().st_dev != parent.stat().st_dev:
            raise ValueError("Hard links require the same filesystem. Use --mode copy.")
    output.mkdir(parents=True, exist_ok=False)
    for src, relative, names in folders:
        dst = output / relative
        dst.mkdir(parents=True, exist_ok=False)
        for name in names:
            if mode == "hardlink":
                os.link(src / name, dst / name)
            else:
                with (src / name).open("rb") as inp, (dst / name).open("xb") as out:
                    shutil.copyfileobj(inp, out)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="Extracted SUES-200-512x512 root")
    parser.add_argument("--output", type=Path, default=Path("DATA/SUES-200"),
                        help="New directory outside the source tree (default: DATA/SUES-200)")
    parser.add_argument("--check-only", action="store_true", help="Validate the input and report counts only")
    parser.add_argument("--mode", choices=["hardlink", "copy"], default="hardlink")
    args = parser.parse_args()
    try:
        count = prepare(args.source, args.output, args.mode, args.check_only)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Preparation failed: {error}\n")
    action = "Planned" if args.check_only else "Created"
    print(f"Verified 120 training and 80 test sites at each of four heights. "
          f"{action} {count:,} image entries.")


if __name__ == "__main__":
    main()
