"""Check downloaded Release assets without loading a checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path


def verify(directory, require_all=False):
    manifest = json.loads(Path(__file__).with_name("checkpoints.json").read_text("utf-8"))
    found = 0
    for entry in manifest:
        path = directory / entry["asset"]
        if not path.is_file():
            if require_all:
                raise FileNotFoundError(path)
            continue
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for block in iter(lambda: stream.read(4 << 20), b""):
                digest.update(block)
        if digest.hexdigest() != entry["sha256"] or path.stat().st_size != entry["bytes"]:
            raise ValueError(f"Size or SHA-256 mismatch for {path.name}")
        print(f"OK  {path.name}")
        found += 1
    if not found:
        raise FileNotFoundError(f"No released checkpoints found in {directory}.")
    print(f"Verified {found}/{len(manifest)} release assets.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=Path("weights"))
    parser.add_argument("--require-all", action="store_true")
    args = parser.parse_args()
    verify(args.directory, args.require_all)
