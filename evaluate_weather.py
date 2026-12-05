"""Evaluate the paired, drone-only University-1652 weather benchmark."""
import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from checkpoints import load_checkpoint
from data import get_transforms, read_rgb
from evaluate import encode_batch, strict_fp32
from metrics import metric_from_score_row
from weather import CONDITIONS, evaluation_seed, perturb


def paired_paths(root):
    """Use the physical gallery copies of query images in both directions."""
    root = Path(root)
    paths = {}
    for view in ("drone", "satellite"):
        query = root / ("query_" + view)
        gallery = root / ("gallery_" + view)
        paths[view] = []
        for site in sorted(query.iterdir()):
            if not site.is_dir() or not site.name.isdecimal():
                continue
            names = sorted(p.name for p in site.iterdir() if p.suffix.lower() in (".jpg", ".jpeg"))
            if not names or (view == "satellite" and len(names) != 1):
                raise ValueError(f"Unexpected number of images in {site}")
            for name in names:
                image = gallery / site.name / name
                if not image.is_file():
                    raise FileNotFoundError(image)
                paths[view].append(image)
    drones, sats = paths["drone"], paths["satellite"]
    if not sats or {p.parent.name for p in drones} != {p.parent.name for p in sats}:
        raise ValueError("Satellite and drone query sites must agree.")
    return drones, sats


class WeatherImages(Dataset):
    def __init__(self, paths, condition):
        self.paths = paths
        self.condition = condition
        self.transform = get_transforms((384, 384))[0]

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        key = "/".join(path.parts[-3:])
        rgb = cv2.resize(read_rgb(path), (384, 384), interpolation=cv2.INTER_LINEAR_EXACT)
        rgb = perturb(rgb, self.condition, evaluation_seed(key, self.condition))
        digest = hashlib.sha256(rgb.tobytes()).digest()
        return self.transform(image=rgb)["image"], digest


def _worker_init(_):
    cv2.setNumThreads(0)


def _batches(net, paths, condition, digest, batch_size, workers, amp):
    loader = DataLoader(WeatherImages(paths, condition), batch_size=batch_size,
                        num_workers=workers, worker_init_fn=_worker_init)
    for images, hashes in loader:
        digest.update(b"".join(hashes))
        images = images.contiguous(memory_format=torch.channels_last)
        yield encode_batch(net, images, amp=amp)


def paired_scores(drone, satellite, *, scoring="residual-maxsim"):
    """Return D2S and S2D scores, both in [drone, satellite] order."""
    dg, dt = drone
    sg, st = satellite
    with strict_fp32(dg.device):
        glob = dg @ sg.T
        if scoring == "global":
            return glob, glob
        if scoring != "residual-maxsim":
            raise ValueError(f"Unknown scoring rule: {scoring}")
        regions = torch.einsum("dik,sjk->dsij", dt, st)
        return (glob + regions.amax(-1).mean(-1),
                glob + regions.amax(-2).mean(-1))


def _summarize(scores, queries, references):
    labels = np.array([int(p.parent.name) for p in references])
    valid = np.ones(len(labels), dtype=bool)
    hits, aps = [], []
    for row, path in zip(scores, queries):
        stats = metric_from_score_row(row, int(path.parent.name), labels, valid)
        hits.append(stats["first_positive_rank"] == 1)
        aps.append(stats["AP_trapezoid"])
    return {"R@1": 100. * np.mean(hits), "AP": 100. * np.mean(aps)}


@torch.inference_mode()
def evaluate_weather(net, test_root, conditions=CONDITIONS, *, batch_size=16,
                     workers=0, amp=False, scoring="residual-maxsim", allow_subset=False):
    if batch_size <= 0 or workers < 0:
        raise ValueError("Expected positive batch_size and nonnegative workers.")
    if not conditions or not set(conditions) <= set(CONDITIONS):
        raise ValueError("Select one or more known weather conditions.")
    drones, sats = paired_paths(test_root)
    if not allow_subset and (len(drones), len(sats)) != (37855, 701):
        raise ValueError("Expected 37,855 drone images and 701 satellites at the query sites.")
    net.eval()
    net.encoder.to(memory_format=torch.channels_last)
    sat_digest = hashlib.sha256()
    sat = tuple(torch.cat(c) for c in zip(*_batches(net, sats, "normal", sat_digest,
                                                      batch_size, workers, amp)))
    result = {"gallery_policy": "query-locations", "drone_images": len(drones),
              "satellite_images": len(sats), "satellite_rgb_digest": sat_digest.hexdigest(),
              "feature_precision": "amp" if amp else "fp32", "score_precision": "fp32",
              "scoring": scoring, "conditions": {}}
    forward = np.empty((len(drones), len(sats)), np.float32)
    reverse = np.empty_like(forward)
    for condition in conditions:
        digest = hashlib.sha256()
        batches = _batches(net, drones, condition, digest, batch_size, workers, amp)
        for i, drone in enumerate(batches):
            rows = slice(i * batch_size, (i + 1) * batch_size)
            d2s, s2d = paired_scores(drone, sat, scoring=scoring)
            forward[rows] = d2s.cpu().numpy()
            reverse[rows] = s2d.cpu().numpy()
        result["conditions"][condition] = {
            "D2S": _summarize(forward, drones, sats),
            "S2D": _summarize(reverse.T, sats, drones),
            "drone_rgb_digest": digest.hexdigest(),
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--test-root", type=Path, required=True)
    parser.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=CONDITIONS)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--scoring", choices=("residual-maxsim", "global"),
                        default="residual-maxsim")
    parser.add_argument("--device", choices=("cpu", "cuda"),
                        default="cuda" if torch.cuda.is_available() else "cpu")
    precision = parser.add_mutually_exclusive_group()
    precision.add_argument("--precision", choices=("amp", "fp32"))
    precision.add_argument("--amp", action="store_const", dest="precision", const="amp")
    args = parser.parse_args()
    amp = args.precision == "amp" or (args.precision is None and args.device == "cuda")
    if amp and args.device != "cuda":
        parser.error("--amp requires CUDA")
    _worker_init(None)
    torch.backends.cudnn.benchmark = False
    net = load_checkpoint(args.checkpoint, args.device)
    result = evaluate_weather(net, args.test_root, args.conditions, batch_size=args.batch_size,
                              workers=args.workers, amp=amp, scoring=args.scoring)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
