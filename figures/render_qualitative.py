"""Rebuild the University qualitative panels with locally obtained images."""
import argparse
import csv
from pathlib import Path
import sys

import cv2
import matplotlib as mpl
import numpy as np

mpl.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))


def read(root, name):
    image = cv2.imdecode(np.fromfile(root / name, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(name)
    return cv2.resize(image[:, :, ::-1], (384, 384), interpolation=cv2.INTER_LINEAR_EXACT)


def recompute(images, weights):
    import torch
    from checkpoints import load_checkpoint
    x = torch.from_numpy(np.stack(images)).float().permute(0, 3, 1, 2) / 255
    x = ((x - x.new_tensor([.485, .456, .406])[None, :, None, None])
         / x.new_tensor([.229, .224, .225])[None, :, None, None])
    heat = []
    with torch.inference_mode():
        for suffix in ("_global", "_mcfa", "_clm", ""):
            net = load_checkpoint(weights / f"university{suffix}.pth")
            maps = torch.cat([net.encoder(pair)[1] for pair in x.split(2)])
            heat.append(torch.nn.functional.normalize(maps, dim=1).mean(1).numpy())
            del net
    return np.stack(heat)


def fig3(root, output, weights):
    with np.load(HERE / "responses.npz", allow_pickle=False) as archive:
        images = [read(root, path) for path in archive["paths"]]
        maps = archive["heat"]
    if weights:
        new = recompute(images, weights)
        print("Max absolute error vs. recorded responses:", np.max(np.abs(maps - new)))
        maps = new
    fig, axes = plt.subplots(4, 5, figsize=(7.5, 6))
    fig.subplots_adjust(wspace=.025, hspace=.025)
    for row, image in enumerate(images):
        for col, label in enumerate(["Input", "Backbone", "MCFA", "CLM", "CMMA"]):
            tile = image
            if col:
                h = maps[col - 1, row]
                norm = (h - h.min()) / max(np.ptp(h), 1e-20)
                scale = (cv2.resize(norm, (384, 384)) * 255).astype(np.uint8)
                color = cv2.applyColorMap(scale, cv2.COLORMAP_JET)[:, :, ::-1]
                tile = cv2.addWeighted(image, .35, color, .65, 0)
            ax = axes[row, col]
            ax.imshow(tile)
            ax.axis("off")
            if row == 0:
                ax.set_title(label)
            if col == 0:
                ax.text(-.04, .5, ("Drone", "Satellite")[row % 2], rotation=90,
                        ha="right", va="center", transform=ax.transAxes)
    fig.savefig(output / "fig3.png", dpi=320, bbox_inches="tight")
    plt.close(fig)


def fig5(root, output):
    groups = {}
    with (HERE / "top5.csv").open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            groups.setdefault((row["direction"], row["query"]), []).append(row)
    fig = plt.figure(figsize=(6, 8.9))
    blocks = fig.subfigures(2, 1)
    for block, direction, title in zip(blocks, ["D2S", "S2D"],
                                       ["Drone → Satellite", "Satellite → Drone"]):
        selected = [(q, entries) for (d, q), entries in groups.items() if d == direction]
        axes = block.subplots(len(selected), 6, squeeze=False)
        block.subplots_adjust(left=.03, right=.97, bottom=.03, top=.89, wspace=.07, hspace=.05)
        block.suptitle(title + " (Top-5)")
        for axs, (query, entries) in zip(axes, selected):
            assert [int(e["rank"]) for e in entries] == list(range(1, 6))
            for col, name in enumerate([query] + [r["candidate"] for r in entries]):
                ax = axs[col]
                ax.imshow(read(root, name))
                ax.set(xticks=[], yticks=[])
                if not col:
                    ax.axis("off")
                    continue
                correct = int(entries[col-1]["correct"])
                for spine in ax.spines.values():
                    spine.set(color="#70ad47" if correct else "#dc3934", linewidth=2)
        axes[0, 0].set_title("Query", fontsize=10)
    fig.savefig(output / "fig5.png", dpi=320, bbox_inches="tight")
    plt.close(fig)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--test-root", type=Path, required=True)
    p.add_argument("--output", type=Path, default=Path("outputs"))
    p.add_argument("--weights-dir", type=Path, help="Recompute Fig. 3 responses on CPU")
    args = p.parse_args()
    args.output.mkdir(exist_ok=True, parents=True)
    mpl.rcParams.update({"font.family": "serif"})
    fig3(args.test_root, args.output, args.weights_dir)
    fig5(args.test_root, args.output)
