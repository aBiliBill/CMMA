import csv
import json
from pathlib import Path
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def rows(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


class ReleaseRecords(unittest.TestCase):
    def test_checkpoint_mapping(self):
        manifest = json.loads((ROOT / "checkpoints.json").read_bytes())
        runs = {r["checkpoint"]: r for r in rows("results/checkpoints.csv")}
        self.assertEqual(len(manifest), 14)
        self.assertEqual(set(runs), {m["asset"] for m in manifest})
        for model in manifest:
            run = runs[model["asset"]]
            self.assertEqual(model["original_sha256"], run["source_checkpoint_sha256"])
            self.assertEqual(model["updates"], int(run["updates"]))
            self.assertEqual(model["seed"], int(run["seed"]))

    def test_scoring_figure(self):
        records = {r["row_id"]: r for r in rows("results/metrics.csv")}
        names = {"University": "cmma_uni_all_", "Transfer": "cmma_sues_mean_"}
        bars = rows("figures/ap.csv")
        self.assertEqual(len(bars), 10)
        for row in bars:
            result = records[names[row["dataset"]] + row["variant"]]
            for name in ("D2S_AP", "S2D_AP", "mean_AP"):
                self.assertAlmostEqual(float(row[name]), float(result[name.lower()]), places=8)

    def test_qualitative_panels(self):
        with np.load(ROOT / "figures/responses.npz", allow_pickle=False) as archive:
            self.assertEqual(archive["heat"].shape, (4, 4, 12, 12))
            self.assertTrue(np.isfinite(archive["heat"]).all())
        groups = {}
        for row in rows("figures/top5.csv"):
            match = Path(row["query"]).parent.name == Path(row["candidate"]).parent.name
            self.assertEqual(int(row["correct"]), int(match))
            groups.setdefault(row["query"], []).append((int(row["rank"]), float(row["score"])))
        self.assertEqual(len(groups), 8)
        for entries in groups.values():
            self.assertEqual([r for r, _ in entries], list(range(1, 6)))
            self.assertEqual(entries, sorted(entries, key=lambda pair: -pair[1]))
