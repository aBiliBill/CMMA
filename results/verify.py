"""Recompute the public summary statistics without loading weights or images."""

import csv
import gzip
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np


HERE = Path(__file__).resolve().parent
DIRECTIONS = ("D2S", "S2D")
FIELDS = ("d2s_r1", "d2s_ap", "s2d_r1", "s2d_ap", "mean_ap")
COUNTS = {"university_full": (37855, 701), "university_weather": (37855, 701),
          "sues": (4000, 80)}


def rows(name):
    opener = gzip.open if name.endswith(".gz") else open
    with opener(HERE / name, "rt", encoding="utf-8", newline="") as file:
        yield from csv.DictReader(file)


def check(condition, context):
    if not condition:
        raise ValueError(context)


def close(actual, expected, context):
    check(math.isclose(actual, float(expected), abs_tol=1e-7, rel_tol=0), context)


def main():
    models = {r["checkpoint"]: r for r in rows("checkpoints.csv")}
    counts = Counter()
    for row in rows("training_steps.csv.gz"):
        name = row["checkpoint"]
        counts[name] += 1
        check(int(row["step"]) == counts[name], name)
        for field in ("lr", "total_loss", "rank_loss"):
            check(math.isfinite(float(row[field])), name)
    check(counts == {name: int(r["updates"]) for name, r in models.items()}, counts)
    check(len(models) == 14 and sum(counts.values()) == 11454, "Training record count")

    metrics = {r["row_id"]: r for r in rows("metrics.csv")}
    check(len(metrics) == 103, "Metric record count")
    for name, row in metrics.items():
        check(row["checkpoint"] in models or name == "sues_to_uni_mean", name)
        for field in FIELDS:
            row[field] = float(row[field])
            check(0 <= row[field] <= 100, name)
        close((row["d2s_ap"] + row["s2d_ap"]) / 2, row["mean_ap"], name)
        components = row["mean_of"].split()
        if components:
            for field in FIELDS:
                close(np.mean([float(metrics[r][field]) for r in components]), row[field], name)

    total = 0
    with np.load(HERE / "per_query.npz", allow_pickle=False) as data:
        check(len(data.files) == 72, "Per-query record groups")
        for key in data.files:
            name, direction = key.split("__")
            row = metrics[name]
            num = COUNTS[row["evaluation"]][DIRECTIONS.index(direction)]
            a = data[key]
            check(a.shape == (num, 2), key)
            check(np.isin(a[:, 0], (0, 1)).all(), key)
            check(((0 <= a[:, 1]) & (a[:, 1] <= 1 + 1e-12)).all(), key)
            for i, field in enumerate(("r1", "ap")):
                close(100 * a[:, i].mean(), row[direction.lower() + "_" + field], key)
            total += num
    check(total == 1112208, "Per-query record count")

    case = json.loads((HERE / "site_0027.json").read_text(encoding="utf-8"))
    positive, negative = case["correct"], case["strongest_global_distractor"]
    for candidate in (positive, negative):
        check(len(candidate["region_best_similarity"]) == 16, "Region count")
        close(np.mean(candidate["region_best_similarity"]), candidate["local_score"], "Local score")
        close(candidate["local_score"] + candidate["global_score"], candidate["joint_score"], "Joint score")
    wins = np.greater(positive["region_best_similarity"], negative["region_best_similarity"]).sum()
    check(wins == 11 and (positive["global_rank"], positive["joint_rank"]) == (3, 1), "Site 0027")

    times = defaultdict(list)
    for row in rows("latency.csv"):
        name = row["row_id"]
        check(name in metrics and row["direction"] in DIRECTIONS, name)
        times[name, row["direction"]].append(float(row["ms"]))
    check(len(times) == 16 and all(len(x) == 48 for x in times.values()), "Timing trials")
    for key, expected in [(("cmma_uni_all_residual_maxsim", "D2S"), 0.77),
                          (("cmma_uni_all_residual_maxsim", "S2D"), 17.14),
                          (("top500", "S2D"), 1.62)]:
        close(round(np.median(times[key]), 2), expected, key)
    print(f"Verified {len(models)} runs, {sum(counts.values()):,} steps and {total:,} query records.")
    print(f"Checked {len(metrics)} metric rows, the site 0027 example and timing summaries.")


if __name__ == "__main__":
    main()
