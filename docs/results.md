# CMMA results

The tables below report CMMA measurements from the manuscript. [metrics.csv](../results/metrics.csv) contains the unrounded values, scoring rules, checkpoint names and component rows for every average. Each pair of values below is **R@1 / AP (%)** unless labeled otherwise. D→S denotes drone-to-satellite retrieval and S→D denotes satellite-to-drone retrieval.

## Evaluation sets

| Evaluation in the CSV | D→S queries / candidates | S→D queries / candidates |
|---|---:|---:|
| `university_full` | 37,855 / 951 | 701 / 51,355 |
| `university_weather` | 37,855 / 701 | 701 / 37,855 |
| `sues` at each altitude | 4,000 / 80 | 80 / 4,000 |

University-1652 has 701 target sites and 250 additional gallery sites. All 951 sites enter the standard evaluation. The synthetic weather evaluation uses only the 701 target sites. SUES-200 uses the 80 held-out sites at each altitude. Transfer evaluations use the source weights directly, without target-domain fine-tuning.

R@1 is the fraction of queries whose top-ranked candidate has the correct site label. AP uses trapezoidal integration of precision and recall at the positive ranks, averaged over queries. Bidirectional AP gives each direction equal weight. Altitude means give each altitude equal weight. Differences are computed before rounding.

## University-1652 and component ablations · Tables I, VIII and IX

| Paper row | Checkpoint | Score | D→S | S→D |
|---|---|---|---:|---:|
| VIII, backbone | `university_global.pth` | Global | 92.87 / 94.03 | 94.15 / 90.87 |
| VIII, MCFA · IX A | `university_mcfa.pth` | Global | 93.76 / 94.81 | 96.29 / 92.40 |
| VIII, CLM | `university_clm.pth` | Joint | 94.80 / 95.67 | 96.58 / 93.91 |
| IX B | `university_mcfa.pth` | Joint | 94.74 / 95.66 | 96.86 / 93.88 |
| IX C | `university.pth` | Global | 93.36 / 94.50 | 95.01 / 92.11 |
| I · VIII, CMMA · IX D | `university.pth` | Joint | **95.58 / 96.36** | **97.57 / 94.57** |

Joint scoring adds the directional local residual score to global cosine similarity. A/B and C/D each switch the scoring rule on a single checkpoint. C/D also use ranking supervision with an extra drone view per site during training.

## SUES-200 and transfer · Tables II, III, V, VI and VII

Each altitude uses a dedicated SUES checkpoint for within-dataset retrieval. The single University checkpoint `university_transfer.pth` is evaluated at all four target altitudes in Tables V and VI.

| Height | II, SUES D→S | III, SUES S→D | V, University→SUES D→S | VI, University→SUES S→D |
|---|---:|---:|---:|---:|
| 150 m | 98.12 / 98.53 | 100.00 / 97.32 | 84.03 / 86.45 | 96.25 / 87.36 |
| 200 m | 99.48 / 99.59 | 100.00 / 98.38 | 91.13 / 92.62 | 97.50 / 93.35 |
| 250 m | 99.35 / 99.50 | 100.00 / 99.54 | 95.28 / 96.05 | 98.75 / 95.52 |
| 300 m | 99.95 / 99.96 | 100.00 / 99.67 | 96.78 / 97.29 | 100.00 / 97.00 |

The displayed values follow the manuscript. For D→S, the 150 m within-dataset hit rate of 98.125% appears as 98.12%, while the 200 m transfer rate of 91.125% appears as 91.13%.

Table VII averages four independently evaluated models trained on SUES-200. The transfer runs have separate checkpoints from the within-dataset runs.

| Height | II/III checkpoint | VII checkpoint | VII D→S | VII S→D |
|---|---|---|---:|---:|
| 150 m | `sues150.pth` | `sues150_transfer.pth` | 65.88 / 69.54 | 91.30 / 67.43 |
| 200 m | `sues200.pth` | `sues200_transfer.pth` | 73.39 / 76.61 | 93.30 / 73.41 |
| 250 m | `sues250.pth` | `sues250_transfer.pth` | 75.25 / 78.30 | 94.29 / 75.86 |
| 300 m | `sues300.pth` | `sues300_transfer.pth` | 80.26 / 82.92 | 93.15 / 77.80 |
| Mean | | | **73.70 / 76.84** | **93.01 / 73.63** |

## Synthetic weather · Table IV

All ten conditions use `university_weather.pth`. Weather augmentation affects only drone images, which serve as queries in D→S and gallery candidates in S→D.

| Condition | D→S | S→D |
|---|---:|---:|
| Normal | 94.77 / 95.69 | 98.00 / 94.49 |
| Fog | 94.49 / 95.47 | 97.72 / 94.18 |
| Rain | 93.64 / 94.74 | 97.00 / 93.53 |
| Snow | 93.46 / 94.60 | 97.29 / 93.17 |
| Fog + rain | 93.69 / 94.79 | 97.43 / 93.30 |
| Fog + snow | 93.03 / 94.25 | 97.15 / 92.58 |
| Rain + snow | 93.22 / 94.38 | 97.15 / 93.01 |
| Dark | 94.07 / 95.10 | 97.29 / 93.64 |
| Overexposure | 86.21 / 88.43 | 95.29 / 85.76 |
| Wind | 93.97 / 95.00 | 97.00 / 93.42 |
| Nine-perturbation mean | **92.87 / 94.09** | **97.04 / 92.51** |

The CSV includes global-only scores from the same weather checkpoint. Adding CLM improves AP by 1.92 / 2.41 points (D→S / S→D) on clean images and by 4.86 / 5.97 points under overexposure.

## Frozen scoring rules · Figure 4

Both panels use `university.pth` from Table I. Tables V and VI use a separate checkpoint from the same training protocol. All local scores below are added to the same global score. Early pooling averages 16 unit regional vectors within each image, normalizes the mean and computes cosine similarity. MaxSim finds the best candidate region for each query region and averages the 16 similarities.

| Score | University D→S AP | S→D AP | Mean AP | Transfer D→S AP | S→D AP | Mean AP |
|---|---:|---:|---:|---:|---:|---:|
| Global | 94.50 | 92.11 | 93.30 | 89.61 | 87.10 | 88.35 |
| Raw, early pooling | 94.67 | 92.17 | 93.42 | 89.44 | 87.33 | 88.38 |
| Residual, early pooling | 93.31 | 87.99 | 90.65 | 89.21 | 80.86 | 85.03 |
| Raw, MaxSim | 95.89 | 93.76 | 94.83 | 92.11 | 90.13 | 91.12 |
| Residual, MaxSim (CLM) | 96.36 | 94.57 | **95.47** | 93.80 | 91.67 | **92.74** |

For residuals, MaxSim improves mean AP over early pooling by 4.82 points on University and 7.70 points on transfer. Under MaxSim, removing the global component adds 0.64 and 1.61 points. With `university_mcfa.pth`, trained without ranking supervision, the corresponding gains are 0.98 / 1.65 and 0.21 / 0.62 points.

The [site 0027 example](../results/site_0027.json) uses `university_transfer.pth` on the full University gallery. The correct site scores higher than site 0046 in 11 of 16 regions and moves from third to first. The JSON lists the 16 best-match scores and zero-based candidate region indices for each site.

## Shortlist and timing

The shortlist uses the first 500 candidates ranked by global similarity. CLM reranks these candidates, then appends the rest in their original order. On the 51,355-image S→D gallery, median time falls from 17.14 to 1.62 ms/query. R@1 stays at 97.57% and AP changes from 94.57% to 94.47%. Scoring all 951 D→S candidates takes 0.77 ms/query.

[Timing trials](../results/latency.csv) cover 48 single queries per direction after five warm-ups on an RTX 4060 Laptop GPU. FP32 descriptors reside in GPU memory. Timings include scoring and ranking, excluding image decoding, encoding and data transfer. Accuracy uses all queries. Sixteen local descriptors add 64 KiB per image in FP32 or 32 KiB in FP16. Each locally scored candidate requires 256 regional dot products of dimension 1,024.

## Inspect and verify the records

Run from the repository root with Python and NumPy installed.

```sh
python results/verify.py
```

This verifies statistics from saved records without running inference.

- [checkpoints.csv](../results/checkpoints.csv) links each checkpoint filename to its original run, configuration and hashes. `source_checkpoint_sha256` identifies the training artifact before any export or repackaging.
- [training_steps.csv.gz](../results/training_steps.csv.gz) retains every recorded step of the 14 runs. The weather logger recorded the ranking and total losses separately and left the main loss and ranking weight unspecified. These two fields are blank for that run.
- [metrics.csv](../results/metrics.csv) has one row per evaluation or aggregate. `paper` maps results to the manuscript. `mean_of` lists component row IDs. The Table VII mean spans four checkpoints.
- [per_query.npz](../results/per_query.npz) stores 1,112,208 measurements for 36 bidirectional evaluations. Each array is named `<row_id>__D2S` or `<row_id>__S2D`. Columns are the top-one hit indicator and trapezoidal AP on a 0–1 scale, in the original evaluation order. The archive covers Tables I–VII, the backbone and CLM-only ablations, and global scoring with the full and weather checkpoints. The remaining scoring controls and shortlist accuracies are released as summary measurements.

The [historical archive](../experiment_records/README.md) documents an earlier University gallery protocol.
