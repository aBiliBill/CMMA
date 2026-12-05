# Retrieval evaluation

Run these commands from the repository root. The examples keep trained checkpoints in `weights/` and datasets in `DATA/`. Each query or gallery directory contains one subdirectory per numeric location ID, with image files directly inside. Matching IDs across the two views define positives.

## Gallery and metrics

Choose the policy for the **target** dataset. The same setting applies to both directions in a transfer run.

| `--gallery-policy` | Eligible gallery images |
| --- | --- |
| `full` (default) | All images with nonnegative location IDs, including distractor sites |
| `query-locations` | All images at any location represented in the entire query set for that direction |

Negative IDs are excluded under both policies. A query with a negative ID or no positive image raises an error. The JSON output includes query, physical gallery and effective gallery counts in images and locations. Physical image counts include negative IDs. Location counts exclude them.

- University-1652 has 701 query sites. Its complete galleries contain 951 satellite images and 51,355 drone images across 951 sites. Use `full` to retain the 250 distractor sites. Use `query-locations` to reproduce the 701-site setting.
- SUES-200 has 80 test sites per height. Some distributions include all 200 sites in a gallery. Use `query-locations` for the 80-site evaluation and check `effective_gallery_locations`. When the gallery already contains only the test sites, both policies give the same ranking.

`R@1` is the percentage of queries whose first match is positive. `AP` is the mean per-query trapezoidal average precision in percent. For each positive rank, the scorer averages precision immediately before and at that rank, with initial precision 1. It averages these contributions over all positives, then over all queries.

The CLI defaults to CUDA AMP for encoding when CUDA is available and FP32 on CPU. To set this explicitly, use `--device cuda --precision amp` or `--device cpu --precision fp32`. Scores use FP32 with TF32 disabled. `--batch-size` controls encoder batches and `--workers` controls image loader processes. The JSON records the precision, scoring rule, gallery policy and shortlist size.

## Within-dataset retrieval

Run each direction separately. Drone-to-satellite uses the drone queries and satellite gallery. Satellite-to-drone uses the satellite queries and drone gallery, with the local correspondence recomputed in the reverse direction.

```sh
python evaluate.py --checkpoint weights/university.pth --query DATA/University-1652/test/query_drone --gallery DATA/University-1652/test/gallery_satellite --gallery-policy full
python evaluate.py --checkpoint weights/university.pth --query DATA/University-1652/test/query_satellite --gallery DATA/University-1652/test/gallery_drone --gallery-policy full
```

For SUES-200, select the checkpoint and both directories for the same height. Repeat with 200, 250 and 300 in place of 150.

```sh
python evaluate.py --checkpoint weights/sues150.pth --query DATA/SUES-200/Testing/150/query_drone --gallery DATA/SUES-200/Testing/150/gallery_satellite --gallery-policy query-locations
python evaluate.py --checkpoint weights/sues150.pth --query DATA/SUES-200/Testing/150/query_satellite --gallery DATA/SUES-200/Testing/150/gallery_drone --gallery-policy query-locations
```

## Fixed-checkpoint scoring

Change only `--scoring` to compare readouts on the same weights, images and gallery policy. The global score is the dot product of the normalized global vectors. Each local rule adds the indicated score with coefficient one.

| `--scoring` | Regional features | Local score |
| --- | --- | --- |
| `global` | None | None |
| `raw-pooled` | Normalized raw regions | Dot product of the normalized regional means |
| `residual-pooled` | Normalized residuals | Dot product of the normalized residual means |
| `raw-maxsim` | Normalized raw regions | Mean of the best gallery-region score for each query region |
| `residual-maxsim` (default) | Normalized residuals | Mean of the best gallery-region score for each query region |

Raw regions come from 4 × 4 adaptive average pooling of the backbone map and the encoder's trained LayerNorm. Each residual removes the projection of that region onto its own image's global direction, then normalizes the remainder. Pooled rules average the 16 vectors within each image before comparing images. MaxSim keeps all 16 vectors until the candidate is known. Different query regions can select the same gallery region.

For the component ablation, pair `university_global.pth` and `university_mcfa.pth` with `--scoring global`. Pair `university_clm.pth` and `university.pth` with `--scoring residual-maxsim`. The checkpoint and scoring rule are independent choices.

**Figure 4 uses `university.pth` in both panels.** For the first panel, run both University commands above for each scoring rule. For the transfer panel, run the following command once per rule and average AP across heights and directions with equal weights.

```sh
python evaluate_transfer.py university-to-sues --checkpoint weights/university.pth --sues-test DATA/SUES-200/Testing --gallery-policy query-locations --scoring raw-maxsim
```

## Global shortlist

Omit `--top-k` for exhaustive scoring. With a local rule and `--top-k 500`, each query ranks all eligible candidates globally. Only the first 500 receive local scores. Their joint scores reorder the prefix, and the rest of the global ranking follows unchanged. AP includes positives in the tail. Exact ties within the prefix keep their global order. If K reaches the eligible gallery size, the evaluator uses exhaustive joint scoring.

```sh
python evaluate.py --checkpoint weights/university.pth --query DATA/University-1652/test/query_satellite --gallery DATA/University-1652/test/gallery_drone --gallery-policy full --top-k 500
```

## Single-query timing

```sh
python benchmark.py --checkpoint weights/university.pth --university-test DATA/University-1652/test
```

This CUDA benchmark times exhaustive scoring against 951 satellite images and both exhaustive and top-500 scoring against 51,355 drone images. The larger FP32 gallery needs about 3.33 GiB of GPU memory for descriptors alone. All descriptors reside on the GPU before timing starts.

Each direction uses five warm-up queries and 48 timed queries sampled without replacement. The S→D modes share queries and run in shuffled order. Wall-clock timing synchronizes CUDA before and after each ranking. It includes global similarity, candidate selection, local matching and sorting the complete list. It excludes image decoding, encoding and host-to-device transfer. The output includes individual times, medians, the GPU model and sampled query indices. For accuracy over all queries, use `evaluate.py`.

## Transfer

Tables V and VI use one frozen University checkpoint at all four SUES-200 heights. The output lists both directions for each target height.

```sh
python evaluate_transfer.py university-to-sues --checkpoint weights/university_transfer.pth --sues-test DATA/SUES-200/Testing --gallery-policy query-locations
```

For Table VII, each SUES checkpoint is evaluated independently on the complete University gallery. The output gives both directions for each source height and averages each unrounded metric over the four models. No weights or scores are averaged across models.

```sh
python evaluate_transfer.py sues-to-university --checkpoint-150 weights/sues150_transfer.pth --checkpoint-200 weights/sues200_transfer.pth --checkpoint-250 weights/sues250_transfer.pth --checkpoint-300 weights/sues300_transfer.pth --university-test DATA/University-1652/test --gallery-policy full
```
