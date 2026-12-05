# CMMA

**Complementary Local–Global Matching With Multi-Scale Context Alignment for Cross-View Geo-Localization**

CMMA retrieves matching drone and satellite views with a shared ConvNeXt-Base. During training, MCFA aligns paired feature maps. At retrieval, CLM removes each image’s global direction from its 16 regional descriptors. Each query region chooses its best match in the current candidate. The model averages these similarities and adds the global cosine score. Reversing the query and candidate recomputes the regional matches.

[Trained models](https://github.com/aBiliBill/CMMA/releases) · [Results](docs/results.md) · [Data preparation](docs/data.md) · [Evaluation commands](docs/evaluation.md) · [Weather experiments](docs/weather.md)

## Quick start

Use Python 3.10 and the [PyTorch 2.7.1 and torchvision 0.22.1 builds](https://pytorch.org/get-started/previous-versions/) for your platform. From the repository root, run the CPU example, unit tests and checks on the recorded measurements.

```sh
python -m pip install -r requirements.txt
python example.py
python -m unittest discover -s tests
python results/verify.py
```

To run Table I, obtain [University-1652](docs/data.md), download `university.pth` from Releases and place it in `weights/`. No ImageNet initialization file is needed for evaluation.

```sh
python verify_weights.py
python evaluate.py --checkpoint weights/university.pth --query DATA/University-1652/test/query_drone --gallery DATA/University-1652/test/gallery_satellite --gallery-policy full
python evaluate.py --checkpoint weights/university.pth --query DATA/University-1652/test/query_satellite --gallery DATA/University-1652/test/gallery_drone --gallery-policy full
```

| Table I | Queries | Gallery images | R@1 (%) | AP (%) |
|---|---:|---:|---:|---:|
| Drone → Satellite | 37,855 | 951 | 95.58 | 96.36 |
| Satellite → Drone | 701 | 51,355 | 97.57 | 94.57 |

Standard University evaluation includes all 951 gallery sites. Table IV uses synthetic weather on the 701 target sites. SUES-200 evaluation uses 80 held-out sites per altitude. The [historical results archive](experiment_records/README.md) uses an earlier protocol. Each evaluation reports the actual gallery size. AP follows the trapezoidal convention in [the metric definition](docs/evaluation.md).

## Which checkpoint to use

Download only the assets you need. In the filenames below, `H` stands for 150, 200, 250 or 300.

| Experiment | Checkpoint |
|---|---|
| I, VIII, IX C/D, Figs. 3–5 and Top-500 | `university.pth` |
| II, III · SUES-200 within altitude | `suesH.pth` |
| IV · ten synthetic weather conditions | `university_weather.pth` |
| V, VI · University → SUES and example at site 0027 | `university_transfer.pth` |
| VII · SUES → University, mean over four source models | `suesH_transfer.pth` |
| VIII, IX A/B and Fig. 3 · component controls | `university_global.pth`, `university_mcfa.pth`, `university_clm.pth` |

The [release manifest](checkpoints.json) lists the size and SHA-256 of every download. `verify_weights.py` checks installed assets, and `--require-all` requires all 14. The [run records](results/checkpoints.csv) identify the original checkpoints before export. The released files contain FP32 encoder and context weights and the learned temperature parameter. The unused ImageNet classifier and unused auxiliary components are omitted. The inference path skips MCFA. The loader also accepts the earlier public checkpoint formats.

## Training

Obtain the [ConvNeXt-Base ImageNet-22K → 1K initialization](https://dl.fbaipublicfiles.com/convnext/convnext_base_22k_1k_224.pth) and put it in `pretrained/`. The loader checks its hash. The following command trains the full model on University-1652.

```sh
python train.py --satellite DATA/University-1652/train/satellite --drone DATA/University-1652/train/drone --pretrained pretrained/convnext_base_22k_1k_224.pth --variant full --seed 4 --encoder-chunk 8 --output runs/university.pth
```

The training entry point uses one shuffled pass over drone–satellite pairs, batches of 24 distinct sites, 384 × 384 inputs and AdamW with linear warm-up and cosine decay. The archived runs have 1,577 updates on University and 249 on SUES per altitude. The batch sampler drops incomplete batches. Use `--variant global`, `mcfa`, `clm` or `full`. The last two use an additional drone view for ranking.

For SUES use `DATA/SUES-200/Training/H/satellite` and `DATA/SUES-200/Training/H/drone`, training separately at each height. Standard runs use seed 4 and an encoder chunk of 8. The transfer runs use seed 1 and a chunk of 24. Reduce the chunk size if GPU memory is limited. See the [weather instructions](docs/weather.md) for the separate augmentation pipeline and dependencies. The scripts implement the training recipe. Differences in file order and numerical execution can affect a new training run. Use the released weights for fixed-checkpoint comparisons.

## Figures and retrieval cost

![AP of five scoring rules on University and transfer to SUES](figures/fig4.svg)

Figure 4 uses `university.pth` for **both** panels. Matching residuals region by region before averaging gives higher AP here than pooling them before comparing images. This experiment compares scoring order on stored image features. The [evaluation guide](docs/evaluation.md) covers the five scoring rules, both transfer directions, Top-500 reranking and the pre-encoded GPU timing benchmark.

```sh
python -m pip install matplotlib==3.7.5
python figures/plot_clm_mechanism.py
python figures/render_qualitative.py --test-root DATA/University-1652/test --weights-dir weights
```

The first script plots [the recorded AP values](figures/ap.csv). The second rebuilds the qualitative panels from local images. For Fig. 3 it computes the channel mean of the L2-normalized last feature map at each spatial position, then rescales each map independently for display. These are backbone responses, not building masks. Omit `--weights-dir` to use the archived response maps. Fig. 5 displays the [recorded Top-5 rankings](figures/top5.csv) of eight queries. Green and red frames indicate matching and different site IDs, respectively. The display script replays those rankings. The [0027 case](results/site_0027.json) lists per-region matches and scores.

## Attribution and usage

See [third-party notices](THIRD_PARTY_NOTICES.txt), the [ConvNeXt license](LICENSE-ConvNeXt.txt) and the [project license](LICENSE-project.txt). Obtain dataset images and pretrained initialization files from their original providers. Follow each dataset’s terms, including the [SUES-200 academic research conditions](https://github.com/Reza-Zhu/SUES-200-Benchmark), when using or redistributing data and weights.
