# Multi-weather University-1652

[Table IV](results.md#synthetic-weather--table-iv) evaluates one weather-trained CMMA checkpoint in both directions. Only drone images receive synthetic effects. The weather benchmark uses the 701 query sites, with 37,855 drone images and 701 satellite images. The [standard evaluation](evaluation.md) includes 250 additional gallery sites.

## Setup and evaluation

Use a fresh Python 3.10 environment. The requirements select the [imgaug source distribution](https://github.com/aleju/imgaug/blob/0.4.0/setup.py) so it can share headless OpenCV with the base environment. The setuptools version below provides `pkg_resources` for this build. Keep the specified NumPy version for compatibility with imgaug.

```sh
python -m pip install "setuptools<80" wheel
python -m pip install --no-build-isolation -r requirements-weather.txt
python -m unittest discover -s tests -p test_weather.py
python evaluate_weather.py --checkpoint weights/university_weather.pth --test-root DATA/University-1652/test --device cuda --amp
```

The evaluator expects the four original query and gallery folders under the test root. It selects the gallery copies of the query images by location and filename. Keep the filenames and zero-padded location IDs unchanged. The same perturbed drone images serve as D→S queries and S→D candidates. Satellite descriptors are computed once. Each direction takes the best regional matches for its own query regions.

The JSON output reports R@1 and trapezoidal AP in percent for each condition and direction. The reference configuration uses batches of 16, CUDA AMP for the encoder and FP32 for scoring. Use `--device cpu` without `--amp` for FP32 encoding. Loader processes can be added with `--workers`. To compare scoring rules on the same checkpoint and weather draws, repeat the run with `--scoring global`. For a shorter run, select conditions with `--conditions normal fog overexposure`.

## Training

```sh
python train.py --satellite DATA/University-1652/train/satellite --drone DATA/University-1652/train/drone --pretrained pretrained/convnext_base_22k_1k_224.pth --weather --variant full --seed 4 --output outputs/university_weather.pth
```

This run starts from ImageNet weights. Each training batch contains 24 different locations, one satellite and two different drone images per location. After compression and resizing to 384 × 384, each drone view receives one independent weather draw before color jitter. The probability of no effect is 1/19. Each of the other nine conditions has probability 2/19.

The training split gives 37,854 pairs. The scheduler uses 1,578 nominal steps. The location sampler yields 1,577 complete batches and drops six pairs. The weather training path seeds the main and auxiliary data streams independently by batch. The public trainer loads those batches serially. The archived run loaded batches in three workers and supported recovery after gradient overflow. It completed without an overflow. Initialization and floating-point execution can vary across implementations, so retraining can produce different weights. Use the released checkpoint to reproduce the reported evaluation.

## Weather draws and input checks

The layer settings follow the [DAC configuration](https://github.com/SummerpanKing/DAC/blob/5612a79c3928d8a71939e4e761bb352f805cb51b/sample4geo/dataset/university.py#L242-L353) and [MEAN configuration](https://github.com/ISChenawei/MEAN/blob/18e183c17cdfaf73c2c32c914cc99de28ee1c2b1/sample4geo/dataset/university.py#L242-L353). Both repositories include Apache-2.0 license texts. The CMMA implementation uses the installed imgaug and Albumentations libraries and defines its own random stream. Matching the condition names and settings does not imply identical random images across publications.

The evaluation seed is the first four SHA-256 bytes of `CMMA-weather-v1/gallery_drone/<site>/<filename>/<condition>` interpreted as a little-endian integer. Effects are applied to resized RGB bytes before normalization. The seed is independent of the batch size, worker count and dataset root.

The evaluator hashes each resized, perturbed RGB image and then hashes the concatenation of the binary image digests in sorted path order. The archived values below let you check the image inputs independently of model precision.

<details>
<summary>Reference input SHA-256 digests</summary>

| Images | Digest |
| --- | --- |
| Satellite | `bb6eeae49d5ff030801552674cde4923a6c3494184db7efe4866980674e26b11` |
| Drone `normal` | `ddba8c313397562245c519f903ab6a27edc08bf8716921961e4e0679f194a6dd` |
| Drone `fog` | `4229a2d8ae81d7ae41bf905c30257e39d78854db6a6405c9c98ad71ac895e1da` |
| Drone `rain` | `24798aa4f652cfa7a80881b05f9c44f8e72be73d6312a9a67fe037d90a4725de` |
| Drone `snow` | `b817ba889360df95756ae88dd654dd26ca3eebd3e6ec5f800e5fb8817e8282d9` |
| Drone `fog_rain` | `eca610b2cf6e76ca35396c0aa5c865cd46aff6b555e4dfe05592edc53f4fad82` |
| Drone `fog_snow` | `30f734fe5e9c01f3d4256ccd52c54930ee87a1dc9d0949cde700940d5782bfd0` |
| Drone `rain_snow` | `d1abb48c3fe156946815b065d0fee05e50588e8b9303cd90802353b54b34929c` |
| Drone `dark` | `58bba468aada751ad9fc671663429b2b3d4260d65bc22f7fff88bc558f1d6f3f` |
| Drone `overexposure` | `66e73e9fe9bd3e20d536b58b251c71d792d89cb8195e69ecbcdb24c74bc3db79` |
| Drone `wind` | `82059928a96dafa61ca5c5aac17d08a82341209a9975ed8f9ed0b02de0aab264` |

</details>

