"""CMMA's drone-only weather recipes and reproducible random streams.

Parameter sources and evaluation scope are documented in docs/weather.md.
"""
from functools import lru_cache
import hashlib
import random

import albumentations as A
import numpy as np


CONDITIONS = ("normal", "fog", "rain", "snow", "fog_rain", "fog_snow",
              "rain_snow", "dark", "overexposure", "wind")

# The order of successive cloud, raindrop and snowflake layers matters.
_LAYERS = {
    "fog": ("cloud",),
    "rain": ("r_small", "r_small", "r_large", "r_large", "r_all"),
    "snow": ("s_small", "s_small", "s_large", "s_large", "s_all"),
    "fog_rain": ("cloud", "r_all", "r_all"),
    "fog_snow": ("cloud", "s_all", "s_all"),
    "rain_snow": ("s_small", "r_small", "r_large", "r_all", "s_large"),
}


def evaluation_seed(relative_path, condition):
    """Use a POSIX path starting at gallery_drone/<site>/ even for D2S."""
    path = str(relative_path).replace("\\", "/")
    key = f"CMMA-weather-v1/{path}/{condition}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:4], "little")


def main_batch_seed(seed, step):
    key = f"mcas-main-batch-v1:{seed}:{step}"
    return int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], "little") % (2**63 - 1)


@lru_cache(maxsize=None)
def _layer(kind):
    try:
        from imgaug import augmenters as aug
    except ImportError as exc:
        raise ImportError("Weather layers require imgaug. See docs/weather.md.") from exc
    # Constructor seeds are overwritten by seed_ before every application.
    if kind == "cloud":
        return aug.CloudLayer(225, -2, 2, 1.0, 0.9, 10, -2, 0.9, 0.5, seed=1)
    event, scale = kind.split("_")
    if event == "r":
        sizes = {"small": (.05, .10), "large": (.10, .20), "all": (.05, .20)}
        return aug.Rain(drop_size=sizes[scale], speed=(.04, .06), seed=1)
    sizes = {"small": (.5, .8), "large": (.6, .9), "all": (.5, .9)}
    return aug.Snowflakes(flake_size=sizes[scale], speed=(.007, .03), seed=1)


@lru_cache(maxsize=None)
def _appearance(condition):
    if condition == "wind":
        return A.Compose([A.MotionBlur(blur_limit=15, p=1)])
    if condition == "overexposure":
        return A.Compose([A.RandomBrightnessContrast(brightness_limit=(0, .3),
                                                     contrast_limit=(1.3, 1.6), p=1)])
    noise = A.OneOf([A.GaussianBlur(blur_limit=(9, 11), p=.5),
                     A.MultiplicativeNoise(multiplier=[.5, 1.5], per_channel=True, p=.5)], p=.5)
    return A.Compose([noise, A.RandomBrightnessContrast(brightness_limit=(-.3, -.15),
                                                         contrast_limit=(.2, .2), p=1)])


def perturb(image, condition, seed):
    """Transform a resized uint8 RGB image. Parallelize by process, not thread."""
    if condition not in CONDITIONS:
        raise ValueError(f"Unknown weather condition: {condition}")
    if condition == "normal":
        return image
    if condition in _LAYERS:
        draws = random.Random(int(seed))
        # Lazy initialization of imgaug's RNG can otherwise consume the
        # first NumPy draw that should select the next pair's flip.
        previous_numpy = np.random.get_state()
        try:
            for kind in _LAYERS[condition]:
                layer = _layer(kind)
                layer.seed_(draws.getrandbits(31))
                image = layer(image=image)
        finally:
            np.random.set_state(previous_numpy)
        return image

    # Albumentations 1.3.1 uses the process-local Python random state.
    transform = _appearance(condition)
    previous = random.getstate()
    try:
        random.seed(int(seed))
        return transform(image=image)["image"]
    finally:
        random.setstate(previous)


class DroneEffect(A.ImageOnlyTransform):
    def __init__(self, condition):
        # A.OneOf interprets child probabilities as relative weights.
        super().__init__(p=.5 if condition == "normal" else 1.)
        self.condition = condition

    def apply(self, img, **params):
        return perturb(img, self.condition, random.getrandbits(32))

    def get_transform_init_args_names(self):
        return ("condition",)


def training_effect():
    _layer("cloud")  # Fail on missing optional dependencies before training.
    return A.OneOf([DroneEffect(c) for c in CONDITIONS], p=1.)
