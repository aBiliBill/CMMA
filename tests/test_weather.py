import importlib.util
from pathlib import Path
import random
import tempfile
import unittest

import cv2
import numpy as np
import torch
from torch import nn

from data import get_transforms
from evaluate_weather import evaluate_weather, paired_scores
from retrieval import directed_scores
from weather import CONDITIONS, evaluation_seed, main_batch_seed, perturb


HAS_IMGAUG = importlib.util.find_spec("imgaug") is not None


class TinyEncoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(3)

    def forward(self, x):
        fmap = x[:, :, ::32, ::32]
        return self.norm(fmap.mean((2, 3))), fmap


class WeatherTests(unittest.TestCase):
    def test_seed_contract(self):
        key = "gallery_drone/0027/image-09.jpeg"
        self.assertEqual(evaluation_seed(key, "fog"), 1642644946)
        self.assertEqual(evaluation_seed(key.replace("/", "\\"), "wind"), 2650624619)
        self.assertEqual(main_batch_seed(4, 0), 3678906643582790079)
        self.assertNotEqual(main_batch_seed(4, 0), main_batch_seed(4, 1))

    @unittest.skipUnless(HAS_IMGAUG, "Install optional weather requirements")
    def test_effects_and_streams(self):
        x = np.random.RandomState(13).randint(0, 256, size=(96, 96, 3), dtype=np.uint8)
        val, sat, drone = get_transforms((96, 96), weather=True)
        effect = drone.transforms[2]
        self.assertEqual(tuple(e.condition for e in effect.transforms), CONDITIONS)
        np.testing.assert_allclose(effect.transforms_ps, [1/19] + [2/19] * 9)
        self.assertNotIn(effect, sat.transforms)
        self.assertNotIn(effect, val.transforms)
        python_state, numpy_state = random.getstate(), np.random.get_state()
        samples = {k: perturb(x, k, 37) for k in CONDITIONS}
        np.testing.assert_array_equal(x, samples["normal"])
        for k in reversed(CONDITIONS):
            self.assertEqual(x.shape, samples[k].shape)
            self.assertEqual(x.dtype, samples[k].dtype)
            np.testing.assert_array_equal(samples[k], perturb(x, k, 37))
        self.assertEqual(python_state, random.getstate())
        np.testing.assert_equal(numpy_state, np.random.get_state())

    def test_reverse_region_reduction(self):
        rng = torch.Generator().manual_seed(15)
        def descriptors(n):
            return torch.rand(n, 3, generator=rng), torch.rand(n, 4, 3, generator=rng)
        d, s = descriptors(2), descriptors(3)
        forward, reverse = paired_scores(d, s)
        torch.testing.assert_close(forward, directed_scores(*d, *s))
        torch.testing.assert_close(reverse, directed_scores(*s, *d).T)
        self.assertFalse(torch.allclose(forward, reverse))
        forward, reverse = paired_scores(d, s, scoring="global")
        torch.testing.assert_close(forward, d[0] @ s[0].T)
        torch.testing.assert_close(forward, reverse)

    def test_paired_evaluation(self):
        net = nn.Module()
        net.encoder = TinyEncoder()
        x = np.random.RandomState(13).randint(0, 256, size=(40, 40, 3), dtype=np.uint8)
        jpeg = cv2.imencode(".jpg", x)[1].tobytes()
        with tempfile.TemporaryDirectory() as tmp:
            for role in ("query", "gallery"):
                for view in ("drone", "satellite"):
                    for site in (["0001", "0002"] if role == "gallery" else ["0001"]):
                        folder = Path(tmp) / (role + "_" + view) / site
                        folder.mkdir(parents=True)
                        (folder / "a.jpg").write_bytes(jpeg)
            with self.assertRaises(ValueError):
                evaluate_weather(net, tmp, ("normal",))
            result = evaluate_weather(net, tmp, ("normal", "dark"), allow_subset=True)
        self.assertEqual(result["drone_images"], 1)
        self.assertEqual(result["satellite_images"], 1)
        normal, dark = (result["conditions"][k] for k in ("normal", "dark"))
        self.assertEqual(normal["drone_rgb_digest"], result["satellite_rgb_digest"])
        self.assertNotEqual(dark["drone_rgb_digest"], result["satellite_rgb_digest"])
        self.assertEqual(normal["D2S"], {"R@1": 100., "AP": 100.})
        self.assertEqual(normal["S2D"], normal["D2S"])


if __name__ == "__main__":
    unittest.main()
