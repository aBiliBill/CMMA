"""Small CPU tests of ranking, descriptors and gallery policies."""
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from benchmark import rank_one
from evaluate import encode_batch, evaluate, evaluate_features
from evaluate_transfer import HEIGHTS, build_parser, evaluate_both, mean_metrics
from metrics import gallery_valid_mask, metric_from_score_row
from retrieval import SCORING, directed_scores, rank_queries


class TinyEncoder(nn.Module):
    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        return self.norm(x.mean((2, 3))), x


def small_model(channels=3):
    net = nn.Module()
    net.encoder = TinyEncoder(channels)
    return net.eval()


class EvaluationTests(unittest.TestCase):
    def test_gallery_policy(self):
        query = (torch.eye(2), None, [1, 2])
        gallery = (torch.tensor([[.9, .0], [.0, .9], [1., .0], [1., 1.]]),
                   None, [1, 2, 3, -1])
        full = evaluate_features(query, gallery, scoring='global')
        self.assertEqual(full['R@1'], 50)
        self.assertEqual(full['AP'], 62.5)
        self.assertEqual(full['physical_gallery_images'], 4)
        self.assertEqual(full['effective_gallery_locations'], 3)
        filtered = evaluate_features(query, gallery, scoring='global',
                                     gallery_policy='query-locations')
        self.assertEqual(filtered['R@1'], 100)
        self.assertEqual(filtered['effective_gallery_images'], 2)
        self.assertEqual(filtered['excluded_gallery_images'], 2)
        for q in ([-1], [], [3]):
            with self.assertRaises(ValueError):
                gallery_valid_mask(q, [1, 2])

    def test_multi_positive_ap(self):
        labels = [1, -1, 2, 1]
        mask = gallery_valid_mask([1], labels)
        m = metric_from_score_row([.8, 1., .7, .5], 1, labels, mask)
        self.assertEqual(m['positive_ranks'], [1, 3])
        self.assertAlmostEqual(m['AP_trapezoid'], (1 + (.5 + 2/3) / 2) / 2)
        self.assertAlmostEqual(m['AP_standard'], (1 + 2/3) / 2)

    def test_shortlist_keeps_global_tail_and_all_positives(self):
        q = torch.tensor([[1.]])
        g = torch.tensor([[.9], [.8], [.7], [.6], [1.]])
        t = torch.tensor([[-.5], [.1], [-.7], [.8], [.9]])
        labels = [0, 1, 0, 1, -1]
        mask = gallery_valid_mask([1], labels)
        for rule in ('raw-pooled', 'raw-maxsim'):
            qt, gt = (q, t) if rule.endswith('-pooled') else (q[:, None], t[:, None])
            for k, expected in ((2, [1, 0, 2, 3]), (None, [3, 1, 0, 2]),
                                (8, [3, 1, 0, 2]), (1, [0, 1, 2, 3])):
                order = next(rank_queries(q, qt, g, gt, mask, scoring=rule, top_k=k))
                self.assertEqual(order.tolist(), expected)
            result = evaluate_features((q, qt, [1]), (g, gt, labels), scoring=rule, top_k=2)
            self.assertAlmostEqual(result['AP'], 100 * (1 + (1/3 + 2/4) / 2) / 2)
        with self.assertRaises(ValueError):
            next(rank_queries(q, q, g, t, mask, top_k=0))

    def test_shortlist_ties_keep_global_order(self):
        q = torch.tensor([[1.]])
        g = torch.tensor([[.5], [1.], [0.]])
        order = next(rank_queries(q, q, g, -g, np.ones(3, dtype=bool),
                                  scoring='raw-pooled', top_k=2))
        self.assertEqual(order.tolist(), [1, 0, 2])

    def test_scoring_across_block_boundaries(self):
        rng = torch.Generator().manual_seed(22)
        q, g = torch.randn(33, 5, generator=rng), torch.randn(517, 5, generator=rng)
        qt, gt = torch.randn(33, 2, 5, generator=rng), torch.randn(517, 2, 5, generator=rng)
        mask = np.ones(len(g), dtype=bool)
        for k in (None, 513):
            orders = list(rank_queries(q, qt, g, gt, mask, top_k=k))
            self.assertEqual(len(orders), len(q))
            for i in (0, 32):
                global_row = g @ q[i]
                local_row = torch.einsum('tc,gsc->gts', qt[i], gt).amax(-1).mean(-1)
                joint = (global_row + local_row).numpy()
                ref = np.argsort(global_row.numpy())[::-1].copy()
                ref[:k] = ref[:k][np.argsort(-joint[ref[:k]], kind='stable')]
                np.testing.assert_array_equal(orders[i], ref)

    def test_reverse_direction_is_recomputed(self):
        q = torch.eye(2)[None]
        g = torch.tensor([[[1., 0.], [1., 0.]]])
        glob = torch.tensor([[1., 0.]])
        self.assertEqual(directed_scores(glob, q, glob, g).item(), 1.5)
        self.assertEqual(directed_scores(glob, g, glob, q).item(), 2.)

    def test_benchmark_ranking_matches_evaluator(self):
        q = torch.ones(1, 1)
        gg = torch.arange(1033, dtype=torch.float32)[:, None]
        qt = torch.ones(1, 16, 1)
        gt = (-2 * gg)[:, None, :].expand(-1, 16, -1)
        mask = np.ones(len(gg), dtype=bool)
        for k in (None, 500):
            order = rank_one(q[0], qt[0], gg, gt, k)
            ref = next(rank_queries(q, qt, gg, gt, mask, top_k=k))
            np.testing.assert_array_equal(order.numpy(), ref)

    def test_descriptors_share_global_and_pool_after_projection(self):
        net = small_model(7)
        x = torch.randn(2, 7, 8, 8, generator=torch.Generator().manual_seed(42))
        desc = {rule: encode_batch(net, x, scoring=rule) for rule in SCORING}
        g, empty = desc['global']
        self.assertIsNone(empty)
        for glob, _ in desc.values():
            torch.testing.assert_close(glob, g)
        raw = desc['raw-maxsim'][1]
        residual = desc['residual-maxsim'][1]
        self.assertEqual(tuple(raw.shape), (2, 16, 7))
        expected = F.normalize(raw - (raw * g[:, None]).sum(-1, keepdim=True)
                               * g[:, None], dim=-1)
        torch.testing.assert_close(residual, expected, atol=2e-5, rtol=1e-5)
        for name, local in (('raw', raw), ('residual', residual)):
            torch.testing.assert_close(desc[name + '-pooled'][1], F.normalize(local.mean(1)))
        with self.assertRaises(ValueError):
            encode_batch(net, x, amp=True)

    def test_both_directions_from_unicode_directory(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / '图像'
            pixels = np.arange(192, dtype=np.uint8).reshape(8, 8, 3)
            encoded = cv2.imencode('.png', pixels)[1]
            for role in ('query_drone', 'gallery_drone', 'query_satellite', 'gallery_satellite'):
                place = path / role / '0001'
                place.mkdir(parents=True)
                encoded.tofile(place / 'view.png')
            results = evaluate_both(small_model(), path, gallery_policy='query-locations')
            for result in results.values():
                self.assertEqual(result['AP'], 100)
                self.assertEqual(result['feature_precision'], 'fp32')
                self.assertEqual(result['gallery_policy'], 'query-locations')
            result = evaluate(small_model(), path / 'query_drone', path / 'gallery_satellite',
                              scoring='global')
            self.assertEqual(result['gallery_policy'], 'full')

    def test_transfer_options_and_mean(self):
        args = build_parser().parse_args(['university-to-sues', '--sues-test', 'Testing',
                                          '--checkpoint', 'university_transfer.pth',
                                          '--gallery-policy', 'query-locations',
                                          '--scoring', 'raw-pooled', '--top-k', '50'])
        self.assertEqual((args.scoring, args.top_k), ('raw-pooled', 50))
        rows = []
        for i, h in enumerate(HEIGHTS):
            m = {'R@1': 70 + i, 'AP': 75.125 + i}
            rows.append({'source_height_m': h, 'D2S': m, 'S2D': m})
        self.assertEqual(mean_metrics(rows)['S2D'], {'R@1': 71.5, 'AP': 76.625})
        with self.assertRaises(ValueError):
            mean_metrics(rows[:-1])


if __name__ == '__main__':
    unittest.main()
