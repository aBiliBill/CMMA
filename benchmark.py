"""Measure University-1652 single-query ranking latency on a CUDA device."""
import argparse
import json
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch.utils.data import Subset

from checkpoints import load_checkpoint
from evaluate import EvaluationImages, extract, strict_fp32
from evaluate_transfer import DIRECTIONS


def _local(query, candidates):
    dots = query @ candidates.flatten(0, 1).T
    return dots.reshape(len(query), len(candidates), candidates.shape[1]).amax(2).mean(0)


@torch.inference_mode()
def rank_one(q, qt, gg, gt, top_k=None):
    """Rank resident FP32 banks without moving scores or indices to the CPU."""
    global_scores = gg @ q
    if top_k is None or top_k >= len(gg):
        joint = global_scores.clone()
        for j in range(0, len(gg), 1024):
            joint[j:j+1024] += _local(qt, gt[j:j+1024])
        return joint.argsort(descending=True)
    if top_k < 1:
        raise ValueError('top_k must be positive')
    order = global_scores.argsort(descending=True)
    head = order[:top_k]
    joint = global_scores[head] + _local(qt, gt[head])
    positions = joint.argsort(descending=True, stable=True)
    return torch.cat((head[positions], order[top_k:]))


def _inventory(root, direction):
    q_role, g_role = DIRECTIONS[direction]
    query, gallery = EvaluationImages(root / q_role), EvaluationImages(root / g_role)
    qids = {label for _, label in query.files}
    gids = {label for _, label in gallery.files}
    expected = (37855, 951) if direction == 'D2S' else (701, 51355)
    if ((len(query), len(gallery)) != expected or len(qids) != 701 or len(gids) != 951
            or min(gids) < 0 or not qids <= gids):
        raise ValueError(f'{direction} timing requires the complete University-1652 test split')
    return query, gallery


def _measure(net, query, gallery, direction, options):
    device = next(net.parameters()).device
    sample = np.random.default_rng(1652).choice(len(query), size=53, replace=False).tolist()
    qg, qt, _ = extract(net, Subset(query, sample), **options)
    gg, gt, _ = extract(net, gallery, **options)
    qg, qt, gg, gt = (x.to(device) for x in (qg, qt, gg, gt))
    modes = [None] if direction == 'D2S' else [None, 500]
    times = {k: [] for k in modes}
    for i in range(len(sample)):
        trial_modes = modes.copy()
        random.Random(1652 + i).shuffle(trial_modes)
        for k in trial_modes:
            torch.cuda.synchronize(device)
            start = time.perf_counter_ns()
            order = rank_one(qg[i], qt[i], gg, gt, k)
            torch.cuda.synchronize(device)
            ms = (time.perf_counter_ns() - start) * 1e-6
            if i >= 5:
                times[k].append(ms)
            del order
    return {
        'gallery_images': len(gg),
        'gallery_bytes': (gg.numel() + gt.numel()) * gg.element_size(),
        'warmup_indices': sample[:5],
        'query_indices': sample[5:],
        'timings': {'full' if k is None else f'top-{k}': {
            'median_ms': float(np.median(values)), 'mean_ms': float(np.mean(values)),
            'per_query_ms': values,
        } for k, values in times.items()},
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--university-test', type=Path, required=True)
    parser.add_argument('--batch-size', type=int, default=16, help='Encoding batch size')
    parser.add_argument('--workers', type=int, default=0)
    parser.add_argument('--precision', choices=('amp', 'fp32'), default='amp',
                        help='Encoding precision. Timed scoring always uses FP32.')
    args = parser.parse_args()
    if not torch.cuda.is_available():
        parser.error('The resident-gallery timing benchmark requires CUDA.')
    data = {d: _inventory(args.university_test, d) for d in DIRECTIONS}
    device = torch.device('cuda')
    torch.set_num_threads(2)
    net = load_checkpoint(args.checkpoint, device)
    options = dict(batch_size=args.batch_size, amp=args.precision == 'amp', workers=args.workers)
    with strict_fp32(device):
        results = {d: _measure(net, *sets, d, options) for d, sets in data.items()}
    print(json.dumps({
        'gpu': torch.cuda.get_device_name(device), 'torch': torch.__version__,
        'checkpoint': Path(args.checkpoint).name, 'gallery_policy': 'full',
        'feature_precision': args.precision, 'score_precision': 'fp32',
        'scoring': 'residual-maxsim', 'directions': results,
    }, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
