"""Evaluate one retrieval direction using a model in memory or a local checkpoint."""
import argparse
from contextlib import contextmanager
import json
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader, Dataset

from data import get_transforms
from metrics import GALLERY_POLICIES, gallery_stats, gallery_valid_mask, metric_from_order
from retrieval import SCORING, rank_queries, validate_scoring


class EvaluationImages(Dataset):
    def __init__(self, directory):
        self.files = [(image, int(place.name)) for place in sorted(Path(directory).iterdir())
                      if place.is_dir() for image in sorted(place.iterdir())
                      if image.suffix.lower() in {'.jpg', '.jpeg', '.png', '.bmp', '.webp'}]
        if not self.files:
            raise ValueError(f'No evaluation images in {directory}')
        self.transform = get_transforms((384, 384))[0]

    def __len__(self):
        return len(self.files)

    def __getitem__(self, index):
        image, label = self.files[index]
        encoded = np.fromfile(image, dtype=np.uint8)
        pixels = cv2.imdecode(encoded, cv2.IMREAD_COLOR) if encoded.size else None
        if pixels is None:
            raise ValueError(f'Cannot read {image}')
        rgb = cv2.cvtColor(pixels, cv2.COLOR_BGR2RGB)
        return self.transform(image=rgb)['image'], label


@contextmanager
def strict_fp32(device):
    """Keep FP32 operations out of autocast and TF32. Restore caller settings."""
    old_precision = torch.get_float32_matmul_precision()
    old_cudnn = torch.backends.cudnn.allow_tf32
    try:
        torch.set_float32_matmul_precision('highest')
        torch.backends.cudnn.allow_tf32 = False
        with torch.autocast('cpu', enabled=False), torch.autocast(device.type, enabled=False):
            yield
    finally:
        torch.set_float32_matmul_precision(old_precision)
        torch.backends.cudnn.allow_tf32 = old_cudnn


@torch.no_grad()
def encode_batch(net, images, *, amp=False, scoring='residual-maxsim'):
    """Encode a batch with the evaluation-time regional normalization sequence."""
    validate_scoring(scoring, None)
    device = next(net.parameters()).device
    if amp and device.type != 'cuda':
        raise ValueError('AMP feature extraction requires a CUDA device')
    with torch.autocast(device.type, enabled=amp):
        pooled, spatial = net.encoder(images.to(device))
        g = F.normalize(pooled, dim=-1).float()
    if scoring == 'global':
        return g, None

    # Use the encoder's trained affine and CPU pooling as in the evaluation bank.
    norm = net.encoder.norm
    regions = F.adaptive_avg_pool2d(spatial.float().cpu(), (4, 4)).flatten(2).transpose(1, 2)
    regions = F.layer_norm(regions, norm.normalized_shape, norm.weight.float().cpu(),
                           norm.bias.float().cpu(), norm.eps)
    regions = F.normalize(F.normalize(regions, dim=-1), dim=-1).to(device)
    if scoring.startswith('residual-'):
        direction = F.normalize(g, dim=-1)[:, None]
        regions = F.normalize(regions, dim=-1)
        projection = (regions * direction).sum(-1, keepdim=True) * direction
        b = F.normalize(regions - projection, dim=-1)
        # Preserve the reference bank's final unit-vector normalization.
        regions = torch.where(b.norm(dim=-1, keepdim=True) > .99, F.normalize(b, dim=-1), b)
    if scoring.endswith('-pooled'):
        pooled = regions.cpu().numpy().mean(axis=1, dtype=np.float32)
        regions = F.normalize(torch.from_numpy(pooled), dim=-1).to(device)
    return g, regions


@torch.no_grad()
def extract(net, directory, batch_size=16, *, amp=False, scoring='residual-maxsim', workers=0):
    net.eval()
    if batch_size < 1 or workers < 0:
        raise ValueError('batch_size must be positive and workers nonnegative')
    dataset = directory if isinstance(directory, Dataset) else EvaluationImages(directory)
    loader = DataLoader(dataset, batch_size=batch_size, num_workers=workers)
    # Allocate each bank once to avoid a second copy of large drone galleries.
    bank = None
    for step, (images, labels) in enumerate(loader):
        batch = (*encode_batch(net, images, amp=amp, scoring=scoring), labels)
        if bank is None:
            bank = tuple(torch.empty((len(dataset), *x.shape[1:]), dtype=x.dtype, device='cpu')
                         if x is not None else None for x in batch)
        start = step * batch_size
        for dest, src in zip(bank, batch):
            if dest is not None:
                dest[start:start+len(labels)].copy_(src)
    return bank


@torch.no_grad()
def evaluate_features(query, gallery, *, gallery_policy='full', scoring='residual-maxsim',
                      top_k=None, device='cpu'):
    """Evaluate pre-encoded (global, local, label) banks for one direction."""
    qg, qt, qids = query
    gg, gt, gids = gallery
    qids, gids = np.asarray(qids), np.asarray(gids)
    if len(qg) != len(qids) or len(gg) != len(gids):
        raise ValueError('One label per image is required')
    mask = gallery_valid_mask(qids, gids, gallery_policy)
    hits, aps = [], []
    with strict_fp32(torch.device(device)):
        orders = rank_queries(qg, qt, gg, gt, mask, device=device, scoring=scoring, top_k=top_k)
        for label, order in zip(qids, orders):
            m = metric_from_order(order, label, gids)
            hits.append(m['first_positive_rank'] == 1)
            aps.append(m['AP_trapezoid'])
    return {
        'R@1': float(100 * np.mean(hits)), 'AP': float(100 * np.mean(aps)),
        'AP_definition': 'original trapezoidal', 'score_precision': 'fp32',
        'scoring': scoring, 'top_k': top_k, 'gallery_policy': gallery_policy,
        **gallery_stats(qids, gids, mask),
    }


@torch.no_grad()
def evaluate(net, query_directory, gallery_directory, *, batch_size=16, amp=False,
             gallery_policy='full', scoring='residual-maxsim', top_k=None, workers=0):
    validate_scoring(scoring, top_k)
    device = next(net.parameters()).device
    options = dict(batch_size=batch_size, amp=amp, scoring=scoring, workers=workers)
    with strict_fp32(device):
        query = extract(net, query_directory, **options)
        gallery = extract(net, gallery_directory, **options)
    result = evaluate_features(query, gallery, gallery_policy=gallery_policy, scoring=scoring,
                               top_k=top_k, device=device)
    result['feature_precision'] = 'amp' if amp else 'fp32'
    return result


def add_evaluation_options(parser):
    parser.add_argument('--device', choices=('cpu', 'cuda'),
                        default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--batch-size', type=int, default=16, help='Images per encoder batch')
    parser.add_argument('--workers', type=int, default=0, help='Image loader worker processes')
    precision = parser.add_mutually_exclusive_group()
    precision.add_argument('--precision', choices=('fp32', 'amp'),
                           help='Encoder precision. Defaults to AMP on CUDA and FP32 on CPU.')
    precision.add_argument('--amp', action='store_const', dest='precision', const='amp',
                           help='Alias for --precision amp')
    parser.add_argument('--gallery-policy', choices=GALLERY_POLICIES, default='full',
                        help='Keep all nonnegative labels, or only locations in the query set')
    parser.add_argument('--scoring', choices=SCORING, default='residual-maxsim')
    parser.add_argument('--top-k', type=int,
                        help='Jointly rerank the global top K and keep the global tail')


def evaluation_options(args):
    precision = args.precision or ('amp' if args.device == 'cuda' else 'fp32')
    if args.batch_size < 1 or args.workers < 0:
        raise ValueError('batch-size must be positive and workers nonnegative')
    if args.device == 'cuda' and not torch.cuda.is_available():
        raise ValueError('CUDA was requested but is unavailable')
    if precision == 'amp' and args.device != 'cuda':
        raise ValueError('AMP requires --device cuda. Use --precision fp32 on CPU.')
    validate_scoring(args.scoring, args.top_k)
    return dict(batch_size=args.batch_size, workers=args.workers, amp=precision == 'amp',
                scoring=args.scoring, top_k=args.top_k, gallery_policy=args.gallery_policy)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--query', required=True)
    parser.add_argument('--gallery', required=True)
    add_evaluation_options(parser)
    args = parser.parse_args()
    options = evaluation_options(args)
    from checkpoints import load_checkpoint
    net = load_checkpoint(args.checkpoint, args.device)
    result = evaluate(net, args.query, args.gallery, **options)
    print(json.dumps(result, indent=2, allow_nan=False))


if __name__ == '__main__':
    main()
