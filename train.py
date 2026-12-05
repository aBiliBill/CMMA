"""Train one epoch on location-organized image directories."""
import argparse
import math
import random
from pathlib import Path
import numpy as np
import torch
from torch.utils.data import DataLoader, default_collate
from data import U1652DatasetTrain, get_transforms
from model import CMMA
from sampling import ExtraDroneSampler, auxiliary_seed, isolated_aux_rng
from checkpoints import initialize_encoder, save_checkpoint, PRETRAINED_SHA256


VARIANTS = ('full', 'global', 'mcfa', 'clm')


def weather_batches(dataset, seed):
    from weather import main_batch_seed
    for step in range(len(dataset) // 24):
        with isolated_aux_rng(main_batch_seed(seed, step)):
            batch = default_collate([dataset[i] for i in range(step * 24, (step + 1) * 24)])
        yield batch


def train(satellite, drone, seed=1, encoder=None, pretrained=None, output=None,
          *, weather=False, variant='full', encoder_chunk=None):
    if encoder_chunk is not None and encoder_chunk < 1:
        raise ValueError('encoder_chunk must be positive')
    if variant not in VARIANTS:
        raise ValueError(f'Unknown training variant: {variant}')
    use_rank = variant in ('full', 'clm')
    if encoder is None and pretrained is None:
        raise ValueError('Supply the ImageNet checkpoint via pretrained, or an initialized encoder.')
    if encoder is not None and pretrained is not None:
        raise ValueError('Supply either encoder or pretrained, not both.')
    if output is not None and Path(output).exists():
        raise FileExistsError(f'Refusing to overwrite {output}')
    if not Path(satellite).is_dir() or not Path(drone).is_dir():
        raise ValueError('Both training image directories must exist.')
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net = CMMA(encoder)
    net.variant = variant
    if pretrained is not None:
        initialize_encoder(net.encoder, pretrained)
    net = net.to(device).train()
    _, ts, td = get_transforms((384, 384), weather=weather)
    ds = U1652DatasetTrain(satellite, drone, ts, td, prob_flip=.5, shuffle_batch_size=24)
    if len(ds.ids) < 24:
        raise ValueError('Need at least 24 distinct locations for a training batch.')
    if use_rank and any(len(ds.gallery_dict[idx]['files']) < 2 for idx in ds.ids):
        raise ValueError('Each training location needs at least two drone images.')
    nominal = math.ceil(len(ds) / 24)
    if weather:
        import cv2
        cv2.setNumThreads(0)
        ds.pairs.sort()
        random.seed(seed)
    ds.shuffle()
    if not len(ds):
        raise ValueError('Need at least 24 distinct locations for a training batch.')
    extra_sampler = ExtraDroneSampler(ds, 24, seed, extra_count=24) if use_rank else None
    amp = device.type == 'cuda'
    layout = torch.channels_last if weather and amp else torch.preserve_format
    if weather and amp:
        net.chunk_size = 6
        net.encoder.to(memory_format=layout)
    if encoder_chunk is not None:
        net.chunk_size = encoder_chunk
    opt = torch.optim.AdamW(net.parameters(), lr=.001, weight_decay=.01,
                            fused=True if weather and amp else None)
    warm = nominal * .1

    def multiplier(step):
        if step < warm:
            return step / max(1., warm)
        return .5 * (1 + math.cos(math.pi * (step - warm) / max(1., nominal - warm)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(opt, multiplier)
    scaler = torch.amp.GradScaler('cuda', enabled=amp, init_scale=256 if weather else 1024,
                                  growth_interval=10000 if weather else 2000)
    batches = weather_batches(ds, seed) if weather else DataLoader(ds, batch_size=24)
    for step, (sat, drone_batch, ids, labels) in enumerate(batches):
        aux_seed = auxiliary_seed(seed, step)
        if use_rank:
            with isolated_aux_rng(aux_seed):
                extra, extra_ids, _ = extra_sampler.sample(ids, labels, step)
            if not torch.equal(labels, extra_ids):
                raise ValueError('Auxiliary image locations must match the main batch.')
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device.type, enabled=amp):
            s = net(sat.to(device, memory_format=layout))
            d = net(drone_batch.to(device, memory_format=layout))
            e = None
            if use_rank:
                with isolated_aux_rng(aux_seed, use_cuda=amp):
                    e = net(extra.to(device, memory_format=layout))
            loss = net.objective(s, d, e, labels.to(device), step+1)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_value_(net.parameters(), 100.)
        old_scale = scaler.get_scale() if weather else None
        scaler.step(opt)
        scaler.update()
        if weather and scaler.get_scale() < old_scale:
            raise FloatingPointError(f'Gradient overflow at weather training step {step + 1}')
        scheduler.step()
        print(f'{step+1}/{len(ds)//24} loss={loss.item():.4f}', flush=True)
    net.eval()
    if output is not None:
        save_checkpoint(net, output, {'seed': seed, 'epochs': 1, 'lr': .001,
                                    'batch_size': 24, 'resolution': 384, 'variant': variant,
                                    'weather': weather, 'encoder_chunk': net.chunk_size,
                                    'pretrained_sha256': PRETRAINED_SHA256 if pretrained else None})
    return net


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--satellite', required=True)
    parser.add_argument('--drone', required=True)
    parser.add_argument('--seed', type=int, default=1)
    parser.add_argument('--variant', choices=VARIANTS, default='full',
                        help='Components enabled during training')
    parser.add_argument('--weather', action='store_true', help='Apply random weather to drone views')
    parser.add_argument('--encoder-chunk', type=int, help='CUDA encoder microbatch size')
    parser.add_argument('--pretrained', required=True, help='Local official ConvNeXt-Base ImageNet checkpoint')
    parser.add_argument('--output', required=True, help='New local checkpoint path; existing files are protected')
    args = parser.parse_args()
    train(args.satellite, args.drone, args.seed, pretrained=args.pretrained, output=args.output,
          weather=args.weather, variant=args.variant, encoder_chunk=args.encoder_chunk)
