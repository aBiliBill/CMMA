import math
import numpy as np
import torch

from metrics import ranked_indices


SCORING = ('global', 'raw-pooled', 'residual-pooled', 'raw-maxsim', 'residual-maxsim')


def _maxsim(qt, gt):
    return torch.einsum('qtc,gsc->qgts', qt, gt).max(-1).values.mean(-1)


def directed_scores(qg, qt, gg, gt):
    """Existing global + directed local readout, fixed coefficients of one."""
    return qg @ gg.T + _maxsim(qt, gt)


def _local_scores(qt, gt, scoring):
    return qt @ gt.T if scoring.endswith('-pooled') else _maxsim(qt, gt)


def validate_scoring(scoring, top_k):
    if scoring not in SCORING:
        raise ValueError(f'Unknown scoring rule: {scoring}')
    if top_k is not None and (not isinstance(top_k, int) or top_k < 1):
        raise ValueError('top_k must be a positive integer or None')
    if top_k is not None and scoring == 'global':
        raise ValueError('Top-k reranking requires a local scoring rule')


def rank_queries(qg, qt, gg, gt, mask, *, scoring='residual-maxsim',
                 top_k=None, device='cpu'):
    """Yield full rankings as physical gallery indices for pre-encoded descriptors.

    qt/gt are normalized regional vectors, normalized pooled vectors, or None.
    The shortlist changes which pairs receive local scores, never the AP cutoff.
    """
    validate_scoring(scoring, top_k)
    if qg.ndim != 2 or gg.ndim != 2 or qg.shape[1] != gg.shape[1]:
        raise ValueError('Global descriptors must be [images, channels]')
    if scoring == 'global':
        qt = gt = None
    else:
        ndim = 2 if scoring.endswith('-pooled') else 3
        for glob, local in ((qg, qt), (gg, gt)):
            if (local is None or local.ndim != ndim or len(glob) != len(local)
                    or local.shape[-1] != glob.shape[-1]):
                raise ValueError('Regional descriptor shape does not match the scoring rule')
    if any(bank.dtype != torch.float32 for bank in (qg, gg, qt, gt) if bank is not None):
        raise ValueError('Ranking requires FP32 descriptor banks')
    device = torch.device(device)
    gg = gg.to(device)
    if gt is not None and device.type == 'cuda':
        free, _ = torch.cuda.mem_get_info(device)
        if gt.numel() * gt.element_size() < .70 * free:
            gt = gt.to(device)
    shortlist = top_k is not None and top_k < int(mask.sum())
    for start in range(0, len(qg), 32):
        q = qg[start:start+32].to(device)
        t = qt[start:start+32].to(device) if qt is not None else None
        # The reference evaluates one global matrix-vector product per query.
        scores = torch.stack([(gg @ row[:, None]).squeeze(-1) for row in q])
        if scoring != 'global' and not shortlist:
            for j in range(0, len(gg), 512):
                scores[:, j:j+512] += _local_scores(t, gt[j:j+512].to(device), scoring)
        for i, row in enumerate(scores.cpu().numpy()):
            order = ranked_indices(row, mask)
            if shortlist:
                head = order[:top_k]
                joint = row[head].copy()
                for j in range(0, len(head), 512):
                    positions = torch.as_tensor(head[j:j+512], device=gt.device)
                    selected = gt.index_select(0, positions).to(device)
                    local = _local_scores(t[i:i+1], selected, scoring)
                    joint[j:j+512] += local[0].cpu().numpy()
                if not np.isfinite(joint).all():
                    raise ValueError('Nonfinite shortlist scores')
                # Exact ties keep their global order. All other candidates stay put.
                order[:top_k] = head[np.argsort(-joint, kind='stable')]
            yield order


def per_positive_loss(scores, query_ids, gallery_ids, tau=.1):
    """Every positive competes only against other locations, then average queries."""
    if not math.isfinite(tau) or tau <= 0:
        raise ValueError('positive finite temperature required')
    mask = query_ids[:, None] == gallery_ids[None, :]
    if not bool((mask.any(1) & (~mask).any(1)).all()):
        raise ValueError('each query must have positive and negative candidates')
    rows = []
    for row, positive in zip(scores.float(), mask):
        diff = (row[~positive][None] - row[positive][:, None]) / tau
        rows.append(torch.logsumexp(torch.cat((torch.zeros_like(diff[:, :1]), diff), 1), 1).mean())
    return torch.stack(rows).mean()
