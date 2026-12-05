"""Gallery policies and multi-positive retrieval metrics."""
import numpy as np


GALLERY_POLICIES = ('full', 'query-locations')


def gallery_valid_mask(query_labels, gallery_labels, junk_policy='full'):
    """Return one eligibility mask shared by every query in this direction."""
    query_labels = np.asarray(query_labels)
    gallery_labels = np.asarray(gallery_labels)
    if (query_labels.ndim != 1 or gallery_labels.ndim != 1 or
            not len(query_labels) or not len(gallery_labels)):
        raise ValueError('Nonempty label vectors required')
    if np.any(query_labels < 0):
        raise ValueError('Query labels cannot be unknown/junk')
    locations = np.unique(query_labels)
    mask = gallery_labels >= 0
    if junk_policy in ('query-locations', 'query_locations'):
        mask &= np.isin(gallery_labels, locations)
    elif junk_policy not in ('full', 'minus_one_only'):
        raise ValueError(f'Unknown gallery policy: {junk_policy}')
    missing = np.setdiff1d(locations, gallery_labels[mask])
    if len(missing):
        raise ValueError(f'Missing positive gallery images for query label {missing[0]}')
    return mask


def gallery_stats(query_labels, gallery_labels, valid_mask):
    """Physical location counts exclude negative labels. Image counts include them."""
    ids = np.asarray(gallery_labels)
    return {
        'query_images': len(query_labels),
        'query_locations': len(np.unique(query_labels)),
        'physical_gallery_images': len(ids),
        'physical_gallery_locations': len(np.unique(ids[ids >= 0])),
        'effective_gallery_images': int(valid_mask.sum()),
        'effective_gallery_locations': len(np.unique(ids[valid_mask])),
        'excluded_gallery_images': int((~valid_mask).sum()),
    }


def ranked_indices(scores, valid_mask):
    """Match the original descending NumPy sort before removing junk entries."""
    scores = np.asarray(scores)
    valid_mask = np.asarray(valid_mask)
    if (scores.ndim != 1 or valid_mask.shape != scores.shape or
            valid_mask.dtype != np.bool_):
        raise ValueError('One score and boolean mask entry per gallery image required')
    if not np.isfinite(scores).all():
        raise ValueError('Nonfinite scores')
    order = np.argsort(scores)[::-1]
    return order[valid_mask[order]]


def metric_from_order(order, query_label, gallery_labels):
    """Order contains every eligible physical gallery index exactly once."""
    gallery_labels = np.asarray(gallery_labels)
    ranks = np.flatnonzero(gallery_labels[order] == query_label) + 1
    if not len(ranks):
        raise ValueError('Missing positive after junk filtering')
    # Keep the reference scorer's operation order for trapezoidal AP.
    ap = 0.0
    ngood = len(ranks)
    for i, rank in enumerate(ranks):
        rank = int(rank)
        precision = (i + 1) / rank
        old_precision = i / (rank - 1) if rank > 1 else 1.0
        ap += (1.0 / ngood) * (old_precision + precision) / 2
    return {
        'positive_count': ngood,
        'positive_ranks': ranks.tolist(),
        'first_positive_rank': int(ranks[0]),
        'top1_gallery_index': int(order[0]),
        'top1_gallery_label': int(gallery_labels[order[0]]),
        'AP_trapezoid': min(ap, 1.0),
        'AP_standard': float(np.mean(np.arange(1, ngood + 1) / ranks)),
        'effective_gallery_count': len(order),
    }


def metric_from_score_row(scores, query_label, gallery_labels, valid_mask):
    if np.shape(scores) != np.shape(gallery_labels):
        raise ValueError('One physical gallery score per label required')
    return metric_from_order(ranked_indices(scores, valid_mask), query_label, gallery_labels)
