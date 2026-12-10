"""Metrics for held-out maps, feature grids and the building-height probe."""

import numpy as np
from scipy import ndimage

from .dataset import LAND_IDS
from .model import FACTOR

BLOCK = 16 * FACTOR
CLASSES = len(LAND_IDS)
NUMBERS = CLASSES**2 + 10


def block_ids(shape):
    row, col = np.indices(shape)
    return row // BLOCK * ((shape[1] + BLOCK - 1) // BLOCK) + col // BLOCK


def mask_edge(mask):
    return mask & ~ndimage.binary_erosion(mask, border_value=0)


def boundary_counts(prediction, coverage, supported):
    pred_edge = mask_edge(prediction) & supported
    true_edge = mask_edge(coverage >= 0.5) & supported
    return (pred_edge & ndimage.binary_dilation(true_edge), pred_edge,
            true_edge & ndimage.binary_dilation(pred_edge), true_edge)


def average_coarse(features):
    rows, cols, channels = features.shape
    return features.reshape(rows // FACTOR, FACTOR, cols // FACTOR, FACTOR, channels).mean(axis=(1, 3))


def landscape_terms(features, land, valid):
    # Compare edges only inside locally homogeneous, confidently labeled areas.
    single_class = (ndimage.minimum_filter(land, size=3) == ndimage.maximum_filter(land, size=3)) & (land >= 0)
    known = single_class & ndimage.binary_erosion(valid)
    safe = np.nan_to_num(features)
    norm = np.linalg.norm(safe, axis=-1)
    for axis in (0, 1):
        first, second = (slice(None, -1), slice(1, None))
        a = (first, slice(None)) if axis == 0 else (slice(None), first)
        b = (second, slice(None)) if axis == 0 else (slice(None), second)
        keep = known[a] & known[b] & (land[a] == land[b]) & (norm[a] > 0) & (norm[b] > 0)
        rr, cc = np.nonzero(keep)
        br, bc = (rr + 1, cc) if axis == 0 else (rr, cc + 1)
        distance = 1 - np.einsum("ij,ij->i", safe[rr, cc], safe[br, bc]) / (norm[rr, cc] * norm[br, bc])
        yield rr, cc, distance.clip(0, 2), ((br if axis == 0 else bc) % FACTOR == 0)


def map_counts(features, land_logits, building_logits, dataset):
    ids = block_ids(dataset.fine_valid.shape)
    valid = dataset.fine_valid & np.isfinite(building_logits)
    counts = np.zeros((int(ids.max()) + 1, NUMBERS), dtype=np.float64)
    known = valid & (dataset.land >= 0)
    label = dataset.land[known]
    predicted = land_logits[known].argmax(axis=-1)
    np.add.at(counts, (ids[known], label * CLASSES + predicted), 1)
    building = (building_logits >= 0) & valid
    truth = np.where(valid, dataset.coverage, 0)
    for index, mask in enumerate(boundary_counts(building, truth, dataset.supported & valid), CLASSES**2):
        counts[:, index] += np.bincount(ids[mask], minlength=len(counts))
    if features is None:
        return counts
    for rr, cc, distance, cross in landscape_terms(features, dataset.land, valid):
        for mask, index in ((cross, -6), (~cross, -4)):
            blocks = ids[rr[mask], cc[mask]]
            counts[:, index] += np.bincount(blocks, weights=distance[mask], minlength=len(counts))
            counts[:, index + 1] += np.bincount(blocks, minlength=len(counts))
    coarse = average_coarse(features)
    covered = np.isfinite(coarse).all(axis=-1) & dataset.valid
    original = dataset.tessera[covered]
    error = np.square(coarse[covered] - original).sum(axis=-1) / np.maximum(np.square(original).sum(axis=-1), 1e-8)
    locations = ids[::FACTOR, ::FACTOR][covered]
    counts[:, -2] = np.bincount(locations, weights=error, minlength=len(counts))
    counts[:, -1] = np.bincount(locations, minlength=len(counts))
    return counts


def summarize(counts, height=None):
    sums = counts.sum(axis=0)
    confusion = sums[:CLASSES**2].reshape(CLASSES, CLASSES)
    correct = confusion.diagonal()
    union = confusion.sum(axis=0) + confusion.sum(axis=1) - correct
    supported = confusion.sum(axis=1) > 0
    p_match, pred, r_match, true = sums[CLASSES**2:CLASSES**2 + 4]
    precision, recall = p_match / max(pred, 1), r_match / max(true, 1)
    cross, n_cross, inside, n_inside, error, n_error = sums[-6:]
    return dict(
        land_miou=float((correct[supported] / union[supported]).mean()) if supported.any() else None,
        building_boundary_f1=float(2 * precision * recall / max(precision + recall, 1e-12)) if true else None,
        grid_ratio=float((cross / n_cross) / (inside / n_inside)) if n_cross and n_inside and inside else None,
        scale_error=float(error / n_error) if n_error else None,
        height_mae=float(height[:, 0].sum() / height[:, 1].sum()) if height is not None and height[:, 1].sum() else None,
    )


def height_predictions(embeddings, records):
    split = np.asarray([item["split"] for item in records])
    target = np.asarray([item["height"] for item in records])
    train, valid, test = (split == i for i in (1, 2, 3))
    if not (train.any() and valid.any() and test.any()):
        raise ValueError("Height probe requires eligible buildings in each spatial split")
    mean = embeddings[train].mean(axis=0)
    scale = embeddings[train].std(axis=0).clip(1e-8)
    features = (embeddings - mean) / scale
    log_height = np.log1p(target)
    center = log_height[train].mean()
    basis = features[train]
    lhs, rhs = basis.T @ basis, basis.T @ (log_height[train] - center)
    best = None
    for alpha in (0.01, 0.1, 1.0, 10.0, 100.0, 1000.0):
        coefficients = np.linalg.solve(lhs + np.eye(lhs.shape[0]) * alpha, rhs)
        prediction = np.expm1(features @ coefficients + center).clip(0)
        error = np.abs(prediction[valid] - target[valid]).mean()
        if best is None or error < best[0]:
            best = error, alpha, prediction
    return best[1], best[2]


def height_counts(records, prediction, shape):
    blocks = block_ids(shape)
    counts = np.zeros((int(blocks.max()) + 1, 2), dtype=np.float64)
    for item, estimate in zip(records, prediction):
        if item["split"] == 3:
            counts[blocks[item["row"], item["col"]]] += (abs(estimate - item["height"]), 1)
    return counts

