"""Evaluate held-out mosaics and probe building height from frozen features."""

import json

import numpy as np
import torch
from torch.utils.data import DataLoader

from .checkpoint import restore
from .dataset import LAND_IDS, Windows, move_batch
from .inference import predict_core
from .io import publish_directory, write_csv, write_json
from .metrics import height_counts, height_predictions, map_counts, summarize
from .model import CORE, FACTOR, WIDTH
from .spatial import SPLITS


@torch.inference_mode()
def mosaic(model, dataset, device, microbatch, include_features=True):
    shape = dataset.fine_valid.shape
    features = np.full((*shape, WIDTH), np.nan, dtype=np.float32) if include_features else None
    land = np.full((*shape, len(LAND_IDS)), np.nan, dtype=np.float32)
    buildings = np.full(shape, np.nan, dtype=np.float32)
    model.eval()
    for batch in DataLoader(dataset, batch_size=microbatch):
        core = predict_core(model, move_batch(batch, device), device)
        feature_batch, land_batch, building_batch = (item.cpu().numpy() for item in core)
        for i, (row, col) in enumerate(zip(batch["row"].tolist(), batch["col"].tolist())):
            h, w = min(CORE * FACTOR, shape[0] - row), min(CORE * FACTOR, shape[1] - col)
            top, left = max(0, -row), max(0, -col)
            dest = np.s_[row + top:row + h, col + left:col + w]
            select = np.s_[i, top:h, left:w]
            valid = dataset.fine_valid[dest]
            land[dest][valid] = land_batch[select][valid]
            buildings[dest][valid] = building_batch[select][valid]
            if features is not None:
                features[dest][valid] = feature_batch[select][valid]
    return features, land, buildings


def pool_buildings(features, records, footprint):
    flat = features.reshape(-1, WIDTH)
    for item in records:
        span = slice(item["start"], item["start"] + item["count"])
        pixels = flat[footprint["indices"][span]]
        if not np.isfinite(pixels).all():
            raise ValueError(f"Missing features in building {item['id']}")
        yield np.average(pixels, axis=0, weights=footprint["weights"][span])


def shifted_distance(features, alternate):
    common = np.isfinite(features[..., 0]) & np.isfinite(alternate[..., 0])
    first, second = features[common], alternate[common]
    cosine = np.einsum("ij,ij->i", first, second) / np.maximum(
        np.linalg.norm(first, axis=-1) * np.linalg.norm(second, axis=-1), 1e-8
    )
    return (float(np.clip(1 - cosine, 0, 2).mean()) if len(cosine) else None, int(common.sum()))


def evaluate_height(model, datasets, records, footprint, test_features, device, microbatch):
    pooled = {}
    for split, dataset in datasets.items():
        features = test_features if split == "test" else mosaic(model, dataset, device, microbatch)[0]
        chosen = [item for item in records if item["split"] == SPLITS[split]]
        pooled.update(zip((item["id"] for item in chosen), pool_buildings(features, chosen, footprint)))
        del features
    alpha, estimates = height_predictions(np.stack([pooled[item["id"]] for item in records]), records)
    return alpha, estimates


def write_preview(path, test, land, building, record):
    row, col = record["row"], record["col"]
    crop = np.s_[max(0, row - 32):row + 32, max(0, col - 32):col + 32]
    np.savez_compressed(
        path, land=land[crop].argmax(-1), mask=test.fine_valid[crop] & np.isfinite(building[crop]),
        building=building[crop], reference_land=test.land[crop], reference_building=test.coverage[crop],
    )


def evaluate(config, cache, runs, output, device, smoke=False):
    options = config["training"]
    microbatch = options["microbatch"]
    seeds = options["seeds"][:1] if smoke else options["seeds"]
    limit = 4 if smoke else None
    test = Windows(cache, "test", limit=limit)
    shifted = Windows(cache, "test", offset=-CORE // 2, limit=limit)
    datasets = {"test": test}
    records = json.loads((cache / "buildings.json").read_text(encoding="utf-8"))
    preview = next((item for item in records if item["split"] == SPLITS["test"]), None)
    if not smoke:
        if {item["split"] for item in records} != set(SPLITS.values()):
            raise ValueError("Height probe requires eligible buildings in each spatial split")
        for name in ("train", "validation"):
            datasets[name] = Windows(cache, name, stride=CORE)
        with np.load(cache / "footprints.npz") as source:
            footprint = dict(source)
    metrics, heights = [], []
    with publish_directory(output) as work:
        for seed in seeds:
            model, _ = restore(runs / str(seed), device, manifest=test.manifest, seed=seed)
            features, land, building = mosaic(model, test, device, microbatch)
            blocks = map_counts(features, land, building, test)
            alternate = mosaic(model, shifted, device, microbatch)[0]
            change, overlap = shifted_distance(features, alternate)
            del alternate
            height = None
            if not smoke:
                alpha, estimates = evaluate_height(model, datasets, records, footprint, features, device, microbatch)
                height = height_counts(records, estimates, test.fine_valid.shape)
                heights.extend(
                    dict(seed=seed, alpha=alpha, id=item["id"], split=item["split"], area=item["area"],
                         observed_height=item["height"], estimate=float(estimate))
                    for item, estimate in zip(records, estimates)
                )
            if seed == seeds[0] and preview is not None:
                write_preview(work / "preview.npz", test, land, building, preview)
            row = dict(seed=seed, **summarize(blocks, height),
                       shifted_cosine_distance=change, shifted_overlap_pixels=overlap)
            metrics.append(row)
            print(row, flush=True)
        if not smoke:
            write_csv(work / "height_predictions.csv", heights)
        write_csv(work / "metrics.csv", metrics)
        write_json(work / "evaluation.json", dict(smoke=smoke, cache=test.manifest, seeds=seeds, runs=str(runs)))
