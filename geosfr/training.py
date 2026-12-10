"""Optimize the SR25 model using maps and DINO relation supervision."""

from collections import defaultdict

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader

from .checkpoint import CHECKPOINT_VERSION, MODEL_NAME
from .dataset import LAND_IDS, Windows, move_batch
from .evaluation import mosaic
from .inference import CROP, predict_core
from .io import publish_directory, write_csv, write_json
from .metrics import map_counts, summarize
from .model import CORE, FACTOR, HALO, WIDTH, GeoSFR


def ratio(values, mask):
    return values.masked_fill(~mask, 0).sum() / mask.sum().clamp_min(1)


def local_relation(features, target, valid):
    """Match horizontal and vertical neighbor cosine similarities to DINO."""
    normalized, teacher = F.normalize(features, dim=-1), F.normalize(target, dim=-1)
    total = features.new_zeros(())
    count = torch.zeros((), dtype=torch.int64, device=features.device)
    neighbors = ((np.s_[:, :-1, :], np.s_[:, 1:, :]), (np.s_[:, :, :-1], np.s_[:, :, 1:]))
    for first, second in neighbors:
        keep = valid[first] & valid[second]
        error = ((normalized[first] * normalized[second]).sum(-1) - (teacher[first] * teacher[second]).sum(-1)).square()
        total = total + error.masked_fill(~keep, 0).sum()
        count = count + keep.sum()
    return total / count.clamp_min(1)


def losses(output, batch, options):
    features, land, building = output
    land_error = F.cross_entropy(land.movedim(-1, 1), batch["land"].long(), ignore_index=-1, reduction="none")
    footprint_error = F.binary_cross_entropy_with_logits(building, batch["coverage"], reduction="none")
    values = dict(land=ratio(land_error, batch["land"] >= 0), building=ratio(footprint_error, batch["supported"]))
    fine_valid = batch["fine_valid"][:, CROP, CROP]
    coarse = batch["tessera"][:, HALO:HALO + CORE, HALO:HALO + CORE]
    pooled = features.reshape(-1, CORE, FACTOR, CORE, FACTOR, WIDTH).mean(dim=(2, 4))
    complete = fine_valid.reshape(-1, CORE, FACTOR, CORE, FACTOR).all(dim=(2, 4))
    error = (pooled - coarse).square().sum(-1) / coarse.square().sum(-1).clamp_min(1e-8)
    values["scale"] = ratio(error, complete) * options["scale_weight"]
    values["dino"] = local_relation(features, batch["dino"], fine_valid & batch["dino_valid"]) * options["dino_weight"]
    return values


def train(config, cache, run, seed, device, smoke=False):
    cfg = config["training"]
    torch.manual_seed(seed)
    train_set = Windows(cache, "train", supervision=True, limit=8 if smoke else None)
    validation = Windows(cache, "validation", limit=4 if smoke else None)
    if not len(train_set) or not len(validation):
        raise ValueError("Training and validation require valid windows")
    sampling = {key: cfg[key] for key in ("label_seed", "label_fraction")}
    if sampling != train_set.manifest["label_sampling"]:
        raise ValueError("Training label budget differs from the prepared cache")
    loader = DataLoader(train_set, batch_size=cfg["batch_size"], shuffle=True, generator=torch.Generator().manual_seed(seed))
    model = GeoSFR(len(LAND_IDS)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["learning_rate"], weight_decay=cfg["weight_decay"])
    best, best_epoch, history = -np.inf, 0, []
    with publish_directory(run) as work:
        for epoch in range(1, (1 if smoke else cfg["epochs"]) + 1):
            totals = defaultdict(float)
            model.train()
            for batch in loader:
                optimizer.zero_grad(set_to_none=True)
                count = len(batch["row"])
                for start in range(0, count, cfg["microbatch"]):
                    part = {key: item[start:start + cfg["microbatch"]] for key, item in batch.items()}
                    inputs = move_batch(part, device)
                    components = losses(predict_core(model, inputs, device), inputs, cfg)
                    loss = sum(components.values())
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Nonfinite training loss at epoch {epoch}")
                    (loss * len(part["row"]) / count).backward()
                    for name, value in components.items():
                        totals[name] += value.detach().item() * len(part["row"])
                optimizer.step()
            _, land, building = mosaic(model, validation, device, cfg["microbatch"], include_features=False)
            scores = summarize(map_counts(None, land, building, validation))
            terms = [scores[key] for key in ("land_miou", "building_boundary_f1") if scores[key] is not None]
            if len(terms) != 2 and not smoke:
                raise ValueError("Validation requires both land-cover labels and building boundaries")
            score = float(np.mean(terms)) if terms else 0.0
            history.append(dict(epoch=epoch, **{key: value / len(train_set) for key, value in totals.items()},
                                val_land=scores["land_miou"], val_boundary=scores["building_boundary_f1"], score=score))
            print(f"seed={seed} epoch={epoch} validation={score:.5f}", flush=True)
            if score > best:
                best, best_epoch = score, epoch
                torch.save(dict(version=CHECKPOINT_VERSION, model=MODEL_NAME, seed=seed, epoch=epoch, state=model.state_dict(),
                                config=config, manifest=train_set.manifest), work / "checkpoint.pt")
            if epoch - best_epoch >= cfg["patience"]:
                break
        write_csv(work / "training.csv", history)
        write_json(work / "run.json", dict(model=MODEL_NAME, seed=seed, best_epoch=best_epoch, score=best,
                                          epochs=len(history), windows=len(train_set), smoke=smoke))
