"""Extract spatially held-out DINOv2 supervision from registered aerial imagery."""

import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import rasterio
import torch

from .io import file_record, publish_directory, write_json
from .spatial import AerialReader, CORE, HALO, PATCH, SCALE, SPLITS, complete_cells, eastward_split, read_tessera

RGB_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)[:, None, None]
RGB_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)[:, None, None]
DINO_DIM = 384
POSITIONS = SCALE**2
CACHE_VERSION = 1


def data_paths(config):
    return {key: Path(config[key]).expanduser() for key in ("tessera", "aerial", "boundary", "dino")}


class DinoExtractor:
    def __init__(self, path, device):
        from transformers import Dinov2Model

        self.device = device
        self.model = Dinov2Model.from_pretrained(path, local_files_only=True).to(device).eval()
        self.model.requires_grad_(False)
        if (self.model.config.patch_size, self.model.config.hidden_size) != (PATCH, DINO_DIM):
            raise ValueError("DINO weights must be from ViT-S/14 with 384-dimensional patch tokens")

    @torch.inference_mode()
    def __call__(self, image):
        pixels = torch.from_numpy(image).unsqueeze(0).to(self.device)
        size = CORE + 2 * HALO
        tokens = self.model(pixel_values=pixels).last_hidden_state[:, 1:]
        patches = tokens.reshape(size, size, DINO_DIM)
        return patches[HALO : HALO + CORE, HALO : HALO + CORE].float().cpu().numpy()


def extract_features(centers, reader, extractor, cut_eastings, path):
    side = CORE // SCALE
    groups = defaultdict(list)
    for offset, (row, col, split) in enumerate(centers):
        groups[(int(split), int(row) // side, int(col) // side)].append((offset, row, col))

    features = np.lib.format.open_memmap(
        path, mode="w+", dtype=np.float16, shape=(len(centers), POSITIONS, DINO_DIM)
    )
    boundaries = (-np.inf, *cut_eastings, np.inf)
    for number, ((split, tile_row, tile_col), items) in enumerate(groups.items(), 1):
        row_m, col_m = tile_row * CORE, tile_col * CORE
        # A 1 m inset at each partition edge exceeds the source interpolation footprint.
        east_bounds = (boundaries[split - 1] + 1, boundaries[split] - 1)
        rgb, valid = reader.sample(row_m - HALO, col_m - HALO, CORE + 2 * HALO, east_bounds)
        normalized = (rgb - RGB_MEAN) / RGB_STD
        normalized[:, ~valid] = 0
        aligned = extractor(normalized)
        if not np.isfinite(aligned).all():
            raise FloatingPointError(f"Nonfinite DINO patch features in tile {(tile_row, tile_col)}")
        for offset, row, col in items:
            r, c = int(row) * SCALE - row_m, int(col) * SCALE - col_m
            rp, cp = (r + HALO) * PATCH, (c + HALO) * PATCH
            if not valid[rp : rp + SCALE * PATCH, cp : cp + SCALE * PATCH].all():
                raise ValueError(f"Incomplete aligned aerial support at Tessera cell {(row, col)}")
            features[offset] = aligned[r : r + SCALE, c : c + SCALE].reshape(POSITIONS, DINO_DIM)
        if number == len(groups) or number % 250 == 0:
            print(f"DINO tiles: {number}/{len(groups)}", flush=True)
    features.flush()


def prepare_teacher(config, destination, device):
    paths = data_paths(config["data"])
    grid = read_tessera(paths["tessera"], paths["boundary"])
    with rasterio.open(paths["aerial"]) as source:
        reader = AerialReader(source, grid, config["data"]["aerial_reference"])
        eligible = reader.coverage(grid.valid & complete_cells(grid.boundary_1m))
        columns, cuts = eastward_split(eligible)
        cuts_m = [grid.transform.c + col * SCALE for col in cuts]
        counts = {name: int((eligible & (columns == split)).sum()) for name, split in SPLITS.items()}
        rows, cols = np.nonzero(eligible & (columns != 0))
        centers = np.column_stack((rows, cols, columns[cols])).astype(np.int32)
        manifest = {
            "version": CACHE_VERSION,
            "sources": {key: file_record(paths[key]) for key in ("aerial", "tessera", "boundary")},
            "dino": {key: file_record(paths["dino"] / key) for key in ("config.json", "model.safetensors")},
            "aerial_reference": reader.reference,
            "shape_10m": list(grid.valid.shape),
            "crs": str(grid.crs),
            "transform_10m": list(grid.transform)[:6],
            "cut_columns": list(cuts),
            "cut_eastings_m": cuts_m,
            "excluded_guard_centers": int(eligible.sum()) - sum(counts.values()),
            "eligible_counts": counts,
            "cached_counts": {name: int((centers[:, 2] == split).sum()) for name, split in SPLITS.items()},
            "seed": config["seed"],
            "smoke": False,
        }
        with publish_directory(destination) as directory:
            extractor = DinoExtractor(paths["dino"], device)
            extract_features(centers, reader, extractor, cuts_m, directory / "dino.npy")
            np.save(directory / "tessera.npy", grid.features)
            np.save(directory / "valid.npy", grid.valid)
            np.save(directory / "columns.npy", columns)
            np.save(directory / "centers.npy", centers)
            write_json(directory / "manifest.json", manifest)
    print(json.dumps(manifest["eligible_counts"]), flush=True)
    return manifest


def read_teacher_manifest(cache):
    manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
    if manifest["version"] != CACHE_VERSION:
        raise ValueError("Incompatible DINO teacher cache")
    return manifest


def area_weights(factor):
    spacing = SCALE / factor
    fine = np.arange(factor)[:, None] * spacing
    source = np.arange(SCALE)[None, :]
    return (np.minimum(fine + spacing, source + 1) - np.maximum(fine, source)).clip(0) / spacing


def pool_teacher(source, destination, coarse_shape, factor):
    """Area-pool aligned 1 m tokens into fine pixels without crossing parent cells."""
    centers = np.load(source / "centers.npy", mmap_mode="r")
    dino = np.load(source / "dino.npy", mmap_mode="r")
    shape = (*(side * factor for side in coarse_shape), dino.shape[-1])
    output = np.lib.format.open_memmap(destination, mode="w+", dtype=np.float16, shape=shape)
    weights = area_weights(factor).astype(np.float32)
    offsets = np.arange(factor)
    for start in range(0, len(centers), 128):
        batch = slice(start, start + 128)
        rr, cc = centers[batch, :2].T
        tokens = dino[batch].astype(np.float32).reshape(len(rr), SCALE, SCALE, -1)
        pooled = np.einsum("ai,bijc,dj->badc", weights, tokens, weights, optimize=True)
        output[rr[:, None, None] * factor + offsets[None, :, None],
               cc[:, None, None] * factor + offsets[None, None, :]] = pooled
    valid = np.zeros(coarse_shape, dtype=bool)
    valid[centers[:, 0], centers[:, 1]] = True
    output.flush()
    return valid.repeat(factor, axis=0).repeat(factor, axis=1)
