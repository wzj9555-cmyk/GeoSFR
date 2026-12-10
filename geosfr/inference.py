"""Predict aligned cores and export 128-band 2.5 m feature rasters."""

from pathlib import Path

import numpy as np
import rasterio
import torch
from rasterio.transform import Affine
from rasterio.windows import Window

from .checkpoint import MODEL_NAME, restore
from .dataset import boundary_mask, input_window, repeat_cells
from .io import publish_file
from .model import CORE, FACTOR, HALO, WIDTH
from .spatial import read_tessera

CROP = slice(HALO * FACTOR, (HALO + CORE) * FACTOR)


def predict_core(model, batch, device):
    """Predict the central 80 m core with the surrounding window as context."""
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        features, land, building = model(batch["tessera"], batch["valid"], batch["fine_valid"])
    return tuple(value[:, CROP, CROP].float() for value in (features, land, building))


@torch.inference_mode()
def infer(config, run, output, device, window=None):
    model, state = restore(run, device)
    tessera, boundary = (Path(config["data"][key]).expanduser() for key in ("tessera", "boundary"))
    grid = read_tessera(tessera, boundary)
    shape = tuple(side * FACTOR for side in grid.valid.shape)
    transform = grid.transform @ Affine.scale(1 / FACTOR)
    mask = boundary_mask(boundary, shape, transform, grid.crs) & repeat_cells(grid.valid)
    row, col, height, width = window or (0, 0, *grid.valid.shape)
    if min(row, col) < 0 or min(height, width) < 1 or row + height > grid.valid.shape[0] or col + width > grid.valid.shape[1]:
        raise ValueError("Output window must lie inside the Tessera area")
    row, col, height, width = (value * FACTOR for value in (row, col, height, width))
    block = CORE * FACTOR
    positions = [(r, c) for r in range(row, row + height, block) for c in range(col, col + width, block)]
    with publish_file(output) as path:
        with rasterio.open(path, "w", driver="GTiff", height=height, width=width, count=WIDTH, dtype="float32",
                           crs=grid.crs, transform=transform @ Affine.translation(col, row), nodata=np.nan,
                           tiled=True, blockxsize=block, blockysize=block, compress="deflate", predictor=3,
                           BIGTIFF="YES") as raster:
            raster.update_tags(GEOSFR_MODEL=MODEL_NAME, GEOSFR_SEED=state["seed"])
            for r, c in positions:
                h, w = min(block, row + height - r), min(block, col + width - c)
                valid = mask[r:r + h, c:c + w]
                values = np.full((h, w, WIDTH), np.nan, dtype=np.float32)
                if valid.any():
                    data = input_window(grid.features, grid.valid, mask, r // FACTOR, c // FACTOR)
                    batch = {key: torch.as_tensor(item[None], device=device) for key, item in
                             zip(("tessera", "valid", "fine_valid"), data)}
                    result = predict_core(model, batch, device)[0][0, :h, :w].cpu().numpy()
                    values[valid] = result[valid]
                raster.write(values.transpose(2, 0, 1), window=Window(c - col, r - row, w, h))
