"""Load SR25 RoPE checkpoints, including compatible version-one runs."""

import torch

from .dataset import LAND_IDS
from .model import GeoSFR

CHECKPOINT_VERSION = 2
MODEL_NAME = "sr25_rope"


def restore(run, device, *, manifest=None, seed=None):
    checkpoint = torch.load(run / "checkpoint.pt", map_location="cpu", weights_only=True)
    version = checkpoint["version"]
    if version == 1:
        compatible = (
            checkpoint.get("variant") == "maps_dino"
            and checkpoint["config"].get("residual_constraint") is None
        )
    else:
        compatible = version == CHECKPOINT_VERSION and checkpoint.get("model") == MODEL_NAME
    if not compatible:
        raise ValueError(f"Checkpoint does not contain the SR25 RoPE model: {run}")
    if manifest is not None and checkpoint["manifest"] != manifest:
        raise ValueError(f"Checkpoint and evaluation cache differ: {run}")
    if seed is not None and checkpoint["seed"] != seed:
        raise ValueError(f"Checkpoint seed differs from the requested seed: {run}")

    model = GeoSFR(len(LAND_IDS)).to(device)
    model.load_state_dict(checkpoint["state"])
    return model.eval(), checkpoint
