"""Shared location queries and masked attention on the two spatial grids."""

import torch
from torch import nn
from torch.nn import functional as F

from .constants import TESSERA_DIM

FACTOR = 4
WINDOW = 16
CORE = 8
HALO = (WINDOW - CORE) // 2
FINE = WINDOW * FACTOR
HEADS = 8
WIDTH = TESSERA_DIM


def coordinates(side, spacing):
    axis = (torch.arange(side, dtype=torch.float32) + 0.5) * spacing
    return torch.stack(torch.meshgrid(axis, axis, indexing="ij"), dim=-1).reshape(-1, 2)


def rotary_angles(points):
    # Coordinates are in units of 10 m on both grids.
    frequencies = 10000 ** (-torch.arange(WIDTH // HEADS // 4) / (WIDTH // HEADS // 4))
    phase = (points[..., None] * frequencies).flatten(-2)
    return phase.cos(), phase.sin()


def rotate(x, angles):
    cosine, sine = (part.to(x.dtype) for part in angles)
    even, odd = x[..., ::2], x[..., 1::2]
    return torch.stack((even * cosine - odd * sine, even * sine + odd * cosine), dim=-1).flatten(-2)


def bilinear(tessera, valid):
    """Renormalize interpolation weights over valid coarse samples."""
    clean = tessera.masked_fill(~valid[..., None], 0).permute(0, 3, 1, 2)
    weights = F.interpolate(valid[:, None].float(), scale_factor=FACTOR, mode="bilinear", align_corners=False)
    output = F.interpolate(clean, scale_factor=FACTOR, mode="bilinear", align_corners=False)
    return (output / weights.clamp_min(1e-8)).permute(0, 2, 3, 1)


def neighborhood():
    axis = torch.arange(FINE)
    points = torch.stack(torch.meshgrid(axis, axis, indexing="ij"), dim=-1).reshape(-1, 2)
    offsets = coordinates(5, 1) - 2.5
    candidates = points[:, None, :] + offsets.to(torch.long)
    inside = ((candidates >= 0) & (candidates < FINE)).all(dim=-1)
    rows, cols = candidates.clamp(0, FINE - 1).unbind(dim=-1)
    return rows * FINE + cols, inside


class SpatialAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.query_norm = nn.LayerNorm(WIDTH)
        self.context_norm = nn.LayerNorm(WIDTH)
        self.query = nn.Linear(WIDTH, WIDTH)
        self.key_value = nn.Linear(WIDTH, WIDTH * 2)
        self.output = nn.Linear(WIDTH, WIDTH)
        self.ffn = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 256), nn.GELU(), nn.Linear(256, WIDTH))

    def forward(self, query, context, query_angles, context_angles, valid, local=None):
        batch, size, _ = query.shape
        q = self.query(self.query_norm(query)).unflatten(-1, (HEADS, -1)).transpose(1, 2)
        k, v = self.key_value(self.context_norm(context)).chunk(2, dim=-1)
        k, v = (x.unflatten(-1, (HEADS, -1)).transpose(1, 2) for x in (k, v))
        q, k = rotate(q, query_angles), rotate(k, context_angles)
        if local is None:
            read = F.scaled_dot_product_attention(q, k, v, attn_mask=valid[:, None, None, :])
        else:
            indices, inside = local
            mask = valid[:, indices] & inside
            # Each location has its own short key sequence. Flatten locations into the batch
            # for SDPA, while keeping slices small enough for the dense gather.
            slices = []
            for start in range(0, size, 1024):
                stop = min(start + 1024, size)
                index = indices[start:stop]
                selected = (x[:, :, index].transpose(1, 2).flatten(0, 1) for x in (k, v))
                queries = q[:, :, start:stop].transpose(1, 2).flatten(0, 1).unsqueeze(-2)
                weights = mask[:, start:stop].flatten(0, 1)[:, None, None, :]
                values = F.scaled_dot_product_attention(queries, *selected, attn_mask=weights)
                slices.append(values.squeeze(-2).reshape(batch, stop - start, WIDTH))
            read = torch.cat(slices, dim=1)
        if local is None:
            read = read.transpose(1, 2).reshape(batch, size, WIDTH)
        result = query + self.output(read)
        return result + self.ffn(result)


class Refiner(nn.Module):
    """Encode coarse tokens, read them with fine queries and decode local residuals."""

    def __init__(self):
        super().__init__()
        self.encoder = nn.ModuleList(SpatialAttention() for _ in range(4))
        self.read = SpatialAttention()
        self.decoder = nn.ModuleList(SpatialAttention() for _ in range(3))
        self.location = nn.Parameter(torch.empty(1, 1, WIDTH))
        nn.init.normal_(self.location, std=0.02)
        self.residual = nn.Linear(WIDTH, TESSERA_DIM)
        nn.init.zeros_(self.residual.weight)
        nn.init.zeros_(self.residual.bias)
        for name, side, spacing in (("coarse", WINDOW, 1), ("fine", FINE, 1 / FACTOR)):
            cosine, sine = rotary_angles(coordinates(side, spacing))
            self.register_buffer(f"{name}_cosine", cosine, persistent=False)
            self.register_buffer(f"{name}_sine", sine, persistent=False)
        indices, inside = neighborhood()
        self.register_buffer("indices", indices, persistent=False)
        self.register_buffer("inside", inside, persistent=False)

    def forward(self, tessera, valid, fine_valid):
        coarse_angles = self.coarse_cosine, self.coarse_sine
        fine_angles = self.fine_cosine, self.fine_sine
        coarse_mask, fine_mask = valid.flatten(1), fine_valid.flatten(1)
        context = tessera.masked_fill(~valid[..., None], 0).flatten(1, 2)
        for layer in self.encoder:
            context = layer(context, context, coarse_angles, coarse_angles, coarse_mask)
        query = self.location.expand(tessera.shape[0], FINE * FINE, -1)
        query = self.read(query, context, fine_angles, coarse_angles, coarse_mask)
        for layer in self.decoder:
            query = layer(query, query, fine_angles, fine_angles, fine_mask, (self.indices, self.inside))
        base = bilinear(tessera, valid)
        residual = self.residual(query).reshape_as(base)
        return base + residual.masked_fill(~fine_valid[..., None], 0)


class GeoSFR(nn.Module):
    """Refine Tessera features and predict the two map supervision targets."""

    def __init__(self, classes):
        super().__init__()
        self.refiner = Refiner()
        self.land = nn.Linear(TESSERA_DIM, classes)
        self.building = nn.Linear(TESSERA_DIM, 1)

    def forward(self, tessera, valid, fine_valid):
        features = self.refiner(tessera, valid, fine_valid)
        return features, self.land(features), self.building(features).squeeze(-1)
