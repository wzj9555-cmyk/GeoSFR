"""Raster registration, valid masks and spatially held-out splits."""

import json
from dataclasses import dataclass

import numpy as np
import rasterio
from rasterio import Affine
from rasterio.enums import MaskFlags
from rasterio.features import geometry_mask, geometry_window
from rasterio.windows import Window
from rasterio.warp import transform, transform_geom
from scipy.ndimage import map_coordinates

from .constants import TESSERA_DIM

SCALE = 10

TRAIN, VALIDATION, TEST = 1, 2, 3
SPLITS = {"train": TRAIN, "validation": VALIDATION, "test": TEST}
RATIOS = np.array([0.6, 0.2, 0.2])
PATCH = 14
CORE = 20
HALO = 6


@dataclass
class TesseraGrid:
    features: np.ndarray
    valid: np.ndarray
    boundary_1m: np.ndarray
    transform: Affine
    crs: rasterio.crs.CRS

    @property
    def fine_transform(self):
        return self.transform @ Affine.scale(1 / SCALE)


def read_tessera(path, boundary):
    features = json.loads(boundary.read_text(encoding="utf-8"))["features"]
    with rasterio.open(path) as source:
        affine = source.transform
        if (
            source.count != TESSERA_DIM or source.crs is None or not source.crs.is_projected
            or source.crs.linear_units_factor[1] != 1
            or not np.allclose((affine.a, affine.b, affine.d, affine.e), (10, 0, 0, -10))
        ):
            raise ValueError("Tessera must be a north-up 10 m projected raster with 128 bands")
        geometries = [
            transform_geom("OGC:CRS84", source.crs, feature["geometry"]) for feature in features
        ]
        window = geometry_window(source, geometries)
        affine = source.window_transform(window)
        data = source.read(window=window, masked=True, out_dtype="float32")
        _, height, width = data.shape
        inside = geometry_mask(geometries, (height, width), affine, invert=True)
        valid = inside & ~np.ma.getmaskarray(data).any(axis=0) & np.isfinite(data.data).all(axis=0)
        fine_affine = affine @ Affine.scale(1 / SCALE)
        fine_mask = geometry_mask(geometries, (height * SCALE, width * SCALE), fine_affine, invert=True)
        values = np.moveaxis(data.data, 0, -1).copy()
        values[~valid] = 0
        return TesseraGrid(values, valid, fine_mask, affine, source.crs)


def complete_cells(fine_mask):
    height, width = fine_mask.shape
    return fine_mask.reshape(height // SCALE, SCALE, width // SCALE, SCALE).all(axis=(1, 3))


def wgs84_to_gcj02(lon, lat):
    """Forward GCJ-02 mapping for mainland coordinates, used for inverse image sampling."""
    lon, lat = np.asarray(lon, dtype=np.float64), np.asarray(lat, dtype=np.float64)
    x, y = lon - 105, lat - 35
    pi, sin = np.pi, np.sin
    common = (20 * sin(6 * x * pi) + 20 * sin(2 * x * pi)) * 2 / 3
    dlat = (
        -100 + 2*x + 3*y + 0.2*y*y + 0.1*x*y + 0.2*np.sqrt(abs(x)) + common
        + (20*sin(y*pi) + 40*sin(y*pi/3)) * 2/3
        + (160*sin(y*pi/12) + 320*sin(y*pi/30)) * 2/3
    )
    dlon = (
        300 + x + 2*y + 0.1*x*x + 0.1*x*y + 0.1*np.sqrt(abs(x)) + common
        + (20*sin(x*pi) + 40*sin(x*pi/3)) * 2/3
        + (150*sin(x*pi/12) + 300*sin(x*pi/30)) * 2/3
    )
    radians = np.deg2rad(lat)
    eccentricity = 0.00669342162296594323
    magic = 1 - eccentricity * sin(radians)**2
    radius = 6378245 / np.sqrt(magic)
    return (
        lon + np.rad2deg(dlon / (radius * np.cos(radians))),
        lat + np.rad2deg(dlat / (radius * (1 - eccentricity) / magic)),
    )


class AerialReader:
    def __init__(self, source, grid, reference):
        if source.count != 3 or source.dtypes != ("uint8",) * 3 or source.crs is None:
            raise ValueError("Expected a georeferenced three-band uint8 RGB aerial raster")
        if reference not in ("gcj02", "wgs84"):
            raise ValueError("aerial_reference must be gcj02 or wgs84")
        if reference == "gcj02" and source.crs.to_epsg() != 4326:
            raise ValueError("GCJ-02 input must store longitude and latitude in an EPSG:4326 affine")
        self.source = source
        self.grid = grid
        self.reference = reference
        self.unmasked = all(MaskFlags.all_valid in flags for flags in source.mask_flag_enums)

    def source_pixels(self, x, y):
        x, y = np.broadcast_arrays(x, y)
        lon, lat = transform(self.grid.crs, self.source.crs, x.ravel(), y.ravel())
        if self.reference == "gcj02":
            lon, lat = wgs84_to_gcj02(lon, lat)
        col, row = (~self.source.transform) @ (np.asarray(lon), np.asarray(lat))
        # map_coordinates uses array indices with centers at integers.
        return (row.reshape(x.shape) - 0.5, col.reshape(x.shape) - 0.5)

    def sample(self, row_m, col_m, size, east_bounds=(-np.inf, np.inf)):
        """Sample a square window on the 1/14 m lattice in the Tessera CRS."""
        axis = (np.arange(size * PATCH) + 0.5) / PATCH
        x = self.grid.transform.c + col_m + axis
        y = self.grid.transform.f - row_m - axis
        source_rows, source_cols = self.source_pixels(x[None, :], y[:, None])
        source = self.source
        valid = (
            (source_rows >= 0) & (source_rows <= source.height - 1)
            & (source_cols >= 0) & (source_cols <= source.width - 1)
            & (x >= east_bounds[0]) & (x < east_bounds[1])
        )
        rgb = np.zeros((3, size * PATCH, size * PATCH), dtype=np.float32)
        if valid.any():
            sr, sc = source_rows[valid], source_cols[valid]
            r0, c0 = int(np.floor(sr.min())), int(np.floor(sc.min()))
            r1, c1 = int(np.ceil(sr.max())) + 1, int(np.ceil(sc.max())) + 1
            window = Window(c0, r0, c1 - c0, r1 - r0)
            tile = source.read(window=window)
            coordinates = (sr - r0, sc - c0)
            if not self.unmasked:
                full_support = (source.read_masks(window=window) != 0).all(axis=0)
                support = map_coordinates(full_support.astype(np.float32), coordinates, order=1)
                selected = support >= 1 - 1e-6
                valid[valid.copy()] = selected
                coordinates = (coordinates[0][selected], coordinates[1][selected])
            for output, band in zip(rgb, tile):
                values = map_coordinates(band, coordinates, order=1, output=np.float32)
                output[valid] = values / 255
        return rgb, valid

    def coverage(self, candidates):
        """Verify bilinear source support for candidate 10 m cells."""
        rows, cols = np.nonzero(candidates)
        offsets = np.array([0, SCALE, SCALE, 0, SCALE / 2])
        x = self.grid.transform.c + cols[:, None] * SCALE + offsets
        y = self.grid.transform.f - rows[:, None] * SCALE - offsets[[0, 0, 1, 1, 4]]
        rr, cc = self.source_pixels(x, y) if len(rows) else (x, y)
        # Shanghai's smooth local warp and wide source margin allow the corner fast path.
        safe = (
            (rr >= 2) & (rr <= self.source.height - 3)
            & (cc >= 2) & (cc <= self.source.width - 3)
        ).all(axis=1)
        result = candidates.copy()
        for row, col in zip(rows[~safe | (not self.unmasked)], cols[~safe | (not self.unmasked)]):
            _, valid = self.sample(int(row) * SCALE, int(col) * SCALE, SCALE)
            result[row, col] = valid.all()
        return result


def eastward_split(eligible):
    """Minimize squared ratio error over pairs of column edges with a 20 m guard."""
    width = eligible.shape[1]
    cumulative = np.r_[0, eligible.sum(axis=0).cumsum()]
    best = None
    for west in range(2, width - 3):
        eastern = np.arange(west + 3, width - 1)
        counts = np.stack((
            np.full(len(eastern), cumulative[west - 1]),
            cumulative[eastern - 1] - cumulative[west + 1],
            cumulative[-1] - cumulative[eastern + 1],
        ), axis=1)
        valid = (counts > 0).all(axis=1)
        if valid.any():
            counts, eastern = counts[valid], eastern[valid]
            errors = ((counts / counts.sum(axis=1, keepdims=True) - RATIOS)**2).sum(axis=1)
            index = int(errors.argmin())
            choice = (float(errors[index]), west, int(eastern[index]))
            best = choice if best is None else min(best, choice)
    if best is None:
        raise ValueError("Too few valid columns for three guarded spatial splits")
    _, west, east = best
    columns = np.zeros(width, dtype=np.uint8)
    columns[:west - 1] = TRAIN
    columns[west + 1 : east - 1] = VALIDATION
    columns[east + 1 :] = TEST
    return columns, (west, east)

