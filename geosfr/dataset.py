"""Prepare Shanghai reference data on a common, split-aware 2.5 m grid."""

import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from rasterio.transform import Affine, array_bounds
from rasterio.warp import reproject, transform_bounds, transform_geom
from rasterio.windows import from_bounds
from torch.utils.data import Dataset

from .io import file_record, publish_directory, write_json
from .model import CORE, FACTOR, HALO, WINDOW
from .spatial import SPLITS
from .teacher import pool_teacher, read_teacher_manifest

LAND_IDS = (1, 2, 3, 4, 5, 6, 8, 9)
VERSION = 1


def repeat_cells(values):
    return np.repeat(np.repeat(values, FACTOR, axis=0), FACTOR, axis=1)


def boundary_mask(path, shape, transform, crs):
    features = json.loads(path.read_text(encoding="utf-8"))["features"]
    geometries = [transform_geom("OGC:CRS84", crs, item["geometry"]) for item in features]
    return geometry_mask(geometries, shape, transform, invert=True)


def land_labels(path, shape, transform, crs):
    # Warp each indicator separately to get the fraction covered by that class.
    fractions = np.zeros((len(LAND_IDS), *shape), dtype=np.float32)
    with rasterio.open(path) as source:
        bounds = transform_bounds(crs, source.crs, *array_bounds(*shape, transform))
        window = from_bounds(*bounds, source.transform)
        window = rasterio.windows.Window(
            np.floor(window.col_off) - 4, np.floor(window.row_off) - 4,
            np.ceil(window.width) + 10, np.ceil(window.height) + 10,
        )
        labels = source.read(1, window=window, boundless=True, fill_value=0, masked=True).filled(0)
        for index, label in enumerate(LAND_IDS):
            reproject(
                (labels == label).astype(np.float32), fractions[index],
                src_transform=source.window_transform(window), src_crs=source.crs,
                dst_transform=transform, dst_crs=crs, resampling=Resampling.average,
            )
    leading = fractions.argmax(axis=0).astype(np.int8)
    trusted = (fractions.sum(axis=0) >= 0.9) & (fractions.max(axis=0) >= 0.8)
    leading[~trusted] = -1
    return leading


def footprint_pixels(polygon, shape, transform):
    import shapely

    left, bottom, right, top = polygon.bounds
    inverse = ~transform
    col0, row0 = inverse @ (left, top)
    col1, row1 = inverse @ (right, bottom)
    rows = np.arange(max(0, int(np.floor(row0))), min(shape[0], int(np.ceil(row1))))
    cols = np.arange(max(0, int(np.floor(col0))), min(shape[1], int(np.ceil(col1))))
    rr, cc = (axis.ravel() for axis in np.meshgrid(rows, cols, indexing="ij"))
    left, top = transform @ (cc, rr)
    right, bottom = transform @ (cc + 1, rr + 1)
    overlap = shapely.area(shapely.intersection(polygon, shapely.box(left, bottom, right, top)))
    positive = overlap > 0
    return rr[positive], cc[positive], overlap[positive]


def buildings(path, shape, transform, crs, split):
    import shapely
    from shapely.geometry import shape as to_shape

    features = json.loads(path.read_text(encoding="utf-8"))["features"]
    polygons, records, indices, weights = [], [], [], []
    for index, item in enumerate(features):
        if not item["geometry"]:
            continue
        polygon = shapely.make_valid(to_shape(transform_geom("OGC:CRS84", crs, item["geometry"])))
        if polygon.is_empty or polygon.area == 0:
            continue
        polygons.append(polygon)
        rr, cc, area = footprint_pixels(polygon, shape, transform)
        partitions = np.unique(split[rr, cc])
        height = item["properties"].get("height")
        if len(partitions) == 1 and partitions[0] and area.sum() >= 0.999 * polygon.area and height is not None:
            height = float(height)
            if np.isfinite(height) and height > 0:
                records.append(dict(id=index, split=int(partitions[0]), height=height,
                                    area=float(polygon.area), start=len(indices), count=len(area),
                                    row=int(np.average(rr, weights=area)), col=int(np.average(cc, weights=area))))
                indices.extend((rr * shape[1] + cc).tolist())
                weights.extend(area.tolist())

    # Calculate union coverage exactly where multiple footprint polygons overlap.
    target = np.zeros(shape, dtype=np.float32)
    if polygons:
        union = shapely.union_all(polygons)
        for polygon in shapely.get_parts(union):
            if polygon.area:
                rr, cc, area = footprint_pixels(polygon, shape, transform)
                target[rr, cc] += area / abs(transform.a * transform.e)
    return target.clip(0, 1), records, np.asarray(indices, dtype=np.int32), np.asarray(weights, dtype=np.float32)


def label_blocks(valid, seed, fraction):
    block = 4 * FACTOR
    rows, cols = np.nonzero(valid)
    width = (valid.shape[1] + block - 1) // block
    blocks = np.unique(rows // block * width + cols // block)
    if not len(blocks) or not 0 < fraction <= 1:
        raise ValueError("Label sampling requires eligible training pixels and a fraction in (0, 1]")
    rng = np.random.default_rng(seed)
    selected = rng.choice(blocks, size=max(1, int(np.floor(len(blocks) * fraction + 0.5))), replace=False)
    supported = np.zeros(valid.shape, dtype=bool)
    supported[rows, cols] = np.isin(rows // block * width + cols // block, selected)
    return supported, selected.tolist()


def prepare(config, source, destination):
    """Align map labels and teacher tokens to the Tessera-derived fine grid."""
    paths = {key: Path(config["data"][key]).expanduser()
             for key in ("tessera", "boundary", "land", "buildings")}
    manifest = read_teacher_manifest(source)
    if manifest["smoke"]:
        raise ValueError("SR25 needs a complete DINO teacher cache")
    for key in ("tessera", "boundary"):
        if file_record(paths[key]) != manifest["sources"][key]:
            raise ValueError(f"{key} does not match the source cache")
    coarse = np.load(source / "valid.npy", mmap_mode="r")
    columns = np.load(source / "columns.npy", mmap_mode="r")
    coarse_split = coarse * columns
    shape = tuple(side * FACTOR for side in coarse.shape)
    transform = Affine(*manifest["transform_10m"]) @ Affine.scale(1 / FACTOR)
    crs = manifest["crs"]
    inside = boundary_mask(paths["boundary"], shape, transform, crs)
    fine_split = repeat_cells(coarse_split) * inside
    land = land_labels(paths["land"], shape, transform, crs)
    coverage, records, indices, weights = buildings(paths["buildings"], shape, transform, crs, fine_split)
    supported = (coverage > 0) | np.isin(land, [LAND_IDS.index(i) for i in (4, 5, 6)])
    labeled, blocks = label_blocks((fine_split == SPLITS["train"]) & ((land >= 0) | supported),
                                   config["training"]["label_seed"], config["training"]["label_fraction"])
    with publish_directory(destination) as work:
        dino_valid = pool_teacher(source, work / "dino.npy", coarse.shape, FACTOR)
        for name, values in dict(coarse_split=coarse_split, fine_split=fine_split, land=land, coverage=coverage,
                                 supported=supported, labeled=labeled, dino_valid=dino_valid).items():
            np.save(work / f"{name}.npy", values)
        np.savez(work / "footprints.npz", indices=indices, weights=weights)
        write_json(work / "buildings.json", records)
        write_json(work / "manifest.json", dict(
            version=VERSION, source_cache=str(source.resolve()), source_manifest=manifest,
            label_sources={key: file_record(paths[key]) for key in ("land", "buildings")},
            shape=list(shape), transform=list(transform)[:6], crs=crs, blocks=blocks,
            label_sampling={key: config["training"][key] for key in ("label_seed", "label_fraction")},
            splits={name: dict(pixels=int((fine_split == split).sum()),
                               land=int(((fine_split == split) & (land >= 0)).sum()),
                               footprint_pixels=int(((fine_split == split) & (coverage > 0)).sum()),
                               buildings=sum(item["split"] == split for item in records))
                    for name, split in SPLITS.items()},
        ))


def extract(array, row, col, size):
    result = np.zeros((size, size, *array.shape[2:]), dtype=array.dtype)
    top, left = max(row, 0), max(col, 0)
    bottom, right = min(row + size, array.shape[0]), min(col + size, array.shape[1])
    result[top - row:bottom - row, left - col:right - col] = array[top:bottom, left:right]
    return result


def origins(mask, stride, offset=0):
    return [(row, col) for row in range(offset, mask.shape[0], stride)
            for col in range(offset, mask.shape[1], stride)
            if mask[max(0, row):row + CORE, max(0, col):col + CORE].any()]


def input_window(tessera, valid, fine_valid, row, col):
    row, col = row - HALO, col - HALO
    return (extract(tessera, row, col, WINDOW), extract(valid, row, col, WINDOW),
            extract(fine_valid, row * FACTOR, col * FACTOR, WINDOW * FACTOR))


class Windows(Dataset):
    """Read split-masked context windows and their central supervision targets."""

    def __init__(self, cache, split, *, supervision=False, stride=None, offset=0, limit=None):
        self.manifest = json.loads((cache / "manifest.json").read_text(encoding="utf-8"))
        if self.manifest["version"] != VERSION:
            raise ValueError("Incompatible SR25 cache")
        source = Path(self.manifest["source_cache"])
        if read_teacher_manifest(source) != self.manifest["source_manifest"]:
            raise ValueError("DINO teacher cache has changed")
        self.tessera = np.load(source / "tessera.npy", mmap_mode="r")
        self.valid = self.load(cache, "coarse_split") == SPLITS[split]
        self.fine_valid = self.load(cache, "fine_split") == SPLITS[split]
        if stride is None:
            stride = 4 if split == "train" else CORE
        self.positions = origins(self.valid, stride, offset)[:limit]
        self.labels = self.load(cache, "labeled") & self.fine_valid if split == "train" else self.fine_valid
        self.land = self.load(cache, "land")
        self.coverage = self.load(cache, "coverage")
        self.supported = self.load(cache, "supported")
        self.dino = self.load(cache, "dino") if supervision else None
        self.dino_valid = self.load(cache, "dino_valid") if supervision else None

    @staticmethod
    def load(cache, name):
        return np.load(cache / f"{name}.npy", mmap_mode="r")

    def __len__(self):
        return len(self.positions)

    def __getitem__(self, index):
        row, col = self.positions[index]
        tessera, valid, fine_valid = input_window(self.tessera, self.valid, self.fine_valid, row, col)
        size = CORE * FACTOR
        row, col = row * FACTOR, col * FACTOR
        mask = extract(self.labels, row, col, size)
        land = extract(self.land, row, col, size)
        land[~mask] = -1
        data = dict(tessera=tessera, valid=valid, fine_valid=fine_valid, land=land,
                    coverage=extract(self.coverage, row, col, size),
                    supported=extract(self.supported, row, col, size) & mask, row=row, col=col)
        if self.dino is not None:
            data.update(dino=extract(self.dino, row, col, size).astype(np.float32),
                        dino_valid=extract(self.dino_valid, row, col, size))
        return data


def move_batch(batch, device):
    return {key: value.to(device) for key, value in batch.items() if key not in ("row", "col")}
