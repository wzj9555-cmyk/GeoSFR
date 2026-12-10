import csv
import json

import numpy as np
import rasterio
import yaml
from rasterio import Affine
from rasterio.warp import transform

from geosfr.cli import DEFAULT_CONFIG, main
from geosfr.model import WIDTH
from geosfr.teacher import DINO_DIM

CRS = "EPSG:32651"
GRID = Affine(10, 0, 367000, 0, -10, 3452000)


def write_raster(path, values, grid):
    count, height, width = values.shape
    with rasterio.open(path, "w", driver="GTiff", count=count, height=height, width=width,
                       dtype=values.dtype, crs=CRS, transform=grid) as raster:
        raster.write(values)


def rectangle(left, top, right, bottom, properties):
    ring = [(left, top), (right, top), (right, bottom), (left, bottom), (left, top)]
    x, y = zip(*(GRID @ point for point in ring))
    lon, lat = transform(CRS, "OGC:CRS84", list(x), list(y))
    return dict(type="Feature", properties=properties,
                geometry=dict(type="Polygon", coordinates=[list(zip(lon, lat))]))


def write_shapes(path, features):
    path.write_text(json.dumps(dict(type="FeatureCollection", features=features)), encoding="utf-8")


def test_review_workflow_on_synthetic_scene(tmp_path, monkeypatch):
    rng = np.random.default_rng(42)

    class SyntheticTeacher:
        def __init__(self, weights, device):
            assert weights.is_dir() and device.type == "cpu"

        def __call__(self, aerial):
            assert aerial.shape == (3, 448, 448) and np.isfinite(aerial).all()
            return rng.normal(size=(20, 20, DINO_DIM)).astype(np.float32)

    monkeypatch.setattr("geosfr.teacher.DinoExtractor", SyntheticTeacher)
    tessera, aerial, land = (tmp_path / f"{name}.tif" for name in ("tessera", "aerial", "land"))
    write_raster(tessera, rng.normal(size=(WIDTH, 2, 11)).astype(np.float32), GRID)
    write_raster(aerial, np.full((3, 60, 150), 100, dtype=np.uint8),
                 GRID @ Affine.translation(-2, -2) @ Affine.scale(0.1))
    write_raster(land, np.full((1, 8, 44), 4, dtype=np.uint8), GRID @ Affine.scale(0.25))

    boundary, buildings = (tmp_path / f"{name}.geojson" for name in ("boundary", "buildings"))
    write_shapes(boundary, [rectangle(-0.01, -0.01, 11.01, 2.01, {})])
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / "config.json").write_text("{}", encoding="utf-8")
    (weights / "model.safetensors").write_bytes(b"synthetic")

    options = yaml.safe_load(DEFAULT_CONFIG.read_text(encoding="utf-8"))
    options["data"] = dict(tessera=str(tessera), aerial=str(aerial), boundary=str(boundary),
                           dino=str(weights), land=str(land), buildings=str(buildings), aerial_reference="wgs84")
    options["training"].update(seeds=[42], epochs=1, batch_size=1, microbatch=1)
    config = tmp_path / "shanghai.yaml"
    config.write_text(yaml.safe_dump(options), encoding="utf-8")

    def run(*args):
        main(["--config", str(config), "--device", "cpu", *map(str, args)])

    teacher, cache, runs, results = (tmp_path / name for name in ("teacher", "cache", "runs", "results"))
    run("prepare-teacher", "--output", teacher)
    columns = np.load(teacher / "columns.npy")
    features = []
    for split in (1, 2, 3):
        col = np.flatnonzero(columns == split)[0]
        features.append(rectangle(col + 0.1, 0.1, col + 0.8, 0.8, {"height": split + 10}))
    write_shapes(buildings, features)

    run("prepare", "--teacher-cache", teacher, "--cache", cache)
    manifest = json.loads((teacher / "manifest.json").read_text(encoding="utf-8"))
    coarse_split = np.load(cache / "coarse_split.npy")
    for cut in manifest["cut_columns"]:
        assert not coarse_split[:, cut - 1:cut + 1].any()

    run("train", "--cache", cache, "--runs", runs, "--seed", 42)
    run("evaluate", "--cache", cache, "--runs", runs, "--output", results)
    output = tmp_path / "features.tif"
    run("infer", "--run", runs / "42", "--output", output, "--window", 0, 0, 2, 2)

    with (results / "metrics.csv").open(encoding="utf-8", newline="") as source:
        row, = list(csv.DictReader(source))
    assert row["seed"] == "42" and float(row["height_mae"]) >= 0
    assert (results / "height_predictions.csv").is_file()
    assert (results / "preview.npz").is_file()
    with rasterio.open(output) as raster:
        assert (raster.count, raster.height, raster.width) == (128, 8, 8)
        assert raster.crs.to_string() == CRS and raster.transform == GRID @ Affine.scale(0.25)
        assert np.isfinite(raster.read()).all()
