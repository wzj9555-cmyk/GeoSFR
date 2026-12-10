import json

import numpy as np
import pytest
import rasterio
import torch
from rasterio import Affine
from rasterio.warp import transform

from geosfr.checkpoint import restore
from geosfr.dataset import LAND_IDS
from geosfr.inference import infer
from geosfr.model import GeoSFR


def test_legacy_checkpoint_and_aligned_raster_export(tmp_path):
    model = GeoSFR(len(LAND_IDS))
    with torch.no_grad():
        model.refiner.residual.bias.fill_(2)
    crs = "EPSG:32651"
    affine = Affine(10, 0, 367000, 0, -10, 3452000)
    manifest = {"crs": crs}
    state = dict(version=1, variant="maps_dino", seed=42, config={}, manifest=manifest,
                 state=model.state_dict())
    checkpoint = tmp_path / "checkpoint.pt"
    torch.save(state, checkpoint)

    device = torch.device("cpu")
    restored, _ = restore(tmp_path, device, manifest=manifest, seed=42)
    torch.testing.assert_close(restored.refiner.residual.bias, model.refiner.residual.bias)
    with pytest.raises(ValueError, match="seed differs"):
        restore(tmp_path, device, seed=43)
    with pytest.raises(ValueError, match="evaluation cache differ"):
        restore(tmp_path, device, manifest={})
    for overrides in ({"variant": "maps"}, {"config": {"residual_constraint": "parent_mean_zero"}}):
        torch.save(state | overrides, checkpoint)
        with pytest.raises(ValueError, match="SR25 RoPE"):
            restore(tmp_path, device)
    torch.save(state, checkpoint)

    tessera = tmp_path / "tessera.tif"
    values = np.ones((128, 4, 4), dtype=np.float32)
    values[7, 2, 2] = -9999
    with rasterio.open(tessera, "w", driver="GTiff", count=128, height=4, width=4, dtype="float32",
                       crs=crs, transform=affine, nodata=-9999) as raster:
        raster.write(values)
    x, y = zip(*(affine @ point for point in [(0.1, 0.1), (3.9, 0.1), (3.9, 3.9), (0.1, 3.9), (0.1, 0.1)]))
    lon, lat = transform(crs, "OGC:CRS84", list(x), list(y))
    boundary = tmp_path / "aoi.geojson"
    boundary.write_text(json.dumps({
        "type": "FeatureCollection",
        "features": [{"type": "Feature", "geometry": {"type": "Polygon", "coordinates": [list(zip(lon, lat))]},
                      "properties": {}}],
    }), encoding="utf-8")

    output = tmp_path / "features.tif"
    infer({"data": {"tessera": str(tessera), "boundary": str(boundary)}},
          tmp_path, output, device, window=(1, 1, 2, 2))
    with rasterio.open(output) as raster:
        assert (raster.count, raster.height, raster.width) == (128, 8, 8)
        assert raster.transform == affine @ Affine.translation(1, 1) @ Affine.scale(0.25)
        assert raster.crs.to_string() == crs
        assert np.isnan(raster.nodata)
        features = raster.read()
        np.testing.assert_allclose(features[:, :4], 3.0)
        assert np.isnan(features[:, 4:, 4:]).all()
