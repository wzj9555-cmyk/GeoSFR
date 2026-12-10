import numpy as np
import pytest
import torch

from geosfr.dataset import input_window, origins
from geosfr.metrics import boundary_counts, height_predictions
from geosfr.model import FACTOR, Refiner, SpatialAttention, bilinear, coordinates, rotary_angles
from geosfr.teacher import area_weights, pool_teacher


def test_pixel_centers_and_exact_area_weights():
    torch.testing.assert_close(coordinates(64, 0.25)[[0, 65, -1]],
                               torch.tensor([[0.125, 0.125], [0.375, 0.375], [15.875, 15.875]]))
    weights = area_weights(FACTOR)
    np.testing.assert_allclose(weights[0, :4], [0.4, 0.4, 0.2, 0])
    np.testing.assert_allclose(weights[1, 2:6], [0.2, 0.4, 0.4, 0])
    np.testing.assert_allclose(weights.sum(axis=0), 0.4)


def test_common_coordinate_shift_and_mask():
    torch.manual_seed(3)
    layer = SpatialAttention().eval()
    q, k = torch.randn(1, 4, 128), torch.randn(1, 9, 128)
    fine, coarse = coordinates(2, 0.25), coordinates(3, 1)
    valid = torch.ones(1, 9, dtype=torch.bool)
    valid[:, 0] = False
    expected = layer(q, k, rotary_angles(fine), rotary_angles(coarse), valid)
    k[:, 0] += 1e3
    shift = torch.tensor([31., -12.])
    actual = layer(q, k, rotary_angles(fine + shift), rotary_angles(coarse + shift), valid)
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_refiner_initialization_and_fine_valid():
    model = Refiner().eval()
    tessera = torch.randn(1, 16, 16, 128)
    valid = torch.ones(1, 16, 16, dtype=torch.bool)
    valid[:, :, 0] = False
    tessera[:, :, 0] = torch.nan
    fine = valid.repeat_interleave(4, dim=1).repeat_interleave(4, dim=2)
    with torch.no_grad():
        initial = model(tessera, valid, fine)
        torch.testing.assert_close(initial, bilinear(tessera, valid), rtol=0, atol=0)
        model.residual.bias.fill_(1)
        change = model(tessera, valid, fine) - initial
    expected = fine[..., None].expand_as(change).float()
    torch.testing.assert_close(change, expected, atol=1e-6, rtol=0)
    torch.testing.assert_close(change[~fine], torch.zeros_like(change[~fine]))


@pytest.mark.parametrize("offset", [0, -4])
def test_window_context_covers_each_valid_pixel_once(offset):
    coarse = np.arange(13 * 18).reshape(13, 18)
    valid = np.ones_like(coarse, dtype=bool)
    valid[:, 1] = False
    fine = valid.repeat(4, 0).repeat(4, 1)
    count = np.zeros_like(valid, dtype=int)
    for row, col in origins(valid, 8, offset):
        values, flags, fine_flags = input_window(coarse, valid, fine, row, col)
        for i, j in np.argwhere(flags[4:12, 4:12]):
            assert values[i + 4, j + 4] == coarse[row + i, col + j]
            assert fine_flags[16 + 4 * i, 16 + 4 * j]
            count[row + i, col + j] += 1
    np.testing.assert_array_equal(count, valid)


def test_boundary_tolerance():
    prediction = np.zeros((9, 9), dtype=bool)
    reference = prediction.copy()
    prediction[4, 2:7] = True
    reference[5, 2:7] = True
    counts = boundary_counts(prediction, reference, np.ones_like(reference))
    assert all(mask.sum() == 5 for mask in counts)


def test_height_probe_uses_training_normalization():
    features = np.arange(1, 13)[:, None]
    records = [dict(split=(1 if x < 7 else 2 if x < 10 else 3), height=np.expm1(x / 10))
               for x in features[:, 0]]
    alpha, predicted = height_predictions(features, records)
    changed = [dict(item, height=1e6) if item["split"] == 3 else item for item in records]
    updated_alpha, updated = height_predictions(features, changed)
    assert updated_alpha == alpha
    np.testing.assert_array_equal(updated, predicted)



def test_pool_teacher_preserves_alignment_and_missing_parents(tmp_path):
    centers = np.array([[0, 1, 1], [1, 0, 2]], dtype=np.int32)
    values = np.arange(100, dtype=np.float16)
    np.save(tmp_path / "centers.npy", centers)
    np.save(tmp_path / "dino.npy", np.stack((values, values + 100))[..., None])
    output = tmp_path / "pooled.npy"
    valid = pool_teacher(tmp_path, output, (2, 2), FACTOR)
    expected = np.eye(2, dtype=bool)[:, ::-1].repeat(4, axis=0).repeat(4, axis=1)
    np.testing.assert_array_equal(valid, expected)
    pooled = np.load(output)
    np.testing.assert_allclose(pooled[0, 4, 0], 8.8, atol=0.004)
    np.testing.assert_allclose(pooled[4, 0, 0], 108.8, atol=0.032)
