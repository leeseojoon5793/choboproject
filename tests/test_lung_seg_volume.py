import numpy as np
import pytest

import algorithms.lung_seg as lung_seg
from algorithms.lung_seg import (
    load_volume_mask,
    save_volume_mask,
    segment_volume,
)


def test_segment_volume_uses_full_volume(monkeypatch):
    seen = {}

    class FakeInferer:
        def apply(self, volume):
            seen["shape"] = volume.shape
            seen["dtype"] = volume.dtype
            seen["min"] = float(volume.min())

            return np.ones(volume.shape, dtype=np.uint8)

    monkeypatch.setattr(
        lung_seg,
        "_load_model",
        lambda: FakeInferer(),
    )

    volume = np.full((3, 8, 8), 255, dtype=np.uint8)
    mask = segment_volume(volume)

    assert seen["shape"] == (3, 8, 8)
    assert seen["dtype"] == np.float32
    assert seen["min"] == 150.0

    assert mask.shape == volume.shape
    assert mask.dtype == np.uint8
    assert np.all(mask == 1)


def test_segment_volume_rejects_invalid_input():
    with pytest.raises(TypeError):
        segment_volume([[1, 2], [3, 4]])

    with pytest.raises(ValueError):
        segment_volume(np.zeros((8, 8), dtype=np.uint8))

    with pytest.raises(ValueError):
        segment_volume(np.zeros((2, 8, 8), dtype=np.int64))

    with pytest.raises(ValueError):
        segment_volume(np.zeros((0, 8, 8), dtype=np.uint8))


def test_segment_volume_rejects_wrong_model_shape(monkeypatch):
    class FakeInferer:
        def apply(self, volume):
            return np.zeros((1, 8, 8), dtype=np.uint8)

    monkeypatch.setattr(
        lung_seg,
        "_load_model",
        lambda: FakeInferer(),
    )

    volume = np.zeros((3, 8, 8), dtype=np.uint8)

    with pytest.raises(ValueError):
        segment_volume(volume)


def test_save_and_load_volume_mask(tmp_path, monkeypatch):
    monkeypatch.setattr(
        lung_seg,
        "_mask_dir",
        lambda: tmp_path / "lung_masks",
    )

    mask = np.zeros((3, 8, 8), dtype=np.uint8)
    mask[:, 2:4, 2:4] = 1
    mask[:, 5:7, 5:7] = 2

    save_volume_mask("C002", mask)

    loaded = load_volume_mask("C002")

    assert loaded is not None
    assert loaded.shape == mask.shape
    assert loaded.dtype == np.uint8
    assert np.array_equal(loaded, mask)


def test_load_volume_mask_returns_none_when_missing(tmp_path, monkeypatch):
    monkeypatch.setattr(
        lung_seg,
        "_mask_dir",
        lambda: tmp_path / "lung_masks",
    )

    assert load_volume_mask("C999") is None


def test_save_volume_mask_rejects_invalid_input(tmp_path, monkeypatch):
    monkeypatch.setattr(
        lung_seg,
        "_mask_dir",
        lambda: tmp_path / "lung_masks",
    )

    with pytest.raises(TypeError):
        save_volume_mask("C002", [[1, 2], [3, 4]])

    with pytest.raises(ValueError):
        save_volume_mask(
            "C002",
            np.zeros((8, 8), dtype=np.uint8),
        )

    with pytest.raises(ValueError):
        save_volume_mask(
            "C002",
            np.zeros((2, 8, 8), dtype=np.float32),
        )


def test_save_volume_mask_rejects_invalid_case_id():
    mask = np.zeros((2, 8, 8), dtype=np.uint8)

    with pytest.raises(ValueError):
        save_volume_mask("../outside", mask)

    with pytest.raises(ValueError):
        save_volume_mask("", mask)

def test_segment_volume_takes_hu_directly(monkeypatch):
    seen = {}

    class FakeModel:
        def apply(self, volume):
            seen["min"], seen["max"] = float(volume.min()), float(volume.max())
            return np.ones(volume.shape, dtype=np.uint8)

    monkeypatch.setattr("algorithms.lung_seg._load_model", lambda: FakeModel())
    hu = np.full((2, 8, 8), -2000.0, dtype=np.float32)
    hu[0, 0, 0] = 3000.0
    segment_volume(hu)
    # 창에 잘리지 않은 HU가 그대로 모델에 들어간다
    assert seen == {"min": -2000.0, "max": 3000.0}
    with pytest.raises(ValueError, match="NaN"):
        segment_volume(np.full((2, 8, 8), np.nan, dtype=np.float32))
