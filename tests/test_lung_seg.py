import numpy as np
import pytest

import algorithms.lung_seg as lung_seg
from algorithms.lung_seg import ai_available, mask_agreement, png_to_hu, segment_lungs


def test_png_to_hu_window_ends():
    img = np.array([[0, 255]], dtype=np.uint8)
    assert png_to_hu(img).tolist() == [[-1350.0, 150.0]]


def test_png_to_hu_rejects_color():
    with pytest.raises((TypeError, ValueError)):
        png_to_hu(np.zeros((4, 4, 3), np.uint8))


def test_segment_lungs_uses_hu_and_returns_uint8(monkeypatch):
    seen = {}

    class FakeInferer:
        def apply(self, volume):
            seen["shape"] = volume.shape
            seen["min"] = float(volume.min())
            return (volume > -1000).astype(np.int64)

    monkeypatch.setattr(lung_seg, "_load_model", lambda: FakeInferer())
    img = np.full((8, 8), 255, np.uint8)
    img[:4] = 0
    mask = segment_lungs(img)
    assert seen["shape"] == (1, 8, 8)
    assert seen["min"] == -1350.0
    assert mask.dtype == np.uint8 and mask.shape == (8, 8)
    assert mask[:4].sum() == 0 and mask[4:].all()


def test_mask_agreement_same():
    m = np.zeros((10, 10), np.uint8)
    m[2:5, 2:5] = 1
    m[6:9, 6:9] = 2
    assert mask_agreement(m, m) == {"dice": 1.0, "diff_pixels": 0, "diff_percent": 0.0}


def test_mask_agreement_counts_boundary_and_side():
    a = np.zeros((10, 10), np.uint8)
    a[0:4, 0:5] = 1  # 20픽셀
    b = a.copy()
    b[3, :] = 0       # 경계 5픽셀 누락
    b[0, 0] = 2       # 좌우 라벨만 다른 1픽셀
    res = mask_agreement(a, b)
    assert res["diff_pixels"] == 6
    assert res["dice"] == pytest.approx(2 * 15 / (20 + 15))
    assert res["diff_percent"] == pytest.approx(6.0)


def test_mask_agreement_empty_and_shape():
    z = np.zeros((5, 5), np.uint8)
    assert mask_agreement(z, z)["dice"] == 1.0
    with pytest.raises(ValueError):
        mask_agreement(z, np.zeros((5, 6), np.uint8))

def test_ai_available_false_without_lungmask(monkeypatch):
    monkeypatch.setattr(lung_seg.importlib.util, "find_spec", lambda name: None)
    assert ai_available() is False