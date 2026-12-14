import numpy as np
import pydicom
import pytest

from modules.ct_quant import (
    axial_mip, laa_index, laa_text, noise_change_percent, roi_hu_stats, roi_hu_text, scan_conditions,
    scan_conditions_text, slab_range, windowed_roi_hu_stats,
)
from modules.dicom_io import apply_window

ROI = {"x": 0, "y": 0, "w": 2, "h": 2}


def test_roi_hu_stats_real_values():
    hu = np.array([[-1000, -900], [-800, 2000]], dtype=np.float32)  # 창 밖(2000)도 그대로
    s = roi_hu_stats(hu, ROI)
    assert s["mean"] == pytest.approx(-175) and s["max"] == 2000 and s["min"] == -1000 and s["count"] == 4


def test_windowed_stats_back_to_hu():
    hu = np.array([[-900, -800], [-700, -600]], dtype=np.float32)
    s = windowed_roi_hu_stats(apply_window(hu), ROI)
    assert s["mean"] == pytest.approx(-750, abs=3)
    assert s["std"] == pytest.approx(np.std(hu), abs=3)


def test_noise_change_and_text():
    assert noise_change_percent(40, 20) == -50
    assert noise_change_percent(0, 5) is None
    before = {"mean": -852.4, "std": 41.2}
    after = {"mean": -850.0, "std": 18.0}
    assert roi_hu_text(before, after) == "평균 -852 → -850 HU · 잡음(SD) 41.2 → 18.0 HU (-56%)"
    assert roi_hu_text(before) == "평균 -852 HU · 잡음(SD) 41.2 HU"


def test_laa_index_counts_inside_lung_only():
    hu = np.array([[-1000, -900, -1000], [-960, -800, -2000]], dtype=np.float32)
    mask = np.array([[1, 1, 0], [2, 2, 0]], dtype=np.uint8)
    r = laa_index(hu, mask)
    assert r["total"] == 50.0 and r["right"] == 50.0 and r["left"] == 50.0
    assert r["lung_pixels"] == 4 and r["low_pixels"] == 2
    assert laa_text(r) == "LAA-950 50.0% (오른쪽 50.0 · 왼쪽 50.0)"
    assert laa_text(r, {**r, "total": 12.5}) == "LAA-950 50.0% → 12.5%"


def test_laa_index_3d_empty_and_shape():
    r = laa_index(np.zeros((2, 3, 3)), np.zeros((2, 3, 3), np.uint8))
    assert r["total"] is None and laa_text(r) == "LAA-950: 폐 영역 없음"
    with pytest.raises(ValueError, match="크기"):
        laa_index(np.zeros((3, 3)), np.zeros((3, 4), np.uint8))


def test_noise_raises_laa():
    # 잡음이 크면 -950 아래로 떨어지는 픽셀이 늘어 LAA가 부풀려진다 (저선량 CT의 알려진 문제)
    rng = np.random.default_rng(0)
    mask = np.ones((64, 64), np.uint8)
    clean = np.full((64, 64), -880.0)
    noisy = clean + rng.normal(0, 60, clean.shape)
    assert laa_index(clean, mask)["total"] == 0
    assert laa_index(noisy, mask)["total"] > 5


def test_scan_conditions_from_header():
    ds = pydicom.Dataset()
    ds.KVP = "120"
    ds.Exposure = "45"
    ds.CTDIvol = 1.234
    ds.ConvolutionKernel = "B30f"
    cond = scan_conditions(ds)
    assert cond == {"kvp": 120.0, "mas": 45.0, "ma": None, "ctdi_vol": 1.234, "kernel": "B30f"}
    assert scan_conditions_text(cond) == "120 kVp · 45 mAs · CTDIvol 1.23 mGy · 커널 B30f"


def test_scan_conditions_mas_from_current_and_time():
    ds = pydicom.Dataset()
    ds.XRayTubeCurrent = "100"
    ds.ExposureTime = "500"
    ds.ConvolutionKernel = ["B", "30f"]
    cond = scan_conditions(ds)
    assert cond["mas"] == 50.0 and cond["kernel"] == "B\\30f"
    assert scan_conditions_text(scan_conditions(pydicom.Dataset())) == ""


def test_slab_range_and_mip():
    assert slab_range(5, 10, 10, 2.5) == (3, 8)  # 10 mm / 2.5 mm = 4장 → 앞뒤 2장씩
    assert slab_range(0, 10, 10, 2.5) == (0, 3)  # 끝에서는 안쪽만
    assert slab_range(4, 10, 0, 1) == (4, 5)
    with pytest.raises(ValueError):
        slab_range(10, 10, 5, 1)
    with pytest.raises(ValueError):
        slab_range(1, 10, 5, 0)

    vol = np.full((5, 2, 2), -800.0)
    vol[1, 0, 0] = 300  # 근처 슬라이스의 작은 결절
    vol[4, 1, 1] = 500  # 두께 밖
    mip = axial_mip(vol, 2, 2, 1)
    assert mip[0, 0] == 300 and mip[1, 1] == -800
