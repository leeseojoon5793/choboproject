import numpy as np
import pytest

from algorithms.hu_filters import domain_label, run_on_hu, supports_hu
from algorithms.registry import checked_params, run_algorithm
from modules.dicom_fake import phantom_hu
from modules.dicom_io import apply_window

HU = phantom_hu(96, noise=60, seed=4)


@pytest.mark.parametrize("ksize", [3, 5, 7])
def test_median_on_hu_equals_8bit_median(ksize):
    # 창 변환이 단조 함수라 '먼저 필터 후 창' == '먼저 창 후 필터' (Median)
    old = run_algorithm("median", apply_window(HU), {"ksize": ksize})
    new = apply_window(run_on_hu("median", HU, {"ksize": ksize}))
    assert np.array_equal(old, new)


def test_gaussian_and_bilateral_close_inside_window():
    lung = (HU > -1300) & (HU < 100)
    for key, params in (("gaussian", {"ksize": 5}), ("bilateral", {"d": 5, "sigma_color": 25, "sigma_space": 25})):
        old = run_algorithm(key, apply_window(HU), params).astype(int)
        new = apply_window(run_on_hu(key, HU, params)).astype(int)
        # 창 끝에 붙은 값(뼈 등)이 없는 안쪽에서는 거의 같다
        inner = lung & np.roll(lung, 3, 0) & np.roll(lung, -3, 0) & np.roll(lung, 3, 1) & np.roll(lung, -3, 1)
        assert np.abs(old - new)[inner].mean() < 1.0, key


def test_hu_result_keeps_values_outside_window():
    out = run_on_hu("median", HU, {"ksize": 3})
    assert out.dtype == np.float32 and out.max() > 500  # 척추(700 HU)가 살아 있음
    assert apply_window(out).max() == 255


def test_bilateral_sigma_scales_with_window():
    a = run_on_hu("bilateral", HU, {"sigma_color": 30}, {"center": -600, "width": 1500})
    b = run_on_hu("bilateral", HU, {"sigma_color": 30}, {"center": 40, "width": 400})
    assert not np.array_equal(a, b)  # 좁은 창이면 같은 단계가 더 작은 HU 차이


def test_rejects_otsu_bad_params_and_input():
    assert supports_hu("median") and not supports_hu("otsu")
    with pytest.raises(ValueError, match="지원하지"):
        run_on_hu("otsu", HU)
    with pytest.raises(ValueError):
        run_on_hu("median", HU, {"ksize": 4})
    with pytest.raises(ValueError):
        run_on_hu("median", np.zeros((2, 2, 2)))
    with pytest.raises(ValueError, match="NaN"):
        run_on_hu("gaussian", np.full((4, 4), np.nan))
    assert checked_params("median") == {"ksize": 3}


def test_domain_label_for_history():
    assert domain_label("median", {"domain": "hu"}) == "HU"
    assert domain_label("median", {"domain": "8bit"}) == "8비트"
    assert domain_label("gaussian", {}) == "8비트"  # 이 기능 이전 기록은 8비트 처리
    assert domain_label("otsu", {"threshold": 120}) == "-"
    assert domain_label("otsu", None) == "-"
