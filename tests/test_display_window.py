import pytest

from modules.display_window import (
    DEFAULT_SAVED, gray_range, is_saved_window, preset_window, saved_window, stored_hu_range, window_text,
)

LUNG = {"center": -600, "width": 1500}


def test_saved_window_reads_case_or_falls_back():
    assert saved_window({"window_setting": {"center": 40, "width": 400}}) == {"center": 40.0, "width": 400.0}
    for case in ({}, {"window_setting": None}, {"window_setting": {"center": 0}},
                 {"window_setting": {"center": 0, "width": 0}}, {"window_setting": {"center": "x", "width": 1}}):
        assert saved_window(case) == DEFAULT_SAVED


def test_saved_preset_is_full_png_range():
    w = preset_window("saved", LUNG)
    assert gray_range(w["center"], w["width"], LUNG) == pytest.approx((0, 255))
    assert is_saved_window(w["center"], w["width"], LUNG)


def test_mediastinum_maps_into_upper_gray_values():
    w = preset_window("mediastinum", LUNG)
    zmin, zmax = gray_range(w["center"], w["width"], LUNG)
    # 폐 창(-1350~150 HU)으로 저장한 PNG에서 -160 HU는 약 202, 240 HU는 255를 넘는다
    assert zmin == pytest.approx((-160 + 1350) / 1500 * 255)
    assert zmax > 255


def test_narrow_window_increases_contrast():
    zmin, zmax = gray_range(-600, 750, LUNG)
    assert zmax - zmin == pytest.approx(127.5)


def test_bad_inputs():
    with pytest.raises(ValueError):
        preset_window("brain", LUNG)
    with pytest.raises(ValueError):
        gray_range(0, 0, LUNG)


def test_texts_and_ranges():
    assert window_text(-600, 1500) == "W 1500 / C -600"
    assert stored_hu_range(LUNG) == (-1350, 150)
