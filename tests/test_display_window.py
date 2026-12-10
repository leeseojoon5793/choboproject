import numpy as np
import pytest

from modules import display_window as dw
from modules.display_window import (
    DEFAULT_SAVED, hu_range, is_saved_window, mean_hu, preset_window, saved_window, stored_hu_range, to_hu,
    window_text,
)

LUNG = {"center": -600, "width": 1500}


def test_saved_window_reads_case_or_falls_back():
    assert saved_window({"window_setting": {"center": 40, "width": 400}}) == {"center": 40.0, "width": 400.0}
    for case in ({}, {"window_setting": None}, {"window_setting": {"center": 0}},
                 {"window_setting": {"center": 0, "width": 0}}, {"window_setting": {"center": "x", "width": 1}}):
        assert saved_window(case) == DEFAULT_SAVED


def test_to_hu_maps_png_range_back_to_saved_window():
    img = np.array([[0, 255], [128, 64]], dtype=np.uint8)
    hu = to_hu(img, LUNG)
    assert hu.dtype == np.int16
    assert hu[0, 0] == -1350 and hu[0, 1] == 150
    assert hu[1, 0] == round(128 / 255 * 1500 - 1350)
    assert img.dtype == np.uint8 and img[0, 1] == 255  # 원본은 그대로


def test_saved_preset_covers_whole_png():
    w = preset_window("saved", LUNG)
    assert hu_range(w["center"], w["width"]) == stored_hu_range(LUNG) == (-1350, 150)
    assert is_saved_window(w["center"], w["width"], LUNG)


def test_presets_and_narrow_window():
    assert hu_range(**preset_window("mediastinum", LUNG)) == (-160, 240)
    assert hu_range(**preset_window("bone", LUNG)) == (-500, 1300)
    zmin, zmax = hu_range(-600, 750)
    assert zmax - zmin == 750


def test_mean_hu_matches_converted_pixels():
    img = np.array([[10, 20], [30, 250]], dtype=np.uint8)
    assert mean_hu(float(img.mean()), LUNG) == pytest.approx(float(img.astype(float).mean() * 1500 / 255 - 1350))


def test_bad_inputs():
    with pytest.raises(ValueError):
        preset_window("brain", LUNG)
    with pytest.raises(ValueError):
        hu_range(0, 0)


def test_window_text():
    assert window_text(-600, 1500) == "W 1500 / C -600"


def test_display_lut_matches_window():
    from modules.display_window import display_lut

    saved_lut = display_lut(LUNG, -600, 1500)
    assert np.abs(saved_lut.astype(int) - np.arange(256)).max() <= 1  # 저장 창이면 거의 그대로

    lut = display_lut(LUNG, 40, 400)  # 종격동: -160 HU 이하는 검정, 240 HU 이상은 흰색
    gray_at = lambda hu: int(round((hu + 1350) / 1500 * 255))
    assert lut[gray_at(-500)] == 0
    assert lut[255] == round((150 + 160) / 400 * 255)  # 저장 범위 끝(150 HU)
    assert lut.dtype == np.uint8 and lut.shape == (256,)

    inverted = display_lut(LUNG, 40, 400, invert=True)
    assert np.array_equal(inverted.astype(int), 255 - lut.astype(int))


def test_window_reset_when_case_changes_or_slider_value_dropped():
    keys = ("viewer_win_center", "viewer_win_width")
    state = {"viewer_win_case": "C001", "viewer_win_center": -600, "viewer_win_width": 1500}
    assert not dw.window_needs_reset(state, "C001", keys)  # 같은 케이스, 값 그대로 → 유지
    assert dw.window_needs_reset(state, "C002", keys)  # 케이스 바뀜
    del state["viewer_win_center"], state["viewer_win_width"]  # 다른 메뉴에 다녀오면 Streamlit이 지움
    assert dw.window_needs_reset(state, "C001", keys)


def test_window_survives_leaving_and_returning_streamlit():
    # 실제 Streamlit 동작으로 확인: 슬라이더를 안 그린 실행(다른 메뉴)이 끼면 값이 지워진다
    from streamlit.testing.v1 import AppTest

    def app():
        import streamlit as st
        from modules import display_window as dw
        if st.checkbox("다른 메뉴", key="away"):
            st.write("다른 메뉴")  # 판독 화면 슬라이더를 그리지 않는 실행
        else:
            if dw.window_needs_reset(st.session_state, "C001", ("c", "w")):
                st.session_state["c"], st.session_state["w"] = -600, 1500
                st.session_state["viewer_win_case"] = "C001"
            st.slider("C", -1500, 1500, step=10, key="c")
            st.slider("W", 10, 4000, step=10, key="w")

    at = AppTest.from_function(app).run()
    at.checkbox(key="away").check().run()
    at.checkbox(key="away").uncheck().run()
    assert (at.slider(key="c").value, at.slider(key="w").value) == (-600, 1500)
