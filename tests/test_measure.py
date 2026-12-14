import pytest

from modules.measure import line_from_lasso, line_length, pixel_mm

SPACING = {"pixel": [0.7422, 0.7422], "slice": 3.0}


def test_line_uses_first_and_last_point():
    line = line_from_lasso({"x": [10, 50, 100], "y": [20, 80, 20]}, (512, 512))
    assert line == {"x0": 10.0, "y0": 20.0, "x1": 100.0, "y1": 20.0}


def test_line_is_clamped_into_image():
    line = line_from_lasso({"x": [-5, 600], "y": [10, 10]}, (100, 512))
    assert line["x0"] == 0.0
    assert line["x1"] == 511.0


def test_click_without_drag_is_ignored():
    assert line_from_lasso({"x": [10, 10.3], "y": [10, 10.2]}, (512, 512)) is None
    assert line_from_lasso({"x": [10], "y": [10]}, (512, 512)) is None
    assert line_from_lasso({}, (512, 512)) is None


def test_axial_length_in_mm():
    line = {"x0": 0, "y0": 0, "x1": 100, "y1": 0}
    assert line_length(line, pixel_mm("axial", SPACING, (512, 512), 78)) == pytest.approx(74.22)


def test_coronal_vertical_uses_series_depth():
    # 78장 × 3mm = 234mm 를 화면 높이 315픽셀로 늘려 놓은 영상
    sx, sy = pixel_mm("coronal", SPACING, (315, 512), 78)
    assert sx == pytest.approx(0.7422)
    assert sy == pytest.approx(234 / 315)
    line = {"x0": 0, "y0": 0, "x1": 0, "y1": 315}
    assert line_length(line, (sx, sy)) == pytest.approx(234)


def test_without_spacing_length_is_pixels():
    assert pixel_mm("axial", None, (512, 512), 4) is None
    line = {"x0": 0, "y0": 0, "x1": 3, "y1": 4}
    assert line_length(line, None) == pytest.approx(5)
