import math

import numpy as np
import pytest

from modules.plane_view import (
    LAYOUTS, available_planes, case_spacing, compact_corners, figure_height, fit_roi, layout_height, mask_slice, position_text,
    start_position, step_position,
)

SPACING = {"pixel": [0.7422, 0.7422], "slice": 3.0}


def test_case_spacing_reads_case_fields():
    case = {"pixel_spacing_mm": [0.7422, 0.7422], "slice_spacing_mm": 3.0}
    assert case_spacing(case) == SPACING


def test_case_spacing_accepts_int_and_tuple():
    assert case_spacing({"pixel_spacing_mm": (1, 1), "slice_spacing_mm": 2}) == {"pixel": [1.0, 1.0], "slice": 2.0}


@pytest.mark.parametrize("case", [
    {},
    {"pixel_spacing_mm": [0.7, 0.7]},
    {"slice_spacing_mm": 3.0},
    {"pixel_spacing_mm": [0.7], "slice_spacing_mm": 3.0},
    {"pixel_spacing_mm": "0.7", "slice_spacing_mm": 3.0},
    {"pixel_spacing_mm": [0.7, 0.7], "slice_spacing_mm": 0},
    {"pixel_spacing_mm": [0.7, -0.7], "slice_spacing_mm": 3.0},
    {"pixel_spacing_mm": [0.7, 0.7], "slice_spacing_mm": True},
    {"pixel_spacing_mm": [0.7, 0.7], "slice_spacing_mm": math.nan},
    {"pixel_spacing_mm": [0.7, 0.7], "slice_spacing_mm": "3"},
])
def test_case_spacing_missing_or_bad_is_none(case):
    assert case_spacing(case) is None


def test_planes_need_spacing_and_series():
    assert available_planes(None, 78) == ("axial",)
    assert available_planes(SPACING, 1) == ("axial",)
    assert available_planes(SPACING, 78) == ("axial", "coronal", "sagittal")


def test_start_position():
    assert start_position("axial", 78) == 40
    assert start_position("axial", 4) == 3
    assert start_position("axial", 1) == 1
    assert start_position("coronal", 512) == 257
    assert start_position("sagittal", 512) == 171


def test_position_text():
    assert position_text("axial", 3, 4) == "Img 3/4"
    assert position_text("coronal", 257, 512) == "관상면 257/512"
    assert position_text("sagittal", 171, 512) == "시상면 171/512"


def test_mask_slice_cuts_and_keeps_labels():
    mask = np.zeros((4, 6, 8), np.uint8)
    mask[1:3, :, :4] = 1
    mask[1:3, :, 4:] = 2
    cut = mask_slice(mask, (4, 6, 8), "coronal", 2, {"pixel": [0.5, 0.5], "slice": 2.0})
    assert cut.shape == (16, 8)
    assert set(np.unique(cut)) == {0, 1, 2}


def test_mask_slice_none_when_missing_or_wrong_shape():
    assert mask_slice(None, (4, 6, 8), "coronal", 0, SPACING) is None
    assert mask_slice(np.zeros((3, 6, 8), np.uint8), (4, 6, 8), "coronal", 0, SPACING) is None


def test_fit_roi_keeps_roi_inside_smaller_image():
    # 512×512에서 쓰던 ROI를 256×256 영상으로 가져오면 안쪽으로 당긴다
    assert fit_roi({"x": 224, "y": 224, "w": 64, "h": 64}, 256, 256) == {"x": 192, "y": 192, "w": 64, "h": 64}


def test_fit_roi_shrinks_roi_larger_than_image():
    assert fit_roi({"x": 10, "y": 0, "w": 400, "h": 400}, 512, 315) == {"x": 10, "y": 0, "w": 400, "h": 315}


def test_fit_roi_leaves_valid_roi_alone():
    roi = {"x": 100, "y": 50, "w": 64, "h": 64}
    assert fit_roi(roi, 512, 315) == roi


def test_fit_roi_fixes_negative_and_zero():
    assert fit_roi({"x": -5, "y": -1, "w": 0, "h": 0}, 256, 256) == {"x": 0, "y": 0, "w": 1, "h": 1}


def test_figure_height_follows_image_ratio():
    assert figure_height((512, 512)) == 500
    assert figure_height((315, 512)) == 308
    assert figure_height((256, 256)) == 500
    assert figure_height((315, 512), panel_width=400) == 246


def test_step_position_moves_one():
    assert step_position(40, 1, 78) == 41
    assert step_position(40, -1, 78) == 39


def test_step_position_stays_in_range():
    assert step_position(1, -1, 78) == 1
    assert step_position(78, 1, 78) == 78


def test_figure_height_max_height():
    assert figure_height((512, 512), panel_width=1000, max_height=650) == 650
    assert figure_height((315, 512), panel_width=1000, max_height=650) == 615


def test_layout_height():
    assert layout_height("compare", (512, 512)) == 500
    assert layout_height("compare", (315, 512)) == 308
    assert layout_height("original", (512, 512)) == 650
    assert layout_height("result", (315, 512)) == 615


def test_layouts_order():
    assert list(LAYOUTS) == ["compare", "original", "result"]


def test_compact_corners_only_for_reslice_compare():
    assert compact_corners("coronal", "compare")
    assert compact_corners("sagittal", "compare")
    assert not compact_corners("axial", "compare")
    assert not compact_corners("coronal", "original")
    assert not compact_corners("sagittal", "result")
