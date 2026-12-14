"""뷰어의 단면(횡단·관상·시상) 보기용 계산 (역할 C). Streamlit 없이 돌아간다."""
import math

import numpy as np

from modules.volume import PLANE_LABELS, PLANES, reslice

AXIAL_ONLY = ("axial",)
# 판독 화면 배치: 원본·결과 나란히(1×2) 또는 한 장 크게(1×1)
LAYOUTS = {"compare": "비교", "original": "원본", "result": "결과"}
SINGLE_PANEL_WIDTH = 1000
SINGLE_MAX_HEIGHT = 650  # 1×1에서 영상이 화면 높이를 넘지 않게


def case_spacing(case: dict) -> dict | None:
    """케이스 정보의 간격 값을 reslice용 {"pixel": [행 mm, 열 mm], "slice": mm}로 바꾼다. 없거나 잘못되면 None."""
    pixel = case.get("pixel_spacing_mm")
    slice_mm = case.get("slice_spacing_mm")
    if not isinstance(pixel, (list, tuple)) or len(pixel) != 2:
        return None
    values = [*pixel, slice_mm]
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) for v in values):
        return None
    if any(not math.isfinite(v) or v <= 0 for v in values):
        return None
    return {"pixel": [float(pixel[0]), float(pixel[1])], "slice": float(slice_mm)}


def available_planes(spacing: dict | None, n_slices: int) -> tuple[str, ...]:
    """간격 정보가 있고 슬라이스가 2장 이상일 때만 관상·시상면을 연다."""
    if spacing is None or n_slices < 2:
        return AXIAL_ONLY
    return PLANES


def start_position(plane: str, size: int) -> int:
    """슬라이더의 처음 위치(1부터). 가운데에서 시작해 처음부터 폐가 보이게 한다.

    시상면 가운데는 척추·심장이라 폐가 보이는 너비 1/3 지점에서 시작한다.
    """
    if plane == "sagittal":
        return size // 3 + 1
    return size // 2 + 1


def step_position(position: int, delta: int, size: int) -> int:
    """이전·다음 버튼으로 delta만큼 옮긴 위치. 1~size 밖으로 나가지 않는다."""
    return min(max(position + delta, 1), size)


def position_text(plane: str, position: int, size: int) -> str:
    """모서리·상태 표시줄에 쓰는 위치 글자."""
    if plane == "axial":
        return f"Img {position}/{size}"
    return f"{PLANE_LABELS[plane]} {position}/{size}"


def mask_slice(mask: np.ndarray | None, volume_shape: tuple, plane: str, index: int, spacing: dict) -> np.ndarray | None:
    """3차원 AI 마스크를 지금 보는 단면으로 자른다. 마스크가 없거나 시리즈와 크기가 다르면 None."""
    if mask is None or mask.shape != tuple(volume_shape):
        return None
    return reslice(mask, plane, index, spacing, is_mask=True)


def fit_roi(roi: dict, width: int, height: int) -> dict:
    """영상 크기가 바뀌어도 ROI가 영상 안에 들어오게 맞춘다. 크기를 먼저 줄이고, 그다음 위치를 안쪽으로 당긴다."""
    w = min(max(int(roi["w"]), 1), width)
    h = min(max(int(roi["h"]), 1), height)
    x = min(max(int(roi["x"]), 0), width - w)
    y = min(max(int(roi["y"]), 0), height - h)
    return {"x": x, "y": y, "w": w, "h": h}


def figure_height(shape: tuple, panel_width: int = 500, max_height: int | None = None) -> int:
    """그림 높이(px). 영상 한 칸이 panel_width 폭일 때 세로·가로 비율대로 높이를 정해 위아래 검은 띠를 줄인다."""
    height, width = shape[:2]
    value = round(panel_width * height / width)
    return value if max_height is None else min(value, max_height)


def compact_corners(plane: str, layout: str) -> bool:
    """관상·시상면 1×2는 칸 높이가 낮아 모서리 글자가 폐를 덮으므로 글자를 줄인다."""
    return plane != "axial" and layout == "compare"


def layout_height(layout: str, shape: tuple) -> int:
    """화면 배치별 그림 높이. 1×1은 한 칸이 그림 전체 폭이라 더 크게, 대신 화면 높이를 넘지 않게."""
    if layout == "compare":
        return figure_height(shape)
    return figure_height(shape, SINGLE_PANEL_WIDTH, SINGLE_MAX_HEIGHT)
