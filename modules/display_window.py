"""판독 화면의 표시 창(밝기·대비) 계산. Streamlit 없이 돌아간다.

저장된 PNG는 등록할 때 정한 창(window_setting, 기본 폐 창 C -600 / W 1500)으로 HU를 0~255에 옮긴 영상이다.
화면에는 PNG 밝기를 HU로 되돌린 값을 그리고, HU 기준 창(center, width)을 그림의 색 범위(zmin, zmax)로 쓴다.
영상 값 자체는 바꾸지 않으므로 필터 처리, ROI 통계, 화질 지표, 저장 결과에는 영향이 없다.
"""
import math

import numpy as np

DEFAULT_SAVED = {"center": -600, "width": 1500}

# 판독에서 자주 쓰는 창 (HU). 저장 창은 PNG를 만들 때 쓴 창 그대로
PRESETS = {
    "saved": {"label": "저장 창", "center": None, "width": None},
    "lung": {"label": "폐", "center": -600, "width": 1500},
    "mediastinum": {"label": "종격동", "center": 40, "width": 400},
    "bone": {"label": "뼈", "center": 400, "width": 1800},
}
CENTER_LIMITS = (-1500, 1500)
WIDTH_LIMITS = (10, 4000)


def saved_window(case: dict) -> dict:
    """케이스 PNG가 저장된 창 {"center", "width"} (HU). 없거나 잘못되면 기본 폐 창."""
    window = case.get("window_setting") if isinstance(case, dict) else None
    try:
        center, width = float(window["center"]), float(window["width"])
    except (TypeError, KeyError, ValueError):
        return dict(DEFAULT_SAVED)
    if not (math.isfinite(center) and math.isfinite(width)) or width <= 0:
        return dict(DEFAULT_SAVED)
    return {"center": center, "width": width}


def preset_window(preset: str, saved: dict) -> dict:
    """프리셋 이름을 HU 창 {"center", "width"}로. "saved"는 저장 창 그대로."""
    if preset not in PRESETS:
        raise ValueError(f"없는 창 프리셋입니다: {preset}")
    spec = PRESETS[preset]
    if spec["center"] is None:
        return {"center": saved["center"], "width": saved["width"]}
    return {"center": spec["center"], "width": spec["width"]}


def to_hu(img, saved: dict):
    """PNG 밝기(0~255)를 저장 창으로 되돌린 HU 정수 배열. 화면 표시·마우스 값 확인용이고 계산에는 쓰지 않는다."""
    low = saved["center"] - saved["width"] / 2
    return np.rint(img.astype(np.float32) * (saved["width"] / 255) + low).astype(np.int16)


def mean_hu(mean_gray: float, saved: dict) -> float:
    """PNG 밝기 평균을 HU 평균으로 (밝기와 HU는 1차 관계라 평균도 그대로 옮겨진다)."""
    return mean_gray * saved["width"] / 255 + saved["center"] - saved["width"] / 2


def hu_range(center: float, width: float) -> tuple[float, float]:
    """HU 창 (중심, 너비)를 화면 색 범위 (zmin, zmax)로."""
    if width <= 0:
        raise ValueError("창 너비는 0보다 커야 합니다.")
    return center - width / 2, center + width / 2


def display_lut(saved: dict, center: float, width: float, invert: bool = False) -> np.ndarray:
    """PNG 밝기(0~255) → 화면 밝기(0~255) 변환표. 그림 대신 영상 자체를 만들어 보여 주는 곳(시네 재생)에서 쓴다."""
    zmin, zmax = hu_range(center, width)
    hu = to_hu(np.arange(256, dtype=np.uint8), saved).astype(np.float32)
    shown = np.clip((hu - zmin) / (zmax - zmin), 0, 1) * 255
    if invert:
        shown = 255 - shown
    return np.rint(shown).astype(np.uint8)


def stored_hu_range(saved: dict) -> tuple[float, float]:
    """저장된 PNG가 담고 있는 HU 범위. 이 밖의 값은 저장할 때 이미 잘려서 화면에서 되살릴 수 없다."""
    return saved["center"] - saved["width"] / 2, saved["center"] + saved["width"] / 2


def window_text(center: float, width: float) -> str:
    """영상 모서리에 쓰는 창 글자 (PACS 표기)."""
    return f"W {width:.0f} / C {center:.0f}"


def is_saved_window(center: float, width: float, saved: dict) -> bool:
    return math.isclose(center, saved["center"]) and math.isclose(width, saved["width"])


def window_needs_reset(state, case_id: str, keys) -> bool:
    """저장 창으로 다시 맞춰야 하면 True: 케이스가 바뀌었거나, 슬라이더 값(keys)이 세션에서 사라졌을 때.

    Streamlit은 다른 페이지에 다녀오면 그 페이지 위젯의 값을 지운다. 케이스 기록만 보고 건너뛰면
    슬라이더가 최솟값(C -1500 / W 10)으로 다시 만들어져 영상이 하얗게 보인다.
    """
    return state.get("viewer_win_case") != case_id or any(key not in state for key in keys)
