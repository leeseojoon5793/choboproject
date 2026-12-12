"""CT 영상 뷰어: 케이스·슬라이스·단면 선택, 원본·결과 비교, ROI 분석, AI 폐 분할, 처리 이력 (역할 C)."""
from functools import partial
import html
from pathlib import Path
import time

import numpy as np
import pandas as pd
import streamlit as st

from algorithms.auto_roi import find_flat_roi
from algorithms.hu_filters import domain_label, run_on_hu, supports_hu
from algorithms.lung_seg import ai_available, load_volume_mask, segment_lungs, segment_lungs_hu
from algorithms.otsu import otsu_value
from algorithms.registry import ALGORITHMS, run_algorithm, uses_quality_metrics
from modules.auth import require_login
from modules.case_service import list_visible_cases
from modules.cine import RESLICE_STEP, cine_frame_position, cine_start_frame, show_cine
from modules.case_selection import pick_case_id
from modules.recommend_handoff import HANDOFF_KEY, apply_filter_handoff, apply_slice_handoff
from modules.db import get_db_or_none
from modules import display_window as dw
from modules.lung_overlay import (
    LUNG_COLORS,
    lung_areas,
    lung_areas_cm2,
    lung_contours,
    lung_volumes_l,
)
from modules.ct_quant import axial_mip, laa_index, laa_text, roi_hu_stats, roi_hu_text, windowed_roi_hu_stats
from modules.dicom_io import apply_window, window_to_hu
from modules.image_source import (
    load_slice_hu, load_volume as load_volume_dicom, load_volume_hu as load_volume_hu_dicom, slice_info, slice_info_text,
)
from modules.paths import data_path
from modules.permissions import can_edit
from modules.plane_view import (
    LAYOUTS, available_planes, case_spacing, compact_corners, fit_roi, layout_height, mask_slice, position_text,
    start_position, step_position,
)
from modules.process_log import list_process_logs
from modules.result_image import save_processed_result
from modules.roi import roi_histogram, roi_stats
from modules.roi_state import (
    clear_roi,
    initialize_roi_state,
    is_roi_set,
    mark_roi_set,
)
from modules.slice_repository import list_slices
from modules.ui import format_time, status_text, user_label
from modules.measure import line_from_lasso, line_length, pixel_mm
from modules.viewer_figure import PANEL_BORDERS, build_compare_figure, build_single_figure, roi_from_box
from modules.volume import PLANE_LABELS, plane_size, reslice

FIGURE_KEY = "viewer_figure"
TOOLS = {"roi": "ROI 선택", "length": "길이 측정"}
LAYOUT_KEY = "viewer_layout"
WIN_CENTER_KEY = "viewer_win_center"
WIN_WIDTH_KEY = "viewer_win_width"
WIN_INVERT_KEY = "viewer_win_invert"
ROI_KEYS = ("x", "y", "w", "h")


@st.cache_data(show_spinner=False, max_entries=32)
def run_lung_seg(img: np.ndarray, center: float, width: float) -> tuple[np.ndarray, float]:
    """창을 적용한 8비트 영상(필터 결과) 분할. 같은 영상은 다시 계산하지 않도록 결과와 처음 잰 추론 시간(초)을 캐시한다."""
    start = time.perf_counter()
    mask = segment_lungs(img, center, width)
    return mask, time.perf_counter() - start


@st.cache_data(show_spinner=False, max_entries=32)
def run_lung_seg_hu(hu: np.ndarray) -> tuple[np.ndarray, float]:
    """원본 분할: DICOM HU를 창에 자르지 않고 그대로 모델에 넣는다."""
    start = time.perf_counter()
    mask = segment_lungs_hu(hu)
    return mask, time.perf_counter() - start


@st.cache_data(show_spinner=False, max_entries=32)
def load_hu(file_path: str) -> np.ndarray:
    """횡단면 한 장의 HU (DICOM)."""
    return load_slice_hu(file_path)


@st.cache_data(show_spinner=False, max_entries=64)
def load_info(file_path: str) -> dict:
    """슬라이스 촬영 정보 (헤더만 읽음)."""
    return slice_info(file_path)


@st.cache_data(show_spinner=False, max_entries=4)
def load_volume(file_paths: tuple[str, ...], center: float, width: float) -> np.ndarray:
    """관상·시상면용: 횡단면 DICOM을 번호 순서대로 쌓아 케이스 창으로 바꾼 8비트 볼륨."""
    return load_volume_dicom(file_paths, {"center": center, "width": width})


@st.cache_data(show_spinner=False, max_entries=2)
def load_hu_volume(file_paths: tuple[str, ...]) -> np.ndarray:
    """관상·시상면·MIP용 HU 볼륨. 메모리를 아끼려고 int16으로 둔다 (HU는 정수 범위)."""
    return np.clip(np.rint(load_volume_hu_dicom(file_paths)), -32768, 32767).astype(np.int16)


@st.cache_data(show_spinner=False, max_entries=4)
def load_cine_frames(
    file_paths: tuple[str, ...],
    plane: str,
    center: float,
    width: float,
    pixel_spacing: tuple[float, ...] = (),
    slice_spacing: float = 0.0,
) -> list[np.ndarray]:
    """시네 재생용 원본 프레임을 생성하고 캐시한다."""
    if plane == "axial":
        return [apply_window(load_hu(path), center, width) for path in file_paths]

    volume = load_volume(file_paths, center, width)
    spacing_info = {
        "pixel": list(pixel_spacing),
        "slice": slice_spacing,
    }

    total = plane_size(volume, plane)
    indices = list(range(0, total, RESLICE_STEP))
    if indices and indices[-1] != total - 1:
        indices.append(total - 1)

    return [
        np.asarray(reslice(volume, plane, i, spacing_info), dtype=np.uint8)
        for i in indices
    ]


@st.cache_data(show_spinner=False, max_entries=4, ttl=600)
def load_case_mask(case_id: str):
    """시리즈 전체를 미리 분할해 저장한 3차원 AI 마스크. 없으면 None."""
    return load_volume_mask(case_id)


def move_slice(slider_key: str, delta: int, size: int) -> None:
    """이전·다음 버튼. 슬라이더를 그린 뒤 같은 key 값을 바꾸면 에러가 나서 콜백에서 바꾼다."""
    st.session_state[slider_key] = step_position(st.session_state[slider_key], delta, size)


def follow_cine(player_key: str, slider_key: str, plane: str, size: int) -> None:
    """시네를 멈추거나 넘긴 프레임으로 슬라이스 위치를 옮긴다. 시네를 끄면 그 장면에서 이어 본다."""
    paused = (st.session_state.get(player_key) or {}).get("paused")
    if paused is not None:
        st.session_state[slider_key] = cine_frame_position(plane, int(paused), size)


def apply_window_preset(preset: str, saved: dict) -> None:
    """밝기·대비 프리셋 버튼. 슬라이더 key 값을 바꾸므로 콜백에서 바꾼다."""
    window = dw.preset_window(preset, saved)
    st.session_state[WIN_CENTER_KEY] = int(round(window["center"]))
    st.session_state[WIN_WIDTH_KEY] = int(round(window["width"]))


def mark_current_roi(case_id: str, plane: str) -> None:
    """숫자 입력으로 현재 케이스·단면의 ROI를 지정한다."""
    mark_roi_set(st.session_state, case_id, plane)


def clear_current_roi(case_id: str, plane: str) -> None:
    """현재 케이스·단면의 ROI를 지운다."""
    clear_roi(st.session_state, case_id, plane, ROI_KEYS)
    st.session_state.pop("viewer_roi_auto_error", None)


def auto_select_roi(original: np.ndarray, case_id: str, plane: str) -> None:
    """평탄 영역 자동 탐색 결과를 현재 ROI로 지정한다."""
    try:
        picked = find_flat_roi(original)
    except ValueError as exc:
        st.session_state["viewer_roi_auto_error"] = str(exc)
        return

    for key in ROI_KEYS:
        st.session_state[f"roi_{key}"] = picked[key]

    mark_roi_set(st.session_state, case_id, plane)
    st.session_state.pop("viewer_roi_auto_error", None)


uid, role = require_login()
db = get_db_or_none()

cases = list_visible_cases(db, role, uid)
if not cases:
    st.info("볼 수 있는 케이스가 없습니다.")
    st.stop()

left, right = st.columns([4, 1], gap="medium")

# ---------- 케이스 선택 (오른쪽) ----------
CASE_KEY = "viewer_case_id"
cases_by_id = {c["case_id"]: c for c in cases}

# 목록에서 "영상 보기"로 넘어오면 그 케이스를 고른다. 한 번 쓰고 지워서 이후 직접 고른 값은 유지한다
requested = st.session_state.pop("selected_case_id", None)
if requested is not None or st.session_state.get(CASE_KEY) not in cases_by_id:
    st.session_state[CASE_KEY] = pick_case_id(list(cases_by_id), requested)

with right:
    case_id = st.selectbox(
        "케이스", list(cases_by_id), key=CASE_KEY,
        format_func=lambda cid: f"{cid} · {cases_by_id[cid].get('title', '')} ({status_text(cases_by_id[cid].get('status'))})",
    )
case = cases_by_id[case_id]
# 필터 추천에서 "이 설정으로 영상 판독"으로 넘어온 값. 아래에서 멈추더라도 다음 케이스에 남지 않게 먼저 꺼낸다
handoff = st.session_state.pop(HANDOFF_KEY, None)
slices = list_slices(case["case_id"], firestore_client=db)
if not slices:
    right.info("이 케이스에 등록된 슬라이스가 없습니다.")
    st.stop()

# 넘겨받은 필터·세부 설정(과 슬라이스)을 위젯보다 먼저 넣는다
if handoff is not None:
    applied = apply_filter_handoff(st.session_state, handoff)
    if apply_slice_handoff(st.session_state, handoff, case_id, len(slices)):
        applied += f" · 슬라이스 {st.session_state[f'slice_{case_id}']}"
    st.toast(f"필터 추천 설정을 적용했습니다: {applied}", icon=":material/tune:")

# ---------- 단면 선택 (오른쪽) ----------
# 간격 정보(pixel_spacing_mm, slice_spacing_mm)가 있는 연속 시리즈만 관상·시상면을 연다
spacing = case_spacing(case)
planes = available_planes(spacing, len(slices))
with right:
    if len(planes) > 1:
        plane = st.radio(
            "단면", planes, format_func=PLANE_LABELS.get, horizontal=True, key=f"plane_{case['case_id']}",
        )
    else:
        plane = "axial"
        if len(slices) > 1 and spacing is None:
            st.caption("간격 정보가 없는 케이스는 횡단면만 볼 수 있습니다.")
    # 선택을 다시 눌러 해제하면 None이 와서 비교 화면으로 둔다
    layout = st.segmented_control(
        "화면 (1×2 / 1×1)", list(LAYOUTS), format_func=LAYOUTS.get, default="compare", key=LAYOUT_KEY,
    ) or "compare"
    tool = st.segmented_control(
        "마우스", list(TOOLS), format_func=TOOLS.get, default="roi", key="viewer_tool",
        help="길이 측정: 영상 위에서 시작점부터 끝점까지 끌면 두 점 사이 길이를 잽니다.",
    ) or "roi"
axial = plane == "axial"

# ---------- 밝기·대비 (표시 창, 오른쪽) ----------
# 화면 색 범위만 바꾼다. 필터·ROI 통계·화질 지표·저장 결과에는 영향이 없다
saved_win = dw.saved_window(case)
if dw.window_needs_reset(st.session_state, case_id, (WIN_CENTER_KEY, WIN_WIDTH_KEY)):
    # 케이스가 바뀌거나 다른 메뉴에 다녀와 슬라이더 값이 지워졌으면 저장 창에서 다시 시작한다.
    # 같은 케이스 안에서는 슬라이스·단면을 옮겨도 유지
    apply_window_preset("saved", saved_win)
    st.session_state["viewer_win_case"] = case_id
with right.expander("밝기·대비 (W/L)"):
    preset_cols = st.columns(len(dw.PRESETS))
    # 숫자 키 1~4로 바로 바꾼다 (판독 뷰어의 창 프리셋 키처럼)
    for number, (preset_col, (preset, spec)) in enumerate(zip(preset_cols, dw.PRESETS.items()), start=1):
        preset_col.button(
            spec["label"], key=f"viewer_win_{preset}", on_click=apply_window_preset, args=(preset, saved_win),
            width="stretch", shortcut=str(number), help=f"단축키 {number}",
        )
    st.slider("창 중심 C (HU)", *dw.CENTER_LIMITS, step=10, key=WIN_CENTER_KEY,
              help="낮추면 영상이 밝아지고, 높이면 어두워집니다.")
    st.slider("창 너비 W (HU)", *dw.WIDTH_LIMITS, step=10, key=WIN_WIDTH_KEY,
              help="좁히면 대비가 강해지고, 넓히면 더 넓은 범위가 보입니다.")
    st.checkbox("흑백 반전", key=WIN_INVERT_KEY)
    st.caption("단축키: 1 저장 창 · 2 폐 · 3 종격동 · 4 뼈 · ↑/↓ 이전·다음 슬라이스 · Home/End 처음·끝")
    stored_low, stored_high = dw.stored_hu_range(saved_win)
    st.caption(
        "원본(횡단·관상·시상면)은 DICOM의 HU를 그대로 그려 어떤 창이든 제대로 보입니다. "
        f"필터 결과는 저장 창({stored_low:.0f}~{stored_high:.0f} HU)으로 계산해서 그 밖은 흰색·검은색으로만 보입니다 "
        "(필터 세부 설정의 'HU에서 필터 적용'을 켜면 결과도 HU로 계산)."
    )
# ---------- MIP (오른쪽, 횡단면만) ----------
# 두께 안의 슬라이스에서 픽셀마다 가장 큰 HU만 남긴다. 결절·혈관이 이어져 보여 찾기 쉽다 (흉부 CT 판독에서 쓰는 보기)
mip_slab = 0
if axial:
    mip_possible = spacing is not None and len(slices) > 1
    with right.expander("MIP (최대값 투영)"):
        mip_slab = st.select_slider(
            "두께 (mm)", options=[0, 5, 10, 15, 20, 30], value=0, key=f"viewer_mip_{case_id}",
            disabled=not mip_possible, format_func=lambda v: "끔" if v == 0 else f"{v} mm",
        )
        if not mip_possible:
            st.caption("슬라이스 간격이 있는 연속 시리즈에서만 쓸 수 있습니다.")
        else:
            st.caption("MIP는 보기용이라 결과 저장·AI 분할은 끕니다.")
mip_on = mip_slab > 0
win_center = st.session_state[WIN_CENTER_KEY]
win_width = st.session_state[WIN_WIDTH_KEY]
win_invert = st.session_state.get(WIN_INVERT_KEY, False)
display_range = dw.hu_range(win_center, win_width)

# ---------- 왼쪽: 영상 → 슬라이스 이동 → 시네 → 상태 표시줄 순서로 자리 잡기 ----------
image_box = left.container()
nav_box = left.container()
cine_box = left.container()
status_box = left.container()
volume = None
if axial:
    n_positions = len(slices)
else:
    try:
        with st.spinner("시리즈를 불러오는 중입니다..."):
            # HU 볼륨에서 바로 단면을 잘라, 관상·시상면도 어떤 창으로든 값이 잘리지 않게 한다
            volume = load_hu_volume(tuple(s["file_path"] for s in slices))
    except (OSError, ValueError) as e:
        st.error(f"시리즈를 불러올 수 없습니다: {e}")
        st.stop()
    n_positions = plane_size(volume, plane)
if n_positions > 1:
    slider_key = f"slice_{case['case_id']}" if axial else f"slice_{case['case_id']}_{plane}"
    slider_label = "슬라이스" if axial else f"{PLANE_LABELS[plane]} 위치"
    # 값은 session_state로만 관리한다(이전·다음 버튼 콜백이 같은 key 값을 바꾸기 때문에 value=를 주지 않는다)
    if slider_key not in st.session_state:
        st.session_state[slider_key] = start_position(plane, n_positions)
    shown = st.session_state[slider_key]
    first_col, prev_col, slider_col, next_col, last_col = nav_box.columns([1, 1, 12, 1, 1], vertical_alignment="bottom")
    # 판독 뷰어처럼 키보드로 넘긴다 (↑/↓ 한 장, Home/End 처음·끝). 끝 위치에서는 버튼이 꺼져 키도 무시된다
    first_col.button(
        "⏮", key=f"{slider_key}_first", help="처음 (Home)", disabled=shown <= 1, shortcut="Home",
        on_click=move_slice, args=(slider_key, -n_positions, n_positions),
    )
    prev_col.button(
        "◀", key=f"{slider_key}_prev", help="이전 (↑)", disabled=shown <= 1, shortcut="Up",
        on_click=move_slice, args=(slider_key, -1, n_positions),
    )
    next_col.button(
        "▶", key=f"{slider_key}_next", help="다음 (↓)", disabled=shown >= n_positions, shortcut="Down",
        on_click=move_slice, args=(slider_key, 1, n_positions),
    )
    last_col.button(
        "⏭", key=f"{slider_key}_last", help="끝 (End)", disabled=shown >= n_positions, shortcut="End",
        on_click=move_slice, args=(slider_key, n_positions, n_positions),
    )
    position = slider_col.slider(slider_label, 1, n_positions, key=slider_key)
else:
    position = 1
index = position - 1

if axial:
    current = slices[index]
    image_id = current["image_id"]
    try:
        if mip_on:
            with st.spinner("MIP를 만드는 중입니다..."):
                volume_for_mip = load_hu_volume(tuple(s["file_path"] for s in slices))
            original_hu = axial_mip(volume_for_mip, index, mip_slab, spacing["slice"]).astype(np.float32)
        else:
            original_hu = load_hu(current["file_path"])
    except (OSError, ValueError) as e:
        st.error(f"영상을 열 수 없습니다: {e}")
        st.stop()
    # 필터·ROI·측정은 케이스 창으로 바꾼 8비트 영상을 그대로 쓴다 (예전 PNG와 같은 배열)
    original = apply_window(original_hu, saved_win["center"], saved_win["width"])
else:
    # 관상·시상면은 횡단면을 쌓아 다시 만든 화면이라 슬라이스 하나(image_id)에 묶이지 않는다
    image_id = None
    original_hu = reslice(volume, plane, index, spacing).astype(np.float32)
    original = apply_window(original_hu, saved_win["center"], saved_win["width"])
height, width = original.shape

# 케이스나 단면이 바뀌면 ROI를 해제한다. 슬라이스 이동은 같은 단면이므로 유지한다.
context_changed = initialize_roi_state(st.session_state, case_id, plane, ROI_KEYS)
if context_changed:
    st.session_state.pop("viewer_roi_auto_error", None)

# ---------- 필터 선택 (오른쪽) ----------
with right:
    key = st.selectbox("필터", list(ALGORITHMS), format_func=lambda k: ALGORITHMS[k]["label"], key="viewer_filter")
    params = {}
    with st.expander("필터 세부 설정"):
        for name, spec in ALGORITHMS[key]["params"].items():
            label = spec.get("label", name)
            # 기본값은 세션에 먼저 넣는다. 필터 추천에서 넘어온 값이 있으면 그 값을 그대로 쓴다
            st.session_state.setdefault(f"{key}_{name}", spec["default"])
            if isinstance(spec["default"], bool):
                params[name] = st.checkbox(label, key=f"{key}_{name}")
            else:
                params[name] = st.slider(
                    label, min_value=spec["min"], max_value=spec["max"], step=spec["step"], key=f"{key}_{name}",
                )
        # 선택 기능: 8비트 대신 DICOM HU에 바로 필터 적용. 기본은 8비트(실험 수치와 같은 방식)
        if not supports_hu(key):
            st.session_state["viewer_hu_filter"] = False  # 비활성화된 체크박스에 체크 표시가 남지 않게
        hu_domain = st.checkbox(
            "HU에서 필터 적용 (정밀)", key="viewer_hu_filter", disabled=not supports_hu(key),
            help="창으로 자르기 전의 HU에 필터를 적용합니다. 결과도 진짜 HU라 어떤 창으로 봐도 잘리지 않고, "
                 "잡음·LAA-950을 정확히 잽니다. 끄면 실험(PSNR 등)과 같은 8비트 처리입니다.",
        ) and supports_hu(key)

processed_hu = None
try:
    if hu_domain:
        processed_hu = run_on_hu(key, original_hu, params, saved_win)
        processed = apply_window(processed_hu, saved_win["center"], saved_win["width"])
    else:
        processed = run_algorithm(key, original, params)
except ValueError as e:
    st.error(str(e))
    st.stop()
# 이진화(Otsu) 결과는 0/255뿐이라 ROI 통계·화질 지표가 의미 없다
measurable = uses_quality_metrics(key)

# ---------- AI 폐 분할 (오른쪽) ----------
# 횡단면: 2차원 모델을 원본·결과에 바로 돌린다 (torch를 설치할 수 없는 환경에서는 끈다)
# 관상·시상면: 시리즈 전체를 미리 분할해 저장한 3차원 마스크를 지금 단면으로 잘라 원본 위에 그린다
# 이진화 결과(Otsu)는 어느 단면이든 대상이 아니다
ai_ready = ai_available()
mask_cut = None
if not axial:
    try:
        mask3d = load_case_mask(case["case_id"])
    except Exception:
        mask3d = None
    mask_cut = mask_slice(mask3d, volume.shape, plane, index, spacing)
ai_possible = measurable and not mip_on and (ai_ready if axial else mask_cut is not None)
with right:
    show_ai = st.checkbox(
        "AI 폐 분할", key="viewer_ai", disabled=not ai_possible,
        help="사전학습 모델(lungmask U-net R231)로 좌·우 폐를 찾아 윤곽선으로 표시합니다. "
             "관상·시상면은 시리즈 전체를 분할한 3차원 결과를 잘라서 보여 줍니다.",
    )
    if not measurable:
        st.caption("이진화 결과는 AI 분할 대상이 아닙니다.")
    elif axial and not ai_ready:
        st.caption("이 환경에서는 AI 분할을 쓸 수 없습니다.")
    elif not axial and mask_cut is None:
        st.caption("이 시리즈의 3차원 AI 결과가 아직 없습니다.")
show_ai = show_ai and ai_possible

contours = None
laa = None  # (원본, 결과) 폐기종 지표
areas = None
ai_seconds = None

if show_ai and not axial:
    # 3차원 마스크는 원본 시리즈로 계산한 것이라 원본 칸에만 그린다
    contours = (lung_contours(mask_cut), None)

    if mask3d is not None and mask3d.shape == volume.shape:
        # 전체 폐의 LAA-950 (시리즈 HU 전체)
        laa = (laa_index(volume, mask3d), None)
    if spacing is not None and mask3d is not None:
        areas = (lung_volumes_l(mask3d, spacing), None)
    else:
        areas = (lung_areas(mask_cut), None)

elif show_ai:
    try:
        with st.spinner("AI가 폐 영역을 찾는 중입니다..."):
            mask_before, sec_before = run_lung_seg_hu(original_hu)
            if processed_hu is not None:
                mask_after, sec_after = run_lung_seg_hu(processed_hu)
            else:
                mask_after, sec_after = run_lung_seg(processed, saved_win["center"], saved_win["width"])

    except Exception:
        status_box.warning("AI 분할을 실행하지 못했습니다. 잠시 후 다시 시도해 주세요.")

    else:
        contours = (
            lung_contours(mask_before),
            lung_contours(mask_after),
        )

        if spacing is not None:
            areas = (
                lung_areas_cm2(mask_before, spacing["pixel"]),
                lung_areas_cm2(mask_after, spacing["pixel"]),
            )
        else:
            areas = (
                lung_areas(mask_before),
                lung_areas(mask_after),
            )

        ai_seconds = (sec_before, sec_after)
        # 원본은 진짜 HU, 결과는 창 안의 HU로 되돌려 잰다 (폐 창 하한 -1350 HU라 -950 기준은 창 안에 있다)
        laa = (
            laa_index(original_hu, mask_before),
            laa_index(
                processed_hu if processed_hu is not None
                else window_to_hu(processed, saved_win["center"], saved_win["width"]),
                mask_after,
            ),
        )

# ---------- ROI: 영상 위 드래그 → 숫자 입력칸에 반영 ----------
selection = st.session_state.get(FIGURE_KEY)
try:
    boxes = selection["selection"]["box"]
except (KeyError, TypeError):
    boxes = []

if tool == "roi" and boxes and boxes[-1] != st.session_state.get("roi_box_used"):
    picked = roi_from_box(boxes[-1], original.shape)
    if picked is not None:
        for k in ROI_KEYS:
            st.session_state[f"roi_{k}"] = picked[k]
        mark_roi_set(st.session_state, case_id, plane)
    st.session_state["roi_box_used"] = boxes[-1]

# ---------- 길이 측정: 측정 모드에서 끈 경로의 시작점과 끝점 사이. 다른 영상으로 넘어가면 지운다 ----------
measure_at = (case["case_id"], plane, index)
try:
    lassos = selection["selection"]["lasso"]
except (KeyError, TypeError):
    lassos = []
if lassos and lassos[-1] != st.session_state.get("lasso_used"):
    st.session_state["lasso_used"] = lassos[-1]
    st.session_state["measure"] = (measure_at, line_from_lasso(lassos[-1], original.shape))
measured = st.session_state.get("measure")
line = measured[1] if measured and measured[0] == measure_at else None
length_text = ""
if line:
    mm = pixel_mm(plane, spacing, original.shape, len(slices))
    length_text = f"{line_length(line, mm):.1f} mm" if mm else f"{line_length(line, None):.0f} px"
    line = {**line, "text": length_text}

# ROI 좌표의 기본값은 입력칸 표시용일 뿐, ROI 지정 상태로 취급하지 않는다.
roi_size = min(64, width, height)
defaults = {"x": (width - roi_size) // 2, "y": (height - roi_size) // 2, "w": roi_size, "h": roi_size}
limits = {"x": (0, width - 1), "y": (0, height - 1), "w": (1, width), "h": (1, height)}

fitted = fit_roi(
    {k: st.session_state.get(f"roi_{k}", defaults[k]) for k in ROI_KEYS},
    width,
    height,
)
for k in ROI_KEYS:
    st.session_state.setdefault(f"roi_{k}", fitted[k])

if measurable:
    with right.expander("ROI 직접 입력 (픽셀)"):
        st.caption("영상 위 드래그: ROI 선택 · 휠: 확대·축소 · 더블클릭: 처음 크기로")
        names = {"x": "가로 시작", "y": "세로 시작", "w": "폭", "h": "높이"}
        for k in ROI_KEYS:
            low, high = limits[k]
            st.number_input(
                names[k],
                low,
                high,
                key=f"roi_{k}",
                on_change=mark_current_roi,
                args=(case_id, plane),
            )

    with right:
        st.button(
            "자동 ROI (평탄 영역)",
            key="viewer_auto_roi",
            on_click=auto_select_roi,
            args=(original, case_id, plane),
        )
        st.button(
            "ROI 지우기",
            key="viewer_clear_roi",
            on_click=clear_current_roi,
            args=(case_id, plane),
            disabled=not is_roi_set(st.session_state, case_id, plane),
        )

        auto_error = st.session_state.get("viewer_roi_auto_error")
        if auto_error:
            st.warning(f"자동 ROI를 찾지 못했습니다: {auto_error}")

roi = {k: int(st.session_state[f"roi_{k}"]) for k in ROI_KEYS}
roi_selected = is_roi_set(st.session_state, case_id, plane)

roi_ok = False
threshold = None
if measurable and roi_selected:
    try:
        before = roi_stats(original, roi)
        after = roi_stats(processed, roi)
        # 진짜 HU 통계: 평균 HU는 밀도, 표준편차 HU는 잡음 (CT 화질의 표준 지표)
        before_hu = roi_hu_stats(original_hu, roi)
        after_hu = (
            roi_hu_stats(processed_hu, roi) if processed_hu is not None
            else windowed_roi_hu_stats(processed, roi, saved_win)
        )
        roi_ok = True
    except ValueError as e:
        status_box.warning(f"ROI를 확인해 주세요: {e}")
elif key == "otsu":
    threshold = float(otsu_value(original))

# ---------- 영상 (왼쪽) ----------
short_name = ALGORITHMS[key]["label"].split(" (")[0]


def describe(specs, values):
    """화면에 보일 설정 글자. 참/거짓은 켬/끔으로."""
    parts = []
    for name, value in values.items():
        label = specs.get(name, {}).get("label", name)
        parts.append(f"{label} {('켬' if value else '끔') if isinstance(value, bool) else value}")
    return ", ".join(parts)


param_text = describe(ALGORITHMS[key]["params"], params)


def ai_legend(area, title="AI 폐 분할", unit="px"):
    """AI 결과 칸 왼쪽 아래 글자. 색 네모로 어느 폐인지 보여준다."""
    if unit == "px":
        right_value = f"{area['right']:,}"
        left_value = f"{area['left']:,}"
    else:
        right_value = f"{area['right']:.2f}"
        left_value = f"{area['left']:.2f}"

    return (
        f"{title}<br>"
        f"<span style='color:{LUNG_COLORS[1]}'>■</span> 오른쪽 {right_value} {unit}<br>"
        f"<span style='color:{LUNG_COLORS[2]}'>■</span> 왼쪽 {left_value} {unit}"
    )


def ai_status_text(area, title, unit):
    """모서리 대신 상태 줄에 쓰는 AI 결과. 상태 줄에는 색 네모를 못 그려서 색 이름을 쓴다."""
    if unit == "px":
        right_value, left_value = f"{area['right']:,}", f"{area['left']:,}"
    else:
        right_value, left_value = f"{area['right']:.2f}", f"{area['left']:.2f}"
    return f"{title}: 오른쪽(하늘색) {right_value} {unit} · 왼쪽(주황색) {left_value} {unit}"


# PACS처럼 영상 위 네 모서리에 검사·처리 정보를 깐다. 환자 정보는 쓰지 않고 케이스 ID만 쓴다
# 지금 화면에 쓰는 창. 저장 창과 다르면 표시만 바꾼 것이라 "표시"를 붙인다
window_text = dw.window_text(win_center, win_width) + (
    "" if dw.is_saved_window(win_center, win_width, saved_win) else " (표시)"
) + (" · 반전" if win_invert else "")
slice_text = position_text(plane, position, n_positions)
ai_title = "AI 폐 분할" if axial else "3D AI 폐 분할 (전체 부피)"
ai_unit = ("cm²" if spacing is not None else "px") if axial else ("L" if spacing is not None else "px")
# 관상·시상면 1×2는 칸이 낮아 모서리 글자가 폐를 덮는다. 케이스 ID만 남기고 AI 결과는 상태 줄로 옮긴다
compact = compact_corners(plane, layout)
ai_3d_shown = bool(areas) and not axial

if roi_ok:
    measure_text = f"잡음 {before_hu['std']:.1f} → {after_hu['std']:.1f} HU"
elif threshold is not None:
    measure_text = f"Otsu 임계값 {threshold:.0f}"
else:
    measure_text = ""

corners = (
    {
        "tl": html.escape(case["case_id"]) if compact else (
            f"{html.escape(case['case_id'])}<br>{html.escape(case.get('title', ''))}<br>"
            f"{html.escape(str(case.get('body_part', '-')))} · {case.get('slice_thickness_mm') or '-'} mm"
        ),
        "tr": f"{slice_text}<br>{f'MIP {mip_slab} mm' if mip_on else '원본'}",
        "bl": ai_legend(areas[0], ai_title, ai_unit) if areas and not compact else f"{width}×{height}",
        "br": window_text,
    },
    {
        "tl": f"{html.escape(short_name)}<br>{html.escape(param_text)}",
        "tr": f"{slice_text}<br>처리 결과" + (" (HU)" if processed_hu is not None else ""),
        # 3D 마스크는 원본 시리즈로 계산해서 결과 칸에는 윤곽선이 없다. 빠진 이유를 칸 안에 적는다
        "bl": "3D AI 결과는 원본 칸에만 표시" if ai_3d_shown else (
            ai_legend(areas[1], ai_title, ai_unit) if areas and areas[1] else ""
        ),
        "br": measure_text,
    },
)

fig_height = layout_height(layout, original.shape)

# ---------- 시네 재생 ----------
with cine_box:
    cine_enabled = st.checkbox(
        "시네 재생",
        key=f"cine_enabled_{case_id}_{plane}",
    )

    # 토글을 켠 경우에만 프레임을 생성한다. 플레이어는 아래에 따로 두지 않고 위쪽 영상 자리에 띄운다
    cine_playing = False
    if cine_enabled:
        st.caption("시네 재생 중에는 원본만 재생하고 ROI·길이 측정은 쉽니다. 멈춘 장면에서 끄면 그 슬라이스부터 이어 봅니다.")
        file_paths = tuple(s["file_path"] for s in slices)
        pixel_spacing = tuple(spacing["pixel"]) if spacing else ()
        slice_spacing = spacing["slice"] if spacing else 0.0

        try:
            with st.spinner("시네 프레임을 준비하는 중입니다..."):
                frames = load_cine_frames(
                    file_paths,
                    plane,
                    saved_win["center"],
                    saved_win["width"],
                    pixel_spacing,
                    slice_spacing,
                )
            # 판독 화면과 같은 창·반전으로 재생한다 (캐시된 원본 프레임은 그대로 두고 변환표만 적용)
            if not (dw.is_saved_window(win_center, win_width, saved_win) and not win_invert):
                lut = dw.display_lut(saved_win, win_center, win_width, win_invert)
                frames = [lut[frame] for frame in frames]

            player_key = f"cine_player_{case_id}_{plane}"
            with image_box:
                show_cine(
                    frames,
                    fps=10,
                    height=max(500, fig_height + 80),
                    start=cine_start_frame(plane, index, len(frames)),
                    key=player_key,
                    on_pause=(
                        partial(follow_cine, player_key, slider_key, plane, n_positions)
                        if n_positions > 1 else None
                    ),
                )
            cine_playing = True

        except (OSError, ValueError) as e:
            st.warning(f"시네 플레이어를 불러올 수 없습니다: {e}")

# 화면에는 HU로 되돌린 값을 그려서 마우스를 올리면 HU가 보이고, 창도 HU 그대로 쓴다 (계산은 모두 PNG 값으로 한다)
# 이진화 결과(0/255)는 HU가 아니고 창을 바꾸면 흰·검 두 값이 같이 사라질 수 있어 결과 칸은 그대로 둔다
# 횡단면 원본은 DICOM의 진짜 HU를 그린다: 뼈 창 등으로 바꿔도 저장 창 밖의 값이 잘리지 않고 보인다
shown_original = np.rint(original_hu).astype(np.int16) if original_hu is not None else dw.to_hu(original, saved_win)
if processed_hu is not None:
    shown_processed = np.rint(processed_hu).astype(np.int16)  # HU 처리 결과도 진짜 HU로 그린다
elif measurable:
    shown_processed = dw.to_hu(processed, saved_win)
else:
    shown_processed = processed
shown_images = (shown_original, shown_processed)
zranges = (display_range, display_range if measurable else None)
value_labels = ("HU", "HU" if measurable else "값")
if layout == "compare":
    fig = build_compare_figure(
        *shown_images, roi if roi_ok else None, contours=contours, corners=corners, height=fig_height,
        line=line, zranges=zranges, invert=win_invert, value_labels=value_labels,
    )
else:
    col = 0 if layout == "original" else 1
    fig = build_single_figure(
        shown_images[col], roi if roi_ok else None,
        contour=contours[col] if contours else None, corners=corners[col],
        border=PANEL_BORDERS[col], height=fig_height, line=line, zrange=zranges[col], invert=win_invert,
        value_label=value_labels[col],
    )
fig.update_layout(dragmode="lasso" if tool == "length" else "select")
if not cine_playing:
    image_box.plotly_chart(
        fig, key=FIGURE_KEY, on_select="rerun", selection_mode=("box", "lasso"),
        config={"scrollZoom": True, "displaylogo": False},
    )

# 영상 아래 상태 줄: ROI를 지정한 경우에만 ROI 수치와 AI 추론 시간을 표시한다.
status = []
if roi_ok:
    status.append(
        f"ROI {roi['w']}×{roi['h']} ({roi['x']}, {roi['y']}) · {roi_hu_text(before_hu, after_hu)}"
    )
if length_text:
    status.append(f"길이 {length_text}" + ("" if spacing else " (간격 정보 없음)"))
if compact and areas:
    status.append(ai_status_text(areas[0], ai_title, ai_unit))
if laa:
    status.append(("전체 폐 " if not axial else "") + laa_text(laa[0], laa[1]))
if ai_seconds:
    status.append(f"AI 추론 {ai_seconds[0]:.2f}s / {ai_seconds[1]:.2f}s")
if axial:
    # DICOM 헤더의 촬영 정보: 장비, 두께, 픽셀 간격, 위치
    try:
        status.insert(0, slice_info_text(load_info(current["file_path"])))
    except (OSError, ValueError):
        pass
if status:
    status_box.caption("  |  ".join(status))

if roi_ok:
    with left.expander("ROI 밝기 분포"):
        bins = 64
        hist_before, _ = roi_histogram(original, roi, bins=bins)
        hist_after, _ = roi_histogram(processed, roi, bins=bins)
        st.line_chart(
            pd.DataFrame({"원본": hist_before, "결과": hist_after}, index=np.arange(0, 256, 256 // bins))
        )

# ---------- 결과 저장 (오른쪽) ----------
with right:
    if not can_edit(role, uid, case):
        st.caption("이 케이스는 보기만 할 수 있습니다.")
    elif mip_on:
        st.button("이 결과 저장", disabled=True)
        st.caption("MIP는 여러 장을 합친 보기라 저장하지 않습니다. MIP를 끄고 저장해 주세요.")
    elif not axial:
        # 관상·시상면은 같은 케이스·필터로 언제든 다시 만들 수 있어서, 이력은 횡단면(image_id)에만 남긴다
        st.button("이 결과 저장", disabled=True)
        st.caption("관상·시상면 결과 저장은 지원하지 않습니다. 횡단면에서 저장해 주세요.")
    else:
        if measurable and not roi_selected:
            st.caption("ROI를 먼저 지정해 주세요 (드래그, 숫자 입력, 자동 ROI)")
        if st.button("이 결과 저장", disabled=measurable and not roi_ok):
            if measurable:
                metrics = {
                    "before": {k: float(v) for k, v in before.items()},
                    "after": {k: float(v) for k, v in after.items()},
                    "hu": {"before": before_hu, "after": after_hu},
                }
                metrics["domain"] = "hu" if processed_hu is not None else "8bit"
                if laa and laa[1] is not None:
                    metrics["laa950"] = {"before": laa[0]["total"], "after": laa[1]["total"]}
            else:
                metrics = {} if threshold is None else {"threshold": threshold}
            try:
                save_processed_result(
                    role, uid, case, image_id, key, ALGORITHMS[key]["version"],
                    params, roi if measurable else None, processed, metrics, firestore_client=db,
                    source_file=current["file_path"], result_hu=processed_hu,
                )
            except Exception as e:
                st.error(f"저장하지 못했습니다: {e}")
            else:
                st.success("처리 결과를 저장했습니다.")

# ---------- 이 슬라이스의 처리 이력 (아래) ----------
st.markdown("**처리 이력**")
logs = list_process_logs(image_id, firestore_client=db) if image_id else []
if image_id is None:
    st.caption("처리 이력은 횡단면 슬라이스마다 남습니다. 횡단면으로 바꾸면 볼 수 있습니다.")
elif not logs:
    st.caption("이 슬라이스에 저장된 처리 이력이 없습니다.")
else:
    rows = []
    for log in logs:
        algo = ALGORITHMS.get(log["algorithm"], {})
        specs = algo.get("params", {})
        std_after = log["metrics"].get("after", {}).get("std")
        hu_metrics = log["metrics"].get("hu") or {}
        noise_before = (hu_metrics.get("before") or {}).get("std")
        noise_after = (hu_metrics.get("after") or {}).get("std")
        laa_saved = log["metrics"].get("laa950") or {}
        rows.append({
            "시각": format_time(log["created_at"]),
            "필터": algo.get("label", log["algorithm"]),
            "설정": describe(specs, log["params"]),
            "ROI": "x{x} y{y} · {w}×{h}".format(**log["roi"]) if log.get("roi") else "-",
            "처리": domain_label(log["algorithm"], log["metrics"]),
            "결과 표준편차": None if std_after is None else round(std_after, 2),
            "잡음 (HU)": "-" if noise_after is None else f"{noise_before:.1f} → {noise_after:.1f}",
            "LAA-950 (%)": "-" if laa_saved.get("after") is None else f"{laa_saved['before']:.1f} → {laa_saved['after']:.1f}",
            "실행자": user_label(db, log["run_by"]),
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True)

    # 결과 DICOM 내려받기: 원본과 같은 검사(Study)·위치로 저장돼 다른 DICOM 뷰어(3D Slicer 등)에서 원본과 겹쳐 볼 수 있다
    downloadable = [
        (i, log) for i, log in enumerate(logs)
        if str(log.get("result_path", "")).endswith(".dcm") and data_path(log["result_path"]).exists()
    ]
    if downloadable:
        pick_col, button_col = st.columns([3, 1], vertical_alignment="bottom")
        chosen = pick_col.selectbox(
            "결과 DICOM 받기", downloadable,
            format_func=lambda item: f"{format_time(item[1]['created_at'])} · {rows[item[0]]['필터']}",
            key=f"viewer_download_{image_id}",
        )
        log = chosen[1]
        button_col.download_button(
            "내려받기", data=data_path(log["result_path"]).read_bytes(),
            file_name=Path(log["result_path"]).name, mime="application/dicom",
            key=f"viewer_download_btn_{image_id}",
        )

if axial and image_id is not None:
    # 원본 슬라이스도 받을 수 있다 (등록할 때 환자 정보를 지운 파일)
    try:
        original_bytes = data_path(current["file_path"]).read_bytes()
    except OSError:
        original_bytes = None
    if original_bytes:
        st.download_button(
            "원본 슬라이스 DICOM 받기", data=original_bytes, file_name=f"{image_id}.dcm", mime="application/dicom",
            key=f"viewer_download_original_{image_id}",
        )