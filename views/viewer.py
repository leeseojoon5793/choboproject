"""CT 영상 뷰어: 케이스·슬라이스 선택, 원본·결과 비교, ROI 분석, AI 폐 분할, 처리 이력 (역할 C)."""
import html
import time

import numpy as np
import pandas as pd
import streamlit as st
from PIL import Image

from algorithms.lung_seg import ai_available, segment_lungs
from algorithms.otsu import otsu_value
from algorithms.registry import ALGORITHMS, run_algorithm, uses_quality_metrics
from modules.auth import require_login
from modules.case_service import list_visible_cases
from modules.case_selection import pick_case_id
from modules.db import get_db_or_none
from modules.lung_overlay import LUNG_COLORS, lung_areas, lung_contours
from modules.paths import data_path
from modules.permissions import can_edit
from modules.process_log import list_process_logs
from modules.result_image import save_processed_result
from modules.roi import roi_histogram, roi_stats
from modules.slice_repository import list_slices
from modules.ui import format_time, status_text, user_label
from modules.viewer_figure import build_compare_figure, roi_from_box

FIGURE_KEY = "viewer_figure"
ROI_KEYS = ("x", "y", "w", "h")


@st.cache_data(show_spinner=False, max_entries=32)
def run_lung_seg(img: np.ndarray) -> tuple[np.ndarray, float]:
    """같은 영상은 다시 계산하지 않도록 결과와 처음 잰 추론 시간(초)을 캐시한다."""
    start = time.perf_counter()
    mask = segment_lungs(img)
    return mask, time.perf_counter() - start


uid, role = require_login()
db = get_db_or_none()

cases = list_visible_cases(db, role, uid)
if not cases:
    st.info("볼 수 있는 케이스가 없습니다.")
    st.stop()

left, right = st.columns([3, 1], gap="medium")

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
slices = list_slices(case["case_id"], firestore_client=db)
if not slices:
    right.info("이 케이스에 등록된 슬라이스가 없습니다.")
    st.stop()

# ---------- 왼쪽: 영상 → 상태 표시줄 → 슬라이스 슬라이더 순서로 자리 잡기 ----------
image_box = left.container()
status_box = left.container()
if len(slices) > 1:
    position = left.slider("슬라이스", 1, len(slices), 1, key=f"slice_{case['case_id']}")
else:
    position = 1
current = slices[position - 1]
image_id = current["image_id"]

try:
    original = np.array(Image.open(data_path(current["file_path"])).convert("L"))
except (OSError, ValueError) as e:
    st.error(f"영상을 열 수 없습니다: {e}")
    st.stop()
height, width = original.shape

# ---------- 필터 선택 (오른쪽) ----------
with right:
    key = st.selectbox("필터", list(ALGORITHMS), format_func=lambda k: ALGORITHMS[k]["label"])
    params = {}
    with st.expander("필터 세부 설정"):
        for name, spec in ALGORITHMS[key]["params"].items():
            label = spec.get("label", name)
            if isinstance(spec["default"], bool):
                params[name] = st.checkbox(label, value=spec["default"], key=f"{key}_{name}")
            else:
                params[name] = st.slider(
                    label, min_value=spec["min"], max_value=spec["max"],
                    value=spec["default"], step=spec["step"], key=f"{key}_{name}",
                )

try:
    processed = run_algorithm(key, original, params)
except ValueError as e:
    st.error(str(e))
    st.stop()
# 이진화(Otsu) 결과는 0/255뿐이라 ROI 통계·화질 지표가 의미 없다
measurable = uses_quality_metrics(key)

# ---------- AI 폐 분할 (오른쪽) ----------
# torch를 설치할 수 없는 환경(macOS 13 등)과 이진화 결과(Otsu)에서는 끈다
ai_ready = ai_available()
with right:
    show_ai = st.checkbox(
        "AI 폐 분할", key="viewer_ai", disabled=not (ai_ready and measurable),
        help="사전학습 모델(lungmask U-net R231)로 좌·우 폐를 찾아 윤곽선으로 표시합니다.",
    )
    if not ai_ready:
        st.caption("이 환경에서는 AI 분할을 쓸 수 없습니다.")
    elif not measurable:
        st.caption("이진화 결과는 AI 분할 대상이 아닙니다.")
show_ai = show_ai and ai_ready and measurable

contours = None
areas = None
ai_seconds = None
if show_ai:
    try:
        with st.spinner("AI가 폐 영역을 찾는 중입니다..."):
            mask_before, sec_before = run_lung_seg(original)
            mask_after, sec_after = run_lung_seg(processed)
    except Exception:
        status_box.warning("AI 분할을 실행하지 못했습니다. 잠시 후 다시 시도해 주세요.")
    else:
        contours = (lung_contours(mask_before), lung_contours(mask_after))
        areas = (lung_areas(mask_before), lung_areas(mask_after))
        ai_seconds = (sec_before, sec_after)

# ---------- ROI: 영상 위 드래그 → 숫자 입력칸에 반영 ----------
selection = st.session_state.get(FIGURE_KEY)
try:
    boxes = selection["selection"]["box"]
except (KeyError, TypeError):
    boxes = []
if boxes and boxes[-1] != st.session_state.get("roi_box_used"):
    picked = roi_from_box(boxes[-1], original.shape)
    if picked is not None:
        for k in ROI_KEYS:
            st.session_state[f"roi_{k}"] = picked[k]
    st.session_state["roi_box_used"] = boxes[-1]

# 처음 열 때는 가운데 64픽셀, 다른 크기 영상으로 바뀌면 범위 안으로 맞춘다
size = min(64, width, height)
defaults = {"x": (width - size) // 2, "y": (height - size) // 2, "w": size, "h": size}
limits = {"x": (0, width - 1), "y": (0, height - 1), "w": (1, width), "h": (1, height)}
for k in ROI_KEYS:
    low, high = limits[k]
    st.session_state[f"roi_{k}"] = min(max(st.session_state.get(f"roi_{k}", defaults[k]), low), high)

if measurable:
    with right.expander("ROI 직접 입력 (픽셀)"):
        names = {"x": "가로 시작", "y": "세로 시작", "w": "폭", "h": "높이"}
        for k in ROI_KEYS:
            low, high = limits[k]
            st.number_input(names[k], low, high, key=f"roi_{k}")
roi = {k: int(st.session_state[f"roi_{k}"]) for k in ROI_KEYS}

roi_ok = False
threshold = None
if measurable:
    try:
        before = roi_stats(original, roi)
        after = roi_stats(processed, roi)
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


def ai_legend(area):
    """AI 결과 칸 왼쪽 아래 글자. 색 네모로 어느 윤곽선이 어느 폐인지 보여준다."""
    return (
        "AI 폐 분할<br>"
        f"<span style='color:{LUNG_COLORS[1]}'>■</span> 오른쪽 {area['right']:,} px<br>"
        f"<span style='color:{LUNG_COLORS[2]}'>■</span> 왼쪽 {area['left']:,} px"
    )


# PACS처럼 영상 위 네 모서리에 검사·처리 정보를 깐다. 환자 정보는 쓰지 않고 케이스 ID만 쓴다
window = case.get("window_setting") or {}
window_text = f"W {window['width']} / C {window['center']}" if {"width", "center"} <= window.keys() else ""
slice_text = f"Img {position}/{len(slices)}"
if roi_ok:
    measure_text = f"ROI 표준편차 {before['std']:.1f} → {after['std']:.1f}"
elif threshold is not None:
    measure_text = f"Otsu 임계값 {threshold:.0f}"
else:
    measure_text = ""
corners = (
    {
        "tl": f"{html.escape(case['case_id'])}<br>{html.escape(case.get('title', ''))}<br>"
              f"{case.get('body_part', '-')} · {case.get('slice_thickness_mm', '-')} mm",
        "tr": f"{slice_text}<br>원본",
        "bl": ai_legend(areas[0]) if areas else f"{width}×{height}",
        "br": window_text,
    },
    {
        "tl": f"{html.escape(short_name)}<br>{html.escape(param_text)}",
        "tr": f"{slice_text}<br>처리 결과",
        "bl": ai_legend(areas[1]) if areas else "",
        "br": measure_text,
    },
)
fig = build_compare_figure(original, processed, roi if roi_ok else None, contours=contours, corners=corners)
image_box.plotly_chart(
    fig, key=FIGURE_KEY, on_select="rerun", selection_mode="box",
    config={"scrollZoom": True, "displaylogo": False},
)

# 영상 아래 상태 표시줄: 지금 화면의 수치를 한 줄로
status = [slice_text, f"{width}×{height}"]
if window_text:
    status.append(window_text)
if roi_ok:
    status.append(
        f"ROI {roi['w']}×{roi['h']} ({roi['x']}, {roi['y']}) · 평균 {before['mean']:.1f} → {after['mean']:.1f} · "
        f"표준편차 {before['std']:.1f} → {after['std']:.1f}"
    )
elif not measurable:
    status.append("이진화 결과는 화질 지표 대상이 아님")
if ai_seconds:
    status.append(f"AI 추론 {ai_seconds[0]:.2f}s / {ai_seconds[1]:.2f}s")
status_box.caption("  |  ".join(status))
status_box.caption("드래그: ROI 선택 · 휠: 확대·축소 · 더블클릭: 처음 크기로")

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
    if can_edit(role, uid, case):
        if st.button("이 결과 저장", disabled=measurable and not roi_ok):
            if measurable:
                metrics = {
                    "before": {k: float(v) for k, v in before.items()},
                    "after": {k: float(v) for k, v in after.items()},
                }
            else:
                metrics = {} if threshold is None else {"threshold": threshold}
            try:
                save_processed_result(
                    role, uid, case, image_id, key, ALGORITHMS[key]["version"],
                    params, roi if measurable else None, processed, metrics, firestore_client=db,
                )
            except Exception as e:
                st.error(f"저장하지 못했습니다: {e}")
            else:
                st.success("처리 결과를 저장했습니다.")
    else:
        st.caption("이 케이스는 보기만 할 수 있습니다.")

# ---------- 이 슬라이스의 처리 이력 (아래) ----------
st.subheader("처리 이력")
logs = list_process_logs(image_id, firestore_client=db)
if not logs:
    st.caption("이 슬라이스에 저장된 처리 이력이 없습니다.")
else:
    rows = []
    for log in logs:
        algo = ALGORITHMS.get(log["algorithm"], {})
        specs = algo.get("params", {})
        std_after = log["metrics"].get("after", {}).get("std")
        rows.append({
            "시각": format_time(log["created_at"]),
            "필터": algo.get("label", log["algorithm"]),
            "설정": describe(specs, log["params"]),
            "ROI": "x{x} y{y} · {w}×{h}".format(**log["roi"]) if log.get("roi") else "-",
            "결과 표준편차": None if std_after is None else round(std_after, 2),
            "실행자": user_label(db, log["run_by"]),
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True)