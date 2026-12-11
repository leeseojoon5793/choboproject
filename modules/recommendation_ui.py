import streamlit as st
import plotly.graph_objects as go

from algorithms.auto_roi import find_flat_roi

from algorithms.recommend import (
    recommend_settings,
    apply_candidate,
    generate_candidates
)
from modules.case_service import list_visible_cases
from modules.dicom_io import DicomError, apply_window, check_upload, window_of
from modules.db import get_db_or_none
from modules.image_source import load_slice, slice_info, slice_info_text
from modules.recommend_handoff import HANDOFF_KEY, handoff_from_candidate
from modules.slice_repository import list_slices
from modules.ui import status_text


def mark_flat_roi_manual():
    st.session_state["flat_roi_manual_confirmed"] = True


def initialize_flat_roi(img, file_id):
    if st.session_state.get("flat_roi_file_id") == file_id:
        return

    height, width = img.shape

    roi_width = min(30, width)
    roi_height = min(30, height)

    try:
        flat_roi = find_flat_roi(img)
        auto_failed = False
        auto_error = None

    except ValueError as e:
        flat_roi = {
            "x": (width - roi_width) // 2,
            "y": (height - roi_height) // 2,
            "w": roi_width,
            "h": roi_height
        }
        auto_failed = True
        auto_error = str(e)

    st.session_state["flat_x"] = flat_roi["x"]
    st.session_state["flat_y"] = flat_roi["y"]
    st.session_state["flat_w"] = flat_roi["w"]
    st.session_state["flat_h"] = flat_roi["h"]

    st.session_state["lesion_x"] = min(width // 3, width - 1)
    st.session_state["lesion_y"] = min(height // 3, height - 1)
    st.session_state["lesion_w"] = roi_width
    st.session_state["lesion_h"] = roi_height

    st.session_state["background_x"] = min(
        (width * 2) // 3, width - 1
    )
    st.session_state["background_y"] = min(
        (height * 2) // 3, height - 1
    )
    st.session_state["background_w"] = roi_width
    st.session_state["background_h"] = roi_height

    st.session_state["flat_roi_file_id"] = file_id
    st.session_state["flat_roi_auto_failed"] = auto_failed
    st.session_state["flat_roi_auto_error"] = auto_error
    st.session_state["flat_roi_manual_confirmed"] = not auto_failed


def show_roi_inputs(img):
    height, width = img.shape

    st.caption(
        "관심 영역(ROI) 설정 · 평평한 영역은 자동 탐색되며, "
        "병변 영역과 주변 영역은 직접 입력할 수 있습니다."
    )

    if st.session_state.get("flat_roi_auto_failed", False):
        st.warning(
            "평평한 영역을 자동으로 찾지 못했습니다. "
            "영상 중앙에 기본 ROI를 표시했습니다. "
            "평평한 부위를 직접 선택해 주세요."
        )

        error_message = st.session_state.get("flat_roi_auto_error")

        if error_message:
            st.caption(f"탐색 실패 사유: {error_message}")

    roi_configs = [
        ("평평한 영역", "flat"),
        ("병변 영역", "lesion"),
        ("주변 영역", "background")
    ]

    rois = {}

    with st.expander(
        "ROI 위치 조정",
        expanded=st.session_state.get("flat_roi_auto_failed", False)
    ):
        st.caption("분석할 영역의 위치와 크기를 조정할 수 있습니다.")

        for label, key in roi_configs:
            st.markdown(f"**{label}**")

            col1, col2 = st.columns(2)

            with col1:
                x = st.number_input(
                    f"{label} X 좌표",
                    min_value=0,
                    max_value=width - 1,
                    key=f"{key}_x",
                    on_change=mark_flat_roi_manual if key == "flat" else None
                )

                w = st.number_input(
                    f"{label} 폭",
                    min_value=1,
                    max_value=width,
                    key=f"{key}_w",
                    on_change=mark_flat_roi_manual if key == "flat" else None
                )

            with col2:
                y = st.number_input(
                    f"{label} Y 좌표",
                    min_value=0,
                    max_value=height - 1,
                    key=f"{key}_y",
                    on_change=mark_flat_roi_manual if key == "flat" else None
                )

                h = st.number_input(
                    f"{label} 높이",
                    min_value=1,
                    max_value=height,
                    key=f"{key}_h",
                    on_change=mark_flat_roi_manual if key == "flat" else None
                )

            if x + w > width or y + h > height:
                st.error(f"{label} ROI가 영상 범위를 벗어났습니다.")
                return None, None, None

            rois[key] = {
                "x": int(x),
                "y": int(y),
                "w": int(w),
                "h": int(h)
            }

    return (
        rois["flat"],
        rois["lesion"],
        rois["background"]
    )


def show_roi_image(img, flat_roi, lesion_roi, background_roi):
    colors = {
        "flat": "#00BFFF",
        "lesion": "#FF4444",
        "background": "#00CC66"
    }

    labels = {
        "flat": "평평한 영역",
        "lesion": "병변 영역",
        "background": "주변 영역"
    }

    fig = go.Figure()

    fig.add_trace(
        go.Heatmap(
            z=img,
            colorscale="Gray",
            showscale=False,
            hoverinfo="skip"
        )
    )

    for key, roi in [
        ("flat", flat_roi),
        ("lesion", lesion_roi),
        ("background", background_roi)
    ]:
        fig.add_shape(
            type="rect",
            x0=roi["x"],
            y0=roi["y"],
            x1=roi["x"] + roi["w"],
            y1=roi["y"] + roi["h"],
            line=dict(color=colors[key], width=2),
            fillcolor="rgba(0,0,0,0)"
        )

        fig.add_annotation(
            x=roi["x"],
            y=roi["y"],
            text=labels[key],
            showarrow=False,
            font=dict(color=colors[key], size=11),
            xanchor="left",
            yanchor="bottom"
        )

    fig.update_layout(
        height=480,
        margin=dict(l=0, r=0, t=10, b=0),
        paper_bgcolor="black",
        plot_bgcolor="black",
        showlegend=False,
        xaxis=dict(
            visible=False,
            range=[0, img.shape[1]],
            constrain="domain"
        ),
        yaxis=dict(
            visible=False,
            range=[img.shape[0], 0],
            scaleanchor="x"
        )
    )

    st.plotly_chart(
        fig,
        width="stretch",
        config={"displayModeBar": False}
    )


def _load_registered_case_image():
    uid = st.session_state.get("uid", "")
    role = st.session_state.get("role", "")
    db = get_db_or_none()
    cases = list_visible_cases(db, role, uid)
    if not cases:
        st.caption("볼 수 있는 케이스가 없습니다.")
        return None, None

    cases_by_id = {c["case_id"]: c for c in cases}
    col_case, col_slice = st.columns([2, 3])
    with col_case:
        case_id = st.selectbox(
            "케이스 선택",
            list(cases_by_id),
            key="recommend_case_id",
            format_func=lambda cid: (
                f"{cid} · {cases_by_id[cid].get('title', '')} "
                f"({status_text(cases_by_id[cid].get('status'))})"
            ),
        )

    case = cases_by_id[case_id]
    slices = list_slices(case["case_id"], firestore_client=db)
    if not slices:
        st.info("이 케이스에 등록된 슬라이스가 없습니다.")
        return None, None

    n_slices = len(slices)
    with col_slice:
        if n_slices > 1:
            position = st.slider(
                "슬라이스 위치",
                min_value=1,
                max_value=n_slices,
                value=(n_slices + 1) // 2,
                key=f"recommend_slice_{case_id}",
            )
        else:
            position = 1
            st.caption("슬라이스 1 / 1")

    slice_idx = position - 1
    selected_slice = slices[slice_idx]
    file_path = selected_slice.get("file_path")
    if not file_path:
        st.error("슬라이스 파일 경로가 없습니다.")
        return None, None

    try:
        # 판독 화면과 같은 방법(케이스 창)으로 DICOM을 8비트 영상으로 바꾼다. 추천 알고리즘은 그대로
        img = load_slice(file_path, case)
    except (OSError, ValueError) as e:
        st.error(f"영상을 불러올 수 없습니다: {e}")
        return None, None
    try:
        st.caption(slice_info_text(slice_info(file_path)))
    except (OSError, ValueError):
        pass

    source_id = f"case:{case_id}:{slice_idx}:{file_path}"
    return img, source_id


def _load_uploaded_image():
    uploaded_file = st.file_uploader(
        "CT DICOM 업로드",
        type=["dcm"]
    )

    if uploaded_file is None:
        st.caption("CT DICOM(.dcm) 파일을 업로드해 주세요. 기본 폐 창(C -600 / W 1500)으로 봅니다.")
        return None, None

    try:
        ct = check_upload(uploaded_file.getvalue())
    except DicomError as e:
        st.error(str(e))
        return None, None

    # 파일에 창이 적혀 있어도 등록 케이스와 같은 기준으로 비교하도록 기본 폐 창을 쓴다
    img = apply_window(ct.hu, **window_of(None))
    st.caption(slice_info_text(ct.info()))
    return img, uploaded_file.file_id


def show_recommendation():
    st.header("영상 품질 알고리즘 추천")

    st.caption("영상 특성에 맞는 필터 설정을 비교하고 추천합니다.")

    source_mode = st.radio(
        "영상 선택 방법",
        ["등록된 케이스", "DICOM 업로드"],
        horizontal=True,
        key="recommend_source_mode",
    )

    if source_mode == "등록된 케이스":
        img, source_id = _load_registered_case_image()
    else:
        img, source_id = _load_uploaded_image()

    if img is None:
        return

    initialize_flat_roi(img, source_id)

    left, right = st.columns([5, 4])

    with left:
        st.subheader("CT 영상")

        flat_roi, lesion_roi, background_roi = show_roi_inputs(img)

        if flat_roi is None:
            return

        show_roi_image(
            img,
            flat_roi,
            lesion_roi,
            background_roi
        )

        st.caption(
            f"영상 크기: {img.shape[1]} × {img.shape[0]} px"
        )

    with right:
        st.subheader("알고리즘 추천")

        if (
            st.session_state.get("flat_roi_auto_failed", False)
            and not st.session_state.get(
                "flat_roi_manual_confirmed", False
            )
        ):
            st.info(
                "평평한 영역을 자동으로 찾지 못했습니다. "
                "왼쪽의 평평한 영역 ROI 좌표나 크기를 직접 수정한 후 "
                "분석을 진행해 주세요."
            )
            return

        with st.expander("고급 설정"):
            median_ksizes = st.multiselect(
                "Median 필터 크기",
                options=[3, 5, 7, 9],
                default=[3, 5, 7],
                key="median_ksizes"
            )

            gaussian_ksizes = st.multiselect(
                "Gaussian 필터 크기",
                options=[3, 5, 7, 9],
                default=[3, 5, 7],
                key="gaussian_ksizes"
            )

            st.markdown("**Bilateral 필터 설정**")

            bilateral_d = st.slider(
                "필터 크기",
                min_value=1,
                max_value=15,
                value=9,
                step=2,
                key="bilateral_d"
            )

            bilateral_sigma_color = st.slider(
                "밝기 차이 허용",
                min_value=10,
                max_value=150,
                value=75,
                key="bilateral_sigma_color"
            )

            bilateral_sigma_space = st.slider(
                "거리 반영 정도",
                min_value=10,
                max_value=150,
                value=75,
                key="bilateral_sigma_space"
            )

        if not median_ksizes and not gaussian_ksizes:
            st.error(
                "최소 하나의 Median 또는 Gaussian 필터를 선택해 주세요."
            )
            return

        try:
            results = recommend_settings(
                img,
                flat_roi=flat_roi,
                lesion_roi=lesion_roi,
                background_roi=background_roi,
                median_ksizes=tuple(median_ksizes),
                gaussian_ksizes=tuple(gaussian_ksizes),
                bilateral_d=bilateral_d,
                bilateral_sigma_color=bilateral_sigma_color,
                bilateral_sigma_space=bilateral_sigma_space
            )

            if not results:
                st.error("추천 결과가 없습니다.")
                return

            best = results[0]

            candidates = generate_candidates(
                tuple(median_ksizes),
                tuple(gaussian_ksizes),
                bilateral_d,
                bilateral_sigma_color,
                bilateral_sigma_space
            )

            best_candidate = next(
                candidate for candidate in candidates
                if candidate["이름"] == best["설정"]
            )

            if best_candidate["filter"] == "bilateral":
                display_name = (
                    f"양측 필터 · 주변 범위 {best_candidate['d']}"
                )
            else:
                display_name = best["설정"]

            st.markdown("**추천 알고리즘**")
            st.markdown(f"### {display_name}")

            score_col, noise_col, edge_col = st.columns(3)

            with score_col:
                st.caption("추천 점수")
                st.write(f"{best['점수']:.2f}점")

            with noise_col:
                st.caption("잡음 감소율")
                st.write(f"{best['잡음 감소율'] * 100:.2f}%")

            with edge_col:
                st.caption("경계 보존율")
                st.write(f"{best['경계 보존율'] * 100:.2f}%")

            if best["경계 보존율"] > 1.0:
                st.caption(
                    "경계 보존율이 100%를 초과했습니다. "
                    "필터 적용 후 경계 대비가 처리 전보다 "
                    "커졌다는 뜻입니다."
                )

            best_img = apply_candidate(
                img,
                best_candidate
            )

            # 추천 설정 그대로 영상 판독으로. 등록 케이스면 같은 케이스·슬라이스를 연다
            if source_mode == "등록된 케이스":
                case_id = st.session_state.get("recommend_case_id")
                position = st.session_state.get(f"recommend_slice_{case_id}", 1)
                open_help = "같은 케이스·슬라이스를 이 필터 설정으로 엽니다."
            else:
                case_id, position = None, None
                open_help = "업로드한 파일은 케이스가 아니라서 필터 설정만 넘깁니다."
            if st.button(
                "이 설정으로 영상 판독", type="primary", icon=":material/image:",
                help=open_help, key="recommend_open_viewer",
            ):
                st.session_state[HANDOFF_KEY] = handoff_from_candidate(best_candidate, case_id, position)
                if case_id is not None:
                    st.session_state["selected_case_id"] = case_id
                st.switch_page("views/viewer.py")

            st.divider()

            st.markdown("**추천 필터 적용 결과**")

            st.image(
                best_img,
                caption="추천 필터 적용 영상",
                clamp=True,
                width="stretch"
            )

            with st.expander("전체 알고리즘 비교"):
                st.dataframe(
                    results,
                    width="stretch",
                    hide_index=True,
                    column_config={
                        "설정": st.column_config.TextColumn(
                            "설정",
                            width="large"
                        )
                    }
                )

            st.caption(
                "추천 점수는 잡음 감소율과 경계 보존율을 "
                "각각 최대 50점씩 반영합니다."
            )

        except (ValueError, StopIteration) as e:
            st.error(f"품질 평가 오류: {e}")
