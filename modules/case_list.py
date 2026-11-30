import json

import streamlit as st

from modules.case_service import list_visible_cases
from modules.db import get_db_or_none
from modules.memo_ui import memo_panel
from modules.paths import get_data_dir
from modules.status_ui import status_panel
from modules.ui import format_time, status_text, user_label


def get_status_logs(db, case_id):
    if db is not None:
        try:
            logs = db.collection("status_logs").stream()

            result = [
                log.to_dict()
                for log in logs
                if log.to_dict().get("case_id") == case_id
            ]

            return sorted(
                result,
                key=lambda x: x.get("created_at", ""),
                reverse=True
            )

        except Exception as e:
            st.error(f"변경 이력을 불러오지 못했습니다: {e}")
            return []

    log_path = get_data_dir() / "status_logs_local.json"

    if not log_path.exists():
        return []

    try:
        logs = json.loads(log_path.read_text(encoding="utf-8"))

        return sorted(
            [
                log for log in logs.values()
                if log.get("case_id") == case_id
            ],
            key=lambda x: x.get("created_at", ""),
            reverse=True
        )

    except (json.JSONDecodeError, OSError):
        return []


def show_case_lists(uid, role):
    db = get_db_or_none()
    cases = list_visible_cases(db, role, uid)

    st.header("CT 영상 검토 목록")

    if not cases:
        st.info("현재 표시할 검토 목록이 없습니다.")
        return

    open_case = st.session_state.get("open_case")

    for case in cases:
        case_id = case.get("case_id", "unknown")
        status = case.get("status", "received")

        with st.expander(
            f"{case.get('title', case_id)} | {case_id} | {status_text(status)}",
            expanded=(case_id == open_case)
        ):
            st.write(f"검사 부위: {case.get('body_part', '-')}")
            st.write(f"제조사: {case.get('manufacturer', '-')}")
            st.write(f"모델: {case.get('model', '-')}")
            st.write(f"등록: {user_label(db, case.get('created_by'))} · {format_time(case.get('created_at'))}")

            
            if st.button("영상 보기", key=f"view_{case_id}", icon=":material/image:"):
                st.session_state["selected_case_id"] = case_id
                st.switch_page("views/viewer.py")

            st.subheader("상태")
            status_panel(db, role, uid, case)

            st.subheader("기록")
            memo_panel(db, role, uid, case)

            st.subheader("변경 이력")

            logs = get_status_logs(db, case_id)

            if logs:
                for log in logs:
                    st.write(
                        f"{status_text(log.get('from_status', '-'))} → "
                        f"{status_text(log.get('to_status', '-'))}"
                    )

                    st.caption(
                        f"변경자: {user_label(db, log.get('changed_by'))} | "
                        f"변경 사유: {log.get('reason') or '-'} | "
                        f"변경일: {format_time(log.get('created_at'))}"
                    )
            else:
                st.info("변경 이력이 없습니다.")

    st.divider()

    waiting_cases = [
        case for case in cases
        if case.get("status") in {
            "received", "assigned", "in_review", "recheck"
        }
    ]

    done_cases = [
        case for case in cases
        if case.get("status") == "done"
    ]

    tab1, tab2 = st.tabs(["대기 목록", "완료 목록"])

    with tab1:
        for case in waiting_cases:
            st.write(
                f"{case.get('case_id')} - {case.get('title', '-')}"
            )

    with tab2:
        for case in done_cases:
            st.write(
                f"{case.get('case_id')} - {case.get('title', '-')}"
            )