import json

import pandas as pd
import streamlit as st

from modules.case_service import list_visible_cases
from modules.db import get_db_or_none
from modules.memo_ui import memo_panel
from modules.paths import get_data_dir
from modules.status_ui import status_panel
from modules.ui import STATUS_LABELS, format_time, plain_text, status_text, user_label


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


WAITING = ("received", "assigned", "in_review", "recheck")
STATUS_ORDER = ("received", "assigned", "in_review", "recheck", "done")


def count_by_status(cases):
    counts = {s: 0 for s in STATUS_ORDER}
    for case in cases:
        if case.get("status") in counts:
            counts[case["status"]] += 1
    return counts


def filter_cases(cases, keyword="", status="all", assignee="all"):
    # status: "all", "waiting"(완료 제외) 또는 상태 값 / assignee: "all", "none"(미배정) 또는 uid
    kw = keyword.strip().lower()
    res = []
    for case in cases:
        if kw and kw not in str(case.get("case_id", "")).lower() and kw not in str(case.get("title", "")).lower():
            continue
        if status == "waiting" and case.get("status") not in WAITING:
            continue
        if status not in ("all", "waiting") and case.get("status") != status:
            continue
        if assignee == "none" and case.get("assignee"):
            continue
        if assignee not in ("all", "none") and case.get("assignee") != assignee:
            continue
        res.append(case)
    return res


def _status_filter_bar(cases):
    counts = count_by_status(cases)
    waiting_count = sum(counts[s] for s in WAITING)
    labels = {
        "all": f"전체 {len(cases)}",
        "waiting": f"대기 {waiting_count}",
        **{s: f"{STATUS_LABELS[s]} {counts[s]}" for s in STATUS_ORDER},
    }
    options = ["all", "waiting", *STATUS_ORDER]
    selected = st.segmented_control(
        "상태",
        options,
        default="all",
        format_func=labels.get,
        label_visibility="collapsed",
        key="wl_status",
    )
    return selected or "all"


def _filters(db, role, cases):
    status = _status_filter_bar(cases)
    if role == "admin":
        col1, col2 = st.columns([3, 2])
        keyword = col1.text_input("검색", placeholder="케이스 ID 또는 제목", key="wl_keyword")
        uids = sorted({c["assignee"] for c in cases if c.get("assignee")})
        names = {"all": "전체", "none": "미배정"}
        assignee = col2.selectbox("검토 담당", ["all", "none", *uids],
                                  format_func=lambda u: names.get(u) or user_label(db, u), key="wl_assignee")
    else:
        keyword = st.text_input("검색", placeholder="케이스 ID 또는 제목", key="wl_keyword")
        assignee = "all"
    return keyword, status, assignee


_TABLE_STATUS_COLORS = {
    "received": "#9aa4b1",
    "assigned": "#6ea8ff",
    "in_review": "#f0a04b",
    "recheck": "#ff6b6b",
    "done": "#4cc38a",
}

_STATUS_TEXT_CSS = {
    STATUS_LABELS[k]: f"color: {v}; font-weight: 600;"
    for k, v in _TABLE_STATUS_COLORS.items()
    if k in STATUS_LABELS
}


def _worklist_table(db, cases):
    rows = [
        {
            "케이스 ID": c.get("case_id", "-"),
            "제목": c.get("title", "-"),
            "상태": status_text(c.get("status")),
            "검토 담당": user_label(db, c.get("assignee")).split("@")[0],  # 표에서는 이메일 앞부분만
            "등록일": format_time(c.get("created_at"))[5:] or "-",  # 표에서는 연도를 빼고 "11.30 12:10"만
        }
        for c in cases
    ]
    df = pd.DataFrame(rows)
    styled = df.style.map(lambda val: _STATUS_TEXT_CSS.get(val, ""), subset=["상태"])
    # 선택은 행 번호로 기억돼서, 목록 구성이 바뀌면 key를 바꿔 선택을 초기화함 (엉뚱한 케이스가 선택되는 것 방지)
    key = "worklist_" + "|".join(c.get("case_id", "") for c in cases)
    event = st.dataframe(
        styled,
        hide_index=True,
        width="stretch",
        column_config={
            "케이스 ID": st.column_config.TextColumn("케이스 ID", width="small"),
            "제목": st.column_config.TextColumn("제목", width="medium"),
            "상태": st.column_config.TextColumn("상태", width="small"),
            "검토 담당": st.column_config.TextColumn("검토 담당", width="small"),
            "등록일": st.column_config.TextColumn("등록일", width="small"),
        },
        on_select="rerun",
        selection_mode="single-row",
        key=key,
    )
    if event.selection.rows:
        return cases[event.selection.rows[0]]
    return None


def _status_history(db, case_id):
    logs = get_status_logs(db, case_id)
    if not logs:
        st.caption("변경 이력이 없습니다.")
        return
    for log in logs:
        st.write(f"{status_text(log.get('from_status', '-'))} → {status_text(log.get('to_status', '-'))}")
        st.caption(
            f"{user_label(db, log.get('changed_by'))} · {format_time(log.get('created_at'))}"
            f" · 사유: {plain_text(log.get('reason') or '-')}"
        )


def _case_detail(db, role, uid, case):
    case_id = case["case_id"]
    st.subheader(plain_text(case.get("title", case_id)))
    st.caption(f"{case_id} · {plain_text(case.get('body_part', '-'))} · 슬라이스 {case.get('total_slices', '-')}장")

    if st.button("영상 보기", key=f"view_{case_id}", icon=":material/image:", type="primary", width="stretch"):
        st.session_state["selected_case_id"] = case_id
        st.switch_page("views/viewer.py")

    status_panel(db, role, uid, case)

    info, memo, history = st.tabs(["정보", "기록", "변경 이력"])
    with info:
        st.write(f"제조사: {case.get('manufacturer', '-')}")
        st.write(f"모델: {case.get('model', '-')}")
        st.write(f"슬라이스 두께: {case.get('slice_thickness_mm', '-')} mm")
        px_sp = case.get("pixel_spacing_mm")
        px_label = f"{px_sp[0]} x {px_sp[1]} mm" if isinstance(px_sp, (list, tuple)) and len(px_sp) == 2 else "-"
        st.write(f"픽셀 간격: {px_label}")
        sl_sp = case.get("slice_spacing_mm")
        sl_label = f"{sl_sp} mm" if sl_sp is not None else "-"
        st.write(f"슬라이스 간격: {sl_label}")
        st.write(f"등록: {user_label(db, case.get('created_by'))} · {format_time(case.get('created_at'))}")
    with memo:
        memo_panel(db, role, uid, case)
    with history:
        _status_history(db, case_id)


def show_case_lists(uid, role):
    db = get_db_or_none()
    cases = list_visible_cases(db, role, uid)

    st.header("검토 워크리스트")
    if not cases:
        st.info("현재 표시할 검토 목록이 없습니다.")
        return

    keyword, status, assignee = _filters(db, role, cases)
    shown = filter_cases(cases, keyword, status, assignee)

    left, right = st.columns([2, 1], gap="large")
    with left:
        selected = None
        if shown:
            selected = _worklist_table(db, shown)
            st.caption(f"{len(shown)}건 / 전체 {len(cases)}건")
        else:
            st.caption("조건에 맞는 케이스가 없습니다.")
    with right:
        if selected is None:
            st.caption("왼쪽 목록에서 케이스를 선택하세요.")
        else:
            with st.container(border=True):
                _case_detail(db, role, uid, selected)