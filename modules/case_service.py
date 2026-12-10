import threading
from datetime import datetime, timezone
from pathlib import Path

from google.api_core.exceptions import FailedPrecondition

from modules.case_repository import search_cases
from modules.json_store import load_json as _load, save_json as _save
from modules.paths import get_data_dir
from modules.permissions import can_change_status, can_view

CONFLICT_MESSAGE = "다른 사람이 먼저 이 케이스를 바꿨습니다. 새로고침한 뒤 다시 시도하세요."
_LOCAL_LOCK = threading.Lock()


def _now_utc_z() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def list_visible_cases(db, role, uid, local_db_path=None, **filters) -> list[dict]:
    # 등록 담당은 본인 케이스만 볼 수 있으니 DB에서부터 본인 것만 읽는다 (권한 검사는 아래 can_view가 그대로 한다)
    if role == "register":
        filters["created_by"] = uid
    cases = search_cases(firestore_client=db, local_db_path=local_db_path, **filters)
    return [c for c in cases if can_view(role, uid, c)]


def change_status(db, role, uid, case_id, new_status, reason="", assignee="",
                  data_dir=None) -> tuple[bool, str]:
    reason = (reason or "").strip()
    assignee = (assignee or "").strip()
    if new_status == "assigned" and not assignee:
        return False, "배정할 검토 담당을 선택하세요."
    if new_status == "recheck" and not reason:
        return False, "재검토 요청 사유를 입력하세요."

    base = Path(data_dir) if data_dir is not None else get_data_dir()
    # Streamlit은 접속자마다 같은 프로세스의 스레드로 돌아서, 로컬 JSON은 읽기~저장을 한 번에 하나씩만
    with _LOCAL_LOCK:
        return _change_status(db, role, uid, case_id, new_status, reason, assignee, base)


def _change_status(db, role, uid, case_id, new_status, reason, assignee, base) -> tuple[bool, str]:
    cases_path = base / "cases_local.json"
    logs_path = base / "status_logs_local.json"

    if db is not None:
        case_ref = db.collection("cases").document(case_id)
        snap = case_ref.get()
        case = snap.to_dict() if snap.exists else None
    else:
        local_cases = _load(cases_path)
        case = local_cases.get(case_id)
    if case is None:
        return False, f"케이스를 찾을 수 없습니다: {case_id}"

    ok, msg = can_change_status(role, uid, case, new_status)
    if not ok:
        return False, msg
    old_status = case["status"]
    now = _now_utc_z()
    updates = {"status": new_status, "updated_at": now}
    if new_status == "assigned":
        updates["assignee"] = assignee
    log = {
        "case_id": case_id,
        "from_status": old_status,
        "to_status": new_status,
        "changed_by": uid,
        "reason": reason,
        "created_at": now,
    }

    if db is not None:
        # 상태 변경과 이력 기록이 둘 다 되거나 둘 다 안 되게 한 번에 저장
        # 읽은 뒤 다른 사람이 케이스를 바꿨으면 저장이 실패한다
        batch = db.batch()
        batch.update(case_ref, updates, option=db.write_option(last_update_time=snap.update_time))
        batch.set(db.collection("status_logs").document(), log)
        try:
            batch.commit()
        except FailedPrecondition:
            return False, CONFLICT_MESSAGE
    else:
        local_cases[case_id].update(updates)
        logs = _load(logs_path)
        logs[f"{case_id}_{len(logs) + 1:04d}"] = log
        _save(cases_path, local_cases)
        _save(logs_path, logs)

    return True, f"상태를 {old_status}에서 {new_status}(으)로 바꿨습니다."



def list_reviewers(db) -> list[dict]:
    # 로컬(가짜 로그인)에서는 가짜 검토 담당 하나만 있음
    if db is None:
        return [{"uid": "fake-reviewer", "email": "fake-reviewer"}]
    reviewers = []
    for doc in db.collection("users").stream():
        user = doc.to_dict()
        if user.get("role") == "reviewer":
            reviewers.append({"uid": doc.id, "email": user.get("email", doc.id)})
    return reviewers