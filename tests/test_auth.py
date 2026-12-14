from modules import auth


def test_logout_clears_all_session_state(monkeypatch):
    state = {
        "uid": "u-admin", "role": "admin", "email": "a@b.c",
        "wl_keyword": "C002", "viewer_case_id": "C002", "roi_x": 10, "recommend_case_id": "C002",
        "status_msg_C002": "C002: 접수 → 배정됨",
    }
    monkeypatch.setattr(auth.st, "session_state", state)

    auth.logout()

    assert state == {}
