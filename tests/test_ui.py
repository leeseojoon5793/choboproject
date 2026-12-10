import pytest

from modules import ui
from modules.ui import plain_text


def test_format_time_converts_utc_to_kst():
    assert ui.format_time("2026-11-27T11:18:00Z") == "2026.11.27 20:18"
    assert ui.format_time("2026-11-27T20:30:00Z") == "2026.11.28 05:30"


def test_format_time_handles_empty_and_bad_values():
    assert ui.format_time("") == "-"
    assert ui.format_time(None) == "-"
    assert ui.format_time("어제") == "어제"


def test_status_text():
    assert ui.status_text("in_review") == "검토 중"
    assert ui.status_text("unknown") == "unknown"


def test_user_label_local_mode():
    assert ui.user_label(None, "fake-reviewer") == "검토 담당 (개발 모드)"
    assert ui.user_label(None, "someone") == "someone"
    assert ui.user_label(None, "") == "-"


class _Doc:
    def __init__(self, uid, data):
        self.id = uid
        self._data = data

    def to_dict(self):
        return self._data


class _FakeDb:
    def collection(self, name):
        assert name == "users"
        return self

    def stream(self):
        return [_Doc("U1", {"email": "rev@example.com", "role": "reviewer"})]


def test_user_label_firestore_mode():
    ui._user_emails.clear()
    db = _FakeDb()
    assert ui.user_label(db, "U1") == "rev@example.com"
    assert ui.user_label(db, "U9") == "U9"

@pytest.mark.parametrize("raw", [
    "![x](https://evil.example/t.png)",
    ":red[승인됨] **굵게**",
    "# 제목 [링크](javascript:alert(1))",
    r"백슬래시 \ 와 $수식$",
])
def test_plain_text_escapes_all_markdown_punctuation(raw):
    escaped = plain_text(raw)
    # 특수문자 앞에는 모두 백슬래시가 붙고, 백슬래시를 지우면 원래 글자 그대로다
    for i, ch in enumerate(escaped):
        if ch in "`*_{}[]()#+-.!|<>~:$" and (i == 0 or escaped[i - 1] != "\\"):
            raise AssertionError(f"escape 안 됨: {ch!r} in {escaped!r}")
    assert escaped.replace("\\\\", "\0").replace("\\", "").replace("\0", "\\") == raw


def test_plain_text_keeps_korean_and_spaces():
    assert plain_text("저선량 흉부 CT 1번") == "저선량 흉부 CT 1번"
