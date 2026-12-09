from modules import auth


class _St:
    """login_box가 부르는 st 함수 중 경고 표시만 기록한다."""

    def __init__(self, state):
        self.session_state = state
        self.errors = []

    def error(self, body, **kwargs):
        self.errors.append(body)


def _run(monkeypatch, settings):
    fake = _St({"uid": "fake-admin", "role": "admin"})
    monkeypatch.setattr(auth, "st", fake)
    monkeypatch.setattr(auth, "_user_card", lambda: None)
    monkeypatch.setattr(auth, "_firebase_settings", lambda: settings)
    auth.login_box()
    return fake.errors


def test_dev_mode_shows_warning_on_every_page(monkeypatch):
    assert _run(monkeypatch, None) == [auth.DEV_MODE_WARNING]


def test_firebase_mode_shows_no_warning(monkeypatch):
    assert _run(monkeypatch, ("api-key", "sa.json")) == []
