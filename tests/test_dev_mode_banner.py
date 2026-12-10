import pytest

from modules import auth


class _St:
    """login_box가 부르는 st 함수 중 경고 표시만 기록한다."""

    def __init__(self, state):
        self.session_state = state
        self.errors = []

    def error(self, body, **kwargs):
        self.errors.append(body)


def _run(monkeypatch, settings, dev_env=None, state=None):
    fake = _St({"uid": "fake-admin", "role": "admin"} if state is None else state)
    shown = []
    monkeypatch.setattr(auth, "st", fake)
    monkeypatch.setattr(auth, "_user_card", lambda: shown.append("card"))
    monkeypatch.setattr(auth, "_login_screen", lambda: shown.append("login"))
    monkeypatch.setattr(auth, "_firebase_settings", lambda: settings)
    if dev_env is None:
        monkeypatch.delenv(auth.DEV_LOGIN_ENV, raising=False)
    else:
        monkeypatch.setenv(auth.DEV_LOGIN_ENV, dev_env)
    auth.login_box()
    return fake, shown


def test_dev_mode_shows_warning_on_every_page(monkeypatch):
    fake, shown = _run(monkeypatch, None, dev_env="1")
    assert fake.errors == [auth.DEV_MODE_WARNING]
    assert shown == ["card"]


def test_firebase_mode_shows_no_warning(monkeypatch):
    fake, shown = _run(monkeypatch, ("api-key", "sa.json"))
    assert fake.errors == []
    assert shown == ["card"]


@pytest.mark.parametrize("value", [None, "", "0", "true", "yes"])
def test_dev_login_needs_env_set_to_1(monkeypatch, value):
    if value is None:
        monkeypatch.delenv(auth.DEV_LOGIN_ENV, raising=False)
    else:
        monkeypatch.setenv(auth.DEV_LOGIN_ENV, value)
    assert auth._dev_login_enabled() is False

    monkeypatch.setenv(auth.DEV_LOGIN_ENV, "1")
    assert auth._dev_login_enabled() is True


def test_leftover_fake_session_is_dropped_when_dev_mode_off(monkeypatch):
    fake, shown = _run(monkeypatch, None, dev_env=None)
    assert "uid" not in fake.session_state
    assert shown == ["login"]


class _LoginSt:
    """_login_screen이 부르는 st 함수를 흉내 낸다."""

    def __init__(self):
        self.session_state = {}
        self.errors = []

    def columns(self, spec):
        return [_Ctx(), _Ctx(), _Ctx()]

    def container(self, **kwargs):
        return _Ctx()

    def space(self, *a):
        pass

    def subheader(self, *a):
        pass

    def caption(self, *a):
        pass

    def error(self, body, **kwargs):
        self.errors.append(body)


class _Ctx:
    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def _login_screen(monkeypatch, settings, dev_env):
    fake = _LoginSt()
    used = []
    monkeypatch.setattr(auth, "st", fake)
    monkeypatch.setattr(auth, "_firebase_settings", lambda: settings)
    monkeypatch.setattr(auth, "_fake_login", lambda: used.append("fake"))
    monkeypatch.setattr(auth, "_firebase_login", lambda *a: used.append("firebase"))
    if dev_env is None:
        monkeypatch.delenv(auth.DEV_LOGIN_ENV, raising=False)
    else:
        monkeypatch.setenv(auth.DEV_LOGIN_ENV, dev_env)
    auth._login_screen()
    return fake.errors, used


def test_no_settings_and_no_env_blocks_login(monkeypatch):
    errors, used = _login_screen(monkeypatch, None, None)
    assert used == []
    assert errors == [auth.NO_SETTINGS_MESSAGE]


def test_no_settings_with_env_allows_fake_login(monkeypatch):
    assert _login_screen(monkeypatch, None, "1") == ([], ["fake"])


def test_firebase_settings_win_over_env(monkeypatch):
    assert _login_screen(monkeypatch, ("k", "sa.json"), "1") == ([], ["firebase"])
