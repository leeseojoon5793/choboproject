import traceback

import pytest
import requests
from google.api_core.exceptions import ServiceUnavailable

from modules import firebase_client
from modules.firebase_client import AuthServiceError, get_role, sign_in

KEY = "AIza-SECRET-TEST-KEY"


class _Response:
    def __init__(self, status_code, body=None):
        self.status_code = status_code
        self._body = body or {}

    def json(self):
        return self._body


def _post_returning(monkeypatch, response):
    monkeypatch.setattr(firebase_client.requests, "post", lambda *a, **k: response)


def test_success_returns_uid(monkeypatch):
    _post_returning(monkeypatch, _Response(200, {"localId": "uid-1"}))
    assert sign_in(KEY, "a@b.c", "pw") == "uid-1"


def test_wrong_password_returns_none(monkeypatch):
    _post_returning(monkeypatch, _Response(400, {"error": {"message": "INVALID_LOGIN_CREDENTIALS"}}))
    assert sign_in(KEY, "a@b.c", "pw") is None


def test_server_error_is_not_reported_as_wrong_password(monkeypatch):
    _post_returning(monkeypatch, _Response(503))
    with pytest.raises(AuthServiceError, match="로그인 서버"):
        sign_in(KEY, "a@b.c", "pw")


def test_network_error_hides_api_key(monkeypatch):
    def fail(url, params, **kwargs):
        # 실제 requests 오류처럼 메시지에 요청 주소와 키가 들어간다
        raise requests.ConnectionError(f"Max retries exceeded with url: {url}?key={params['key']}")

    monkeypatch.setattr(firebase_client.requests, "post", fail)

    with pytest.raises(AuthServiceError) as info:
        sign_in(KEY, "a@b.c", "pw")

    # 화면에 나갈 메시지와, 이어 붙은 원래 오류까지 포함한 전체 traceback 어디에도 키가 없어야 한다
    shown = "".join(traceback.format_exception(info.value))
    assert KEY not in shown
    assert "연결할 수 없습니다" in str(info.value)


class _FailingDb:
    def collection(self, name):
        return self

    def document(self, doc_id):
        return self

    def get(self):
        raise ServiceUnavailable("projects/secret-project/databases/(default) unavailable")


def test_role_lookup_failure_is_friendly():
    with pytest.raises(AuthServiceError, match="사용자 정보") as info:
        get_role(_FailingDb(), "uid-1")

    assert "secret-project" not in "".join(traceback.format_exception(info.value))
