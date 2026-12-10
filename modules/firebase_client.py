import firebase_admin
import requests
from firebase_admin import credentials, firestore
from google.api_core.exceptions import GoogleAPIError

SIGN_IN_URL = "https://identitytoolkit.googleapis.com/v1/accounts:signInWithPassword"
# 비밀번호·이메일이 틀리면 400, 그 밖의 실패는 서버 쪽 문제로 본다
BAD_CREDENTIALS_STATUS = 400


class AuthServiceError(Exception):
    """로그인 서버나 DB에 연결하지 못했을 때. 화면에 그대로 보여도 되는 메시지만 담는다."""


def get_db(service_account_path):
    # Streamlit은 화면마다 코드를 다시 실행하므로 앱 초기화는 한 번만
    try:
        firebase_admin.get_app()
    except ValueError:
        firebase_admin.initialize_app(credentials.Certificate(service_account_path))
    return firestore.client()


def sign_in(api_key, email, password):
    try:
        res = requests.post(
            SIGN_IN_URL,
            params={"key": api_key},
            json={"email": email, "password": password, "returnSecureToken": True},
            timeout=10,
        )
    except requests.RequestException:
        # requests 오류 메시지에는 요청 주소(?key=API 키)가 들어 있어서 원래 오류를 이어 붙이지 않는다
        raise AuthServiceError("로그인 서버에 연결할 수 없습니다. 잠시 후 다시 시도해 주세요.") from None
    if res.status_code == BAD_CREDENTIALS_STATUS:
        return None
    if res.status_code != 200:
        raise AuthServiceError("로그인 서버에 문제가 있습니다. 잠시 후 다시 시도해 주세요.")
    return res.json()["localId"]


def get_role(db, uid):
    try:
        doc = db.collection("users").document(uid).get()
    except GoogleAPIError:
        raise AuthServiceError("사용자 정보를 불러오지 못했습니다. 잠시 후 다시 시도해 주세요.") from None
    if not doc.exists:
        return None
    return doc.to_dict().get("role")