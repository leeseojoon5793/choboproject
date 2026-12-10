import os

import streamlit as st

from modules import firebase_client

ROLES = {"register": "등록 담당", "reviewer": "검토 담당", "admin": "관리 담당"}
ROLE_COLORS = {"register": "blue", "reviewer": "green", "admin": "violet"}

APP_NAME = "흉부 CT 검토 시스템"
APP_DESC = "저선량 흉부 CT 영상 등록 · 검토 · 화질 개선"
DEV_MODE_WARNING = (
    "개발 모드(CHOBO_DEV_LOGIN=1)로 실행 중입니다. 비밀번호 없이 누구나 어떤 역할로든 로그인할 수 있습니다. "
    "실제 서버라면 이 환경변수를 끄고 .streamlit/secrets.toml 설정을 확인하세요."
)
NOTICE = "교육·연구용 프로토타입입니다. 진단 목적으로 사용할 수 없으며 공개 데이터셋(TCIA LDCT)만 다룹니다."
# 이 환경변수를 1로 켰을 때만 개발 모드(비밀번호 없는 가짜 로그인)를 허용한다
DEV_LOGIN_ENV = "CHOBO_DEV_LOGIN"
NO_SETTINGS_MESSAGE = (
    "로그인 설정이 없습니다. 서버라면 .streamlit/secrets.toml에 Firebase 설정을 넣고, "
    f"팀원 PC에서 개발 모드로 쓰려면 환경변수 {DEV_LOGIN_ENV}=1을 켜고 실행하세요."
)


def _firebase_settings():
    try:
        return st.secrets["firebase_api_key"], st.secrets["service_account_path"]
    except (FileNotFoundError, KeyError):
        return None


def _dev_login_enabled() -> bool:
    # secrets.toml이 빠진 채 서버가 배포돼도 비밀번호 없는 로그인이 저절로 열리지 않게, 명시적으로 켰을 때만 허용
    return os.environ.get(DEV_LOGIN_ENV) == "1"


def _fake_login():
    st.caption("개발 모드: Firebase 설정이 없어 역할만 골라 로그인합니다.")
    with st.form("fake_login", border=False):
        role = st.selectbox("역할", list(ROLES), format_func=lambda r: ROLES[r])
        submitted = st.form_submit_button("로그인", type="primary", width="stretch")
    if submitted:
        st.session_state["uid"] = f"fake-{role}"
        st.session_state["role"] = role
        st.rerun()


def _firebase_login(api_key, sa_path):
    with st.form("login", border=False):
        email = st.text_input("이메일", placeholder="name@example.com")
        password = st.text_input("비밀번호", type="password")
        submitted = st.form_submit_button("로그인", type="primary", width="stretch")
    if not submitted:
        return

    email = email.strip()
    if not email or not password:
        st.error("이메일과 비밀번호를 입력하세요.")
        return
    with st.spinner("로그인 중..."):
        try:
            uid = firebase_client.sign_in(api_key, email, password)
            if uid is None:
                st.error("이메일 또는 비밀번호가 올바르지 않습니다.")
                return
            role = firebase_client.get_role(firebase_client.get_db(sa_path), uid)
        except firebase_client.AuthServiceError as e:
            st.error(str(e))
            return
    if role not in ROLES:
        st.error("역할이 등록되지 않은 계정입니다. 관리 담당에게 문의하세요.")
        return
    st.session_state["uid"] = uid
    st.session_state["role"] = role
    st.session_state["email"] = email
    st.rerun()


def _login_screen():
    _, center, _ = st.columns([0.8, 2, 0.8])
    with center:
        st.space("large")
        with st.container(border=True):
            st.subheader(APP_NAME)
            st.caption(APP_DESC)
            settings = _firebase_settings()
            if settings is not None:
                _firebase_login(*settings)
            elif _dev_login_enabled():
                _fake_login()
            else:
                st.error(NO_SETTINGS_MESSAGE, icon=":material/lock:")
        st.caption(NOTICE)


def _user_card():
    role = st.session_state["role"]
    # 사용자 메뉴를 상단 메뉴 줄 오른쪽 끝에 고정한다. Streamlit에 머리줄에 위젯을 넣는 기능이 없어서
    # key로 붙는 클래스(st-key-user_menu)만 CSS로 띄운다
    st.html(
        "<style>.st-key-user_menu{position:fixed;top:0.5rem;right:1.5rem;z-index:999991;width:auto;}</style>"
    )
    with st.container(key="user_menu"):
        with st.popover(st.session_state.get("email", st.session_state["uid"]), icon=":material/account_circle:"):
            # 상자 폭은 안의 내용에 맞춰지므로, 긴 안내문이 한 줄로 늘어나지 않게 폭을 정해 둔다
            with st.container(width=240):
                st.badge(ROLES[role], color=ROLE_COLORS[role])
                if st.button("로그아웃", width="stretch"):
                    logout()
                    st.rerun()
                st.caption(NOTICE)  

def login_box():
    if "uid" in st.session_state and _firebase_settings() is None and not _dev_login_enabled():
        # 개발 모드가 꺼졌는데 남아 있는 가짜 로그인은 끊는다
        logout()
    if "uid" in st.session_state:
        _user_card()
        if _firebase_settings() is None:
            # 서버에 secrets.toml이 빠진 채 배포되면 누구나 관리 담당으로 들어올 수 있어서, 모든 화면에서 눈에 띄게 알린다
            st.error(DEV_MODE_WARNING, icon=":material/warning:")
    else:
        _login_screen()


def logout():
    # 같은 브라우저로 다음 사람이 로그인할 때 검색어·고른 케이스·ROI 같은 화면 상태가 이어지지 않게 전부 비운다
    st.session_state.clear()


def require_login():
    login_box()
    if "uid" not in st.session_state:
        st.stop()
    return st.session_state["uid"], st.session_state["role"]    