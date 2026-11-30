import streamlit as st

from modules.auth import APP_NAME, require_login
from modules.case_list import show_case_lists
from modules.recommendation_ui import show_recommendation

st.set_page_config(page_title=APP_NAME, layout="wide")

# 로그인 전이면 로그인 화면만 보여주고 멈춤. 사용자 카드는 각 페이지의 require_login()이 그림
if "uid" not in st.session_state:
    require_login()
role = st.session_state["role"]


def case_list_page():
    uid, role = require_login()
    show_case_lists(uid, role)


def recommend_page():
    require_login()
    show_recommendation()


case_list = st.Page(case_list_page, title="케이스 목록", icon=":material/list:", default=True)
register = st.Page("pages/register.py", title="케이스 등록", icon=":material/upload_file:")
viewer = st.Page("pages/viewer.py", title="영상 판독", icon=":material/image:")
recommend = st.Page(recommend_page, title="필터 추천", icon=":material/auto_awesome:")

# 역할별로 필요한 메뉴만 보여줌 (권한 검사는 각 페이지와 함수 안에서 따로 함)
MENUS = {
    "register": [case_list, register, viewer],
    "reviewer": [case_list, viewer, recommend],
    "admin": [case_list, register, viewer, recommend],
}

st.navigation(MENUS[role]).run()