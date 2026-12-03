import streamlit as st

from modules.auth import APP_NAME, require_login
from modules.case_list import show_case_lists
from modules.recommendation_ui import show_recommendation

st.set_page_config(page_title=APP_NAME, layout="wide")


def case_list_page():
    uid, role = require_login()
    show_case_lists(uid, role)


def recommend_page():
    require_login()
    show_recommendation()


case_list = st.Page(case_list_page, title="케이스 목록", icon=":material/list:", default=True)
register = st.Page("views/register.py", title="케이스 등록", icon=":material/upload_file:")
viewer = st.Page("views/viewer.py", title="영상 판독", icon=":material/image:")
recommend = st.Page(recommend_page, title="필터 추천", icon=":material/auto_awesome:")

# 역할별로 필요한 메뉴만 보여줌 (권한 검사는 각 페이지와 함수 안에서 따로 함)
MENUS = {
    "register": [case_list, register, viewer],
    "reviewer": [case_list, viewer, recommend],
    "admin": [case_list, register, viewer, recommend],
}

# 로그인 전에는 메뉴를 숨긴 채 전체 페이지를 등록함. 각 페이지의 require_login()이 로그인 화면만 보여주고,
# /viewer 같은 주소에서 새로고침해도 로그인 후 그 페이지로 바로 돌아옴
# 화면 파일 폴더를 pages/라고 하면 Streamlit이 사이드바 메뉴를 자동으로 만들어서 views/로 둠
if "uid" not in st.session_state:
    st.navigation(MENUS["admin"], position="hidden").run()
else:
    st.navigation(MENUS[st.session_state["role"]], position="top").run()