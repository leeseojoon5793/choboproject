import streamlit as st

from modules.auth import require_login
from modules.case_list import show_case_lists
from modules.recommendation_ui import show_recommendation

st.set_page_config(page_title="케이스 목록", layout="wide")

uid, role = require_login()

show_case_lists(uid, role)

st.divider()

show_recommendation()