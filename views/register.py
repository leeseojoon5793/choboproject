import streamlit as st

from modules.auth import require_login
from modules.case_repository import register_case_series
from modules.case_validator import MAX_CASE_ID_LENGTH, MAX_TITLE_LENGTH, CaseValidationError
from modules.db import get_db_or_none
from modules.dicom_io import MAX_DICOM_BYTES

st.set_page_config(page_title="케이스 등록", layout="wide")
uid, role = require_login()

st.header("새 케이스 등록")

if role not in ("register", "admin"):
    st.warning("케이스 등록은 등록 담당(register) 또는 관리 담당(admin)만 이용할 수 있습니다.")
    st.stop()

st.caption(
    "CT DICOM(.dcm) 시리즈를 올리면 장비·부위·두께·픽셀 간격·슬라이스 간격을 파일에서 자동으로 읽습니다. "
    f"슬라이스 순서는 촬영 위치 순서로 정하고, 환자 정보는 지운 뒤 저장합니다. (한 장 최대 {MAX_DICOM_BYTES // (1024 * 1024)}MB)"
)

with st.form("register_case_form"):
    case_id = st.text_input("케이스 ID *", placeholder="예: C002", max_chars=MAX_CASE_ID_LENGTH)
    title = st.text_input("케이스 제목 *", placeholder="예: 저선량 흉부 CT 케이스 #2", max_chars=MAX_TITLE_LENGTH)
    uploaded_files = st.file_uploader(
        "저선량 CT DICOM 파일 (한 시리즈, 여러 장 선택 가능) *",
        type=["dcm"],
        accept_multiple_files=True,
    )
    submitted = st.form_submit_button("케이스 등록", type="primary")

if submitted:
    if not uploaded_files:
        st.error("최소 1장 이상의 DICOM 파일을 업로드해 주세요.")
    else:
        prepared_files = [(f.name, f.getvalue()) for f in uploaded_files]
        try:
            with st.spinner("DICOM을 검사하고 저장하는 중입니다..."):
                case_doc = register_case_series(
                    case_id=case_id,
                    title=title,
                    created_by=uid,
                    files=prepared_files,
                    firestore_client=get_db_or_none(),
                )
        except CaseValidationError as e:
            st.error(f"등록할 수 없습니다: {e}")
        except Exception as e:
            st.error(f"케이스 저장 중 오류가 발생했습니다: {e}")
        else:
            st.success(
                f"케이스 '{case_doc['case_id']}' 등록이 완료되었습니다 (총 {case_doc['total_slices']}장 슬라이스)"
            )
            spacing = case_doc.get("pixel_spacing_mm")
            device = " ".join(x for x in (case_doc.get("manufacturer"), case_doc.get("model")) if x) or "-"
            st.caption(
                f"장비 {device} · 부위 {case_doc.get('body_part') or '-'} · 두께 {case_doc.get('slice_thickness_mm') or '-'} mm · "
                + (
                    f"픽셀 간격 {spacing[0]}×{spacing[1]} mm · 슬라이스 간격 {case_doc['slice_spacing_mm']} mm (관상·시상면 가능)"
                    if spacing else "연속 시리즈가 아니어서 관상·시상면은 열지 않습니다"
                )
            )
