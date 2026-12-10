import numpy as np
import pydicom
import pytest
from io import BytesIO

from modules.case_repository import register_case
from modules.case_validator import (
    MAX_CASE_ID_LENGTH, MAX_TITLE_LENGTH, CaseValidationError, validate_case_id, validate_image_file,
)
from modules.dicom_fake import make_slice_bytes
from modules.dicom_io import to_bytes


def test_validate_image_file_accepts_ct_dicom():
    res = validate_image_file("1-001.DCM", make_slice_bytes(hu=np.zeros((64, 80))))
    assert res["file_format"] == "DICOM"
    assert (res["width"], res["height"]) == (80, 64)
    # DICOM은 확장자 없는 파일도 흔하다
    assert validate_image_file("IM0001", make_slice_bytes(size=64))["file_format"] == "DICOM"


def test_validate_image_file_rejects_invalid_extension():
    with pytest.raises(ValueError, match="DICOM"):
        validate_image_file("report.txt", b"hello")
    with pytest.raises(ValueError, match="DICOM"):
        validate_image_file("slice.png", make_slice_bytes(size=64))


def test_validate_image_file_rejects_corrupted_bytes():
    with pytest.raises(ValueError, match="손상되었거나"):
        validate_image_file("fake.dcm", b"not-a-real-image")


def test_validate_image_file_rejects_non_ct():
    ds = pydicom.dcmread(BytesIO(make_slice_bytes(size=64)))
    ds.Modality = "MR"
    with pytest.raises(CaseValidationError, match="CT 영상만"):
        validate_image_file("mr.dcm", to_bytes(ds))


def test_validate_case_id_duplicate_and_empty():
    existing = {"US-20261114-001", "US-20261114-002"}

    assert validate_case_id(" US-20261114-003 ", existing) == "US-20261114-003"

    with pytest.raises(ValueError, match="이미 등록된"):
        validate_case_id("US-20261114-001", existing)

    with pytest.raises(ValueError, match="케이스 ID를 입력"):
        validate_case_id("   ", existing)


def test_case_id_length_limit():
    assert validate_case_id("C" * MAX_CASE_ID_LENGTH) == "C" * MAX_CASE_ID_LENGTH
    with pytest.raises(CaseValidationError, match=f"{MAX_CASE_ID_LENGTH}자"):
        validate_case_id("C" * (MAX_CASE_ID_LENGTH + 1))


def test_register_case_rejects_long_title_without_saving(tmp_path):
    with pytest.raises(CaseValidationError, match=f"{MAX_TITLE_LENGTH}자"):
        register_case("C001", "가" * (MAX_TITLE_LENGTH + 1), "reg-1", data_dir=tmp_path)
    assert not (tmp_path / "cases_local.json").exists()

    case = register_case("C001", "가" * MAX_TITLE_LENGTH, "reg-1", data_dir=tmp_path)
    assert len(case["title"]) == MAX_TITLE_LENGTH
