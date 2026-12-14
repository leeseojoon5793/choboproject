from io import BytesIO

import numpy as np
import pydicom
import pytest

from modules.case_validator import (
    MAX_IMAGE_DIMENSION,
    CaseValidationError,
    check_image_dimensions,
    validate_image_file,
)
from modules.dicom_fake import make_slice_bytes
from modules.dicom_io import to_bytes


def _dicom(width, height, real=False):
    """헤더에 width×height라고 적힌 DICOM. real이 아니면 실제 영상은 작게 둬서 용량으로는 못 막는 파일을 만든다."""
    if real:
        return make_slice_bytes(hu=np.zeros((height, width)))
    ds = pydicom.dcmread(BytesIO(make_slice_bytes(size=16)))
    ds.Rows, ds.Columns = height, width
    return to_bytes(ds)


@pytest.fixture
def no_decode(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("영상을 다 풀기 전에 막혀야 합니다")

    monkeypatch.setattr("modules.dicom_io.check_upload", fail)


def test_reads_size_from_header():
    assert check_image_dimensions(_dicom(640, 512, real=True)) == (640, 512)


@pytest.mark.parametrize("width, height", [(MAX_IMAGE_DIMENSION + 1, 64), (64, 5000)])
def test_large_image_rejected_before_decoding(no_decode, width, height):
    data = _dicom(width, height)
    assert len(data) < 1024 * 1024  # 용량 제한으로는 막을 수 없는 작은 파일

    with pytest.raises(CaseValidationError, match="너무 큽니다"):
        validate_image_file("big.dcm", data)


def test_limit_itself_is_allowed():
    info = validate_image_file("edge.dcm", _dicom(MAX_IMAGE_DIMENSION, 64, real=True))
    assert (info["width"], info["height"]) == (MAX_IMAGE_DIMENSION, 64)


def test_normal_ct_slice_still_valid():
    info = validate_image_file("001.dcm", _dicom(512, 512, real=True))
    assert (info["width"], info["height"]) == (512, 512)


def test_garbage_bytes_rejected():
    with pytest.raises(CaseValidationError, match="손상"):
        check_image_dimensions(b"not an image at all")
