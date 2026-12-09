import cv2
import numpy as np
import pytest

import modules.case_validator as case_validator
from modules.case_validator import (
    MAX_IMAGE_DIMENSION,
    CaseValidationError,
    check_image_dimensions,
    validate_image_file,
)


def _encode(width, height, ext=".png", channels=1):
    shape = (height, width) if channels == 1 else (height, width, channels)
    ok, encoded = cv2.imencode(ext, np.zeros(shape, dtype=np.uint8))
    assert ok
    return encoded.tobytes()


@pytest.fixture
def no_decode(monkeypatch):
    def fail(*args, **kwargs):
        raise AssertionError("영상을 다 풀기 전에 막혀야 합니다")

    monkeypatch.setattr(case_validator.cv2, "imdecode", fail)


def test_reads_size_from_header():
    assert check_image_dimensions(_encode(640, 512)) == (640, 512)


@pytest.mark.parametrize("width, height", [(MAX_IMAGE_DIMENSION + 1, 64), (64, 5000)])
def test_large_png_rejected_before_decoding(no_decode, width, height):
    data = _encode(width, height)
    assert len(data) < 1024 * 1024  # 용량 제한으로는 막을 수 없는 작은 파일

    with pytest.raises(CaseValidationError, match="너무 큽니다"):
        validate_image_file("big.png", data)


def test_large_jpeg_rejected(no_decode):
    with pytest.raises(CaseValidationError, match="너무 큽니다"):
        validate_image_file("big.jpg", _encode(5000, 64, ext=".jpg", channels=3))


def test_limit_itself_is_allowed():
    info = validate_image_file("edge.png", _encode(MAX_IMAGE_DIMENSION, 64))
    assert (info["width"], info["height"]) == (MAX_IMAGE_DIMENSION, 64)


def test_normal_ct_slice_still_valid():
    info = validate_image_file("001.png", _encode(512, 512))
    assert (info["width"], info["height"]) == (512, 512)


def test_garbage_bytes_rejected():
    with pytest.raises(CaseValidationError, match="손상"):
        check_image_dimensions(b"not an image at all")
