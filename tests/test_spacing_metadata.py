from io import BytesIO
from PIL import Image
import pytest

from modules.case_repository import register_case
from modules.case_validator import CaseValidationError, validate_spacing_metadata


def _sample_png_bytes(width: int = 128, height: int = 128) -> bytes:
    buf = BytesIO()
    Image.new("L", (width, height), color=100).save(buf, format="PNG")
    return buf.getvalue()


def test_validate_spacing_metadata_valid():
    px, sl = validate_spacing_metadata([0.7422, 0.7422], 3.0)
    assert px == [0.7422, 0.7422]
    assert sl == 3.0


def test_validate_spacing_metadata_none():
    px, sl = validate_spacing_metadata(None, None)
    assert px is None
    assert sl is None


@pytest.mark.parametrize(
    "bad_px,bad_sl",
    [
        ([0.7422, 0.7422], None),
        (None, 3.0),
        ([0.74], 3.0),
        ([0, 0.74], 3.0),
        ([-1.0, 0.74], 3.0),
        ("invalid", 3.0),
        ([0.74, 0.74], 0),
        ([0.74, 0.74], -2.5),
        ([0.74, 0.74], "abc"),
    ],
)
def test_validate_spacing_metadata_invalid(bad_px, bad_sl):
    with pytest.raises(CaseValidationError):
        validate_spacing_metadata(bad_px, bad_sl)


def test_register_case_persists_spacing_fields(tmp_path):
    case_doc = register_case(
        case_id="C002_3D_TEST",
        title="C002 연속 슬라이스 테스트",
        created_by="register-user",
        file_name="slice_017.png",
        file_bytes=_sample_png_bytes(),
        pixel_spacing_mm=[0.7422, 0.7422],
        slice_spacing_mm=3.0,
        total_slices=78,
        data_dir=tmp_path,
    )
    assert case_doc["pixel_spacing_mm"] == [0.7422, 0.7422]
    assert case_doc["slice_spacing_mm"] == 3.0


def test_register_case_none_spacing_backward_compatible(tmp_path):
    case_doc = register_case(
        case_id="C002_LEGACY_TEST",
        title="간격 미입력 일반 케이스 테스트",
        created_by="register-user",
        file_name="slice_001.png",
        file_bytes=_sample_png_bytes(),
        data_dir=tmp_path,
    )
    assert case_doc["pixel_spacing_mm"] is None
    assert case_doc["slice_spacing_mm"] is None


def test_validate_spacing_metadata_rounding():
    px, sl = validate_spacing_metadata([0.7421875, 0.7421875], 2.99999)
    assert px == [0.7422, 0.7422]
    assert sl == 3.0
