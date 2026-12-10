import io
import re
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

ALLOWED_EXTENSIONS = {".png", ".jpg", ".jpeg"}
MAX_FILE_SIZE_BYTES = 20 * 1024 * 1024  # 20MB
# CT 슬라이스는 보통 512×512. PNG는 압축이 잘 돼서 용량만으로는 큰 영상을 막지 못한다
MAX_IMAGE_DIMENSION = 4096
MIN_IMAGE_DIMENSION = 64
CASE_ID_PATTERN = re.compile(r"^[A-Za-z0-9_-]+$")
# 케이스 ID는 그대로 폴더·파일 이름과 Firestore 문서 ID가 된다
MAX_CASE_ID_LENGTH = 50
MAX_TITLE_LENGTH = 100


class CaseValidationError(ValueError):
    """케이스 입력 데이터 및 업로드 영상 검증 실패 시 발생하는 예외."""


def validate_case_id(
    case_id: str,
    existing_ids: set[str] | list[str] | None = None,
    firestore_client=None,
) -> str:
    """케이스 ID 형식(영문·숫자·-·_) 및 중복 여부를 검증한다."""
    if not isinstance(case_id, str) or not case_id.strip():
        raise CaseValidationError("케이스 ID를 입력해 주세요.")

    cleaned = case_id.strip()
    if len(cleaned) > MAX_CASE_ID_LENGTH:
        raise CaseValidationError(f"케이스 ID는 {MAX_CASE_ID_LENGTH}자 이하로 입력해 주세요.")
    if not CASE_ID_PATTERN.match(cleaned):
        raise CaseValidationError(
            "케이스 ID는 영문, 숫자, 하이픈(-), 언더스코어(_)만 사용할 수 있습니다."
        )

    if firestore_client is not None:
        doc_snap = firestore_client.collection("cases").document(cleaned).get()
        if getattr(doc_snap, "exists", False):
            raise CaseValidationError(f"이미 등록된 케이스 ID입니다: {cleaned}")

    if existing_ids is not None and cleaned in set(existing_ids):
        raise CaseValidationError(f"이미 등록된 케이스 ID입니다: {cleaned}")

    return cleaned


def check_image_dimensions(file_bytes: bytes) -> tuple[int, int]:
    """영상을 전부 풀기 전에 파일 머리 부분만 읽어 (가로, 세로)를 확인한다. 너무 크면 거부한다."""
    try:
        with Image.open(io.BytesIO(file_bytes)) as header:
            width, height = header.size
    except Image.DecompressionBombError:
        width = height = MAX_IMAGE_DIMENSION + 1
    except (UnidentifiedImageError, OSError):
        raise CaseValidationError("손상되었거나 올바른 이미지 파일이 아닙니다.")
    if width > MAX_IMAGE_DIMENSION or height > MAX_IMAGE_DIMENSION:
        raise CaseValidationError(
            f"이미지 해상도가 너무 큽니다. 최대 {MAX_IMAGE_DIMENSION}x{MAX_IMAGE_DIMENSION}까지 올릴 수 있습니다."
        )
    return width, height


def validate_image_file(file_name: str, file_bytes: bytes) -> dict:
    """OpenCV를 사용해 업로드된 이미지의 확장자, 용량, 디코딩 가능 여부, 최소 해상도를 검증한다."""
    if not file_name or not isinstance(file_name, str):
        raise CaseValidationError("파일 이름이 올바르지 않습니다.")

    ext = Path(file_name).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise CaseValidationError(
            f"지원하지 않는 파일 형식(확장자)입니다({ext}). PNG 또는 JPEG 파일만 업로드할 수 있습니다."
        )

    if not file_bytes or len(file_bytes) == 0:
        raise CaseValidationError("비어 있는 파일입니다.")

    if len(file_bytes) > MAX_FILE_SIZE_BYTES:
        raise CaseValidationError("파일 크기가 20MB를 초과합니다.")

    check_image_dimensions(file_bytes)
    buf = np.frombuffer(file_bytes, dtype=np.uint8)
    decoded = cv2.imdecode(buf, cv2.IMREAD_UNCHANGED)
    if decoded is None or decoded.size == 0:
        raise CaseValidationError("손상되었거나 올바른 이미지 파일이 아닙니다.")

    height, width = decoded.shape[:2]
    channels = 1 if decoded.ndim == 2 else decoded.shape[2]
    mode = "L" if channels == 1 else ("RGBA" if channels == 4 else "RGB")
    fmt = "PNG" if ext == ".png" else "JPEG"

    if width < MIN_IMAGE_DIMENSION or height < MIN_IMAGE_DIMENSION:
        raise CaseValidationError(
            f"이미지 해상도가 너무 작습니다({width}x{height}). 최소 {MIN_IMAGE_DIMENSION}x{MIN_IMAGE_DIMENSION} 이상이어야 합니다."
        )

    return {
        "extension": ext,
        "file_format": fmt,
        "width": int(width),
        "height": int(height),
        "mode": mode,
        "size_bytes": len(file_bytes),
    }


def validate_spacing_metadata(
    pixel_spacing_mm: list[float] | tuple[float, float] | None,
    slice_spacing_mm: float | int | None,
) -> tuple[list[float] | None, float | None]:
    """픽셀 간격 [행, 열](mm)과 슬라이스 간격(mm)의 유효성을 검증하고 정규화한다."""
    if pixel_spacing_mm is None and slice_spacing_mm is None:
        return None, None
    if pixel_spacing_mm is None or slice_spacing_mm is None:
        raise CaseValidationError(
            "pixel_spacing_mm과 slice_spacing_mm은 둘 다 입력하거나 둘 다 비워 두어야 합니다."
        )

    if (
        not isinstance(pixel_spacing_mm, (list, tuple))
        or len(pixel_spacing_mm) != 2
    ):
        raise CaseValidationError("pixel_spacing_mm은 [행, 열] 형태의 2개 숫자여야 합니다.")
    try:
        row_sp = float(pixel_spacing_mm[0])
        col_sp = float(pixel_spacing_mm[1])
    except (TypeError, ValueError):
        raise CaseValidationError("pixel_spacing_mm 값은 숫자여야 합니다.")
    if row_sp <= 0 or col_sp <= 0:
        raise CaseValidationError("pixel_spacing_mm 값은 0보다 커야 합니다.")
    cleaned_pixel = [round(row_sp, 4), round(col_sp, 4)]

    try:
        cleaned_slice = round(float(slice_spacing_mm), 4)
    except (TypeError, ValueError):
        raise CaseValidationError("slice_spacing_mm 값은 숫자여야 합니다.")
    if cleaned_slice <= 0:
        raise CaseValidationError("slice_spacing_mm 값은 0보다 커야 합니다.")

    return cleaned_pixel, cleaned_slice
