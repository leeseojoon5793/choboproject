"""DICOM 읽기·쓰기를 한곳에 모은 모듈. 앱의 모든 영상 읽기는 여기를 거친다.

흐름: DICOM 파일 → HU 배열(float32) → 창(window) 적용 → 8비트 배열(uint8)
- 필터·ROI·측정·추천 알고리즘은 지금처럼 8비트 배열만 받으면 된다. apply_window 결과를 넘긴다.
- 창 계산식은 예전 PNG 변환(scripts/prepare_ct_series.py)과 같아서, 같은 DICOM이면 PNG와 똑같은 배열이 나온다.
- 디스크에는 DICOM만 저장한다. 8비트 배열은 메모리에서만 쓴다.

주요 함수
- read_dicom(원본) → CtSlice      : 파일 경로·bytes·파일 객체 모두 받는다
- check_upload(bytes) → CtSlice   : 업로드용. 크기·형식·CT 여부·영상 크기를 검사하고 이유를 담아 DicomError
- apply_window(hu, center, width) : HU → uint8 (2차원·3차원 모두)
- window_to_hu(img, center, width): uint8 → HU (처리 결과를 DICOM으로 저장할 때)
- read_series(원본 목록) → CtSeries: 위치 순서로 정렬한 3차원 HU 볼륨과 간격 정보
- anonymize(ds, case_id)          : 저장 전에 환자 식별 정보를 지운다
- dataset_from_hu(hu, ...) / to_bytes(ds) : 처리 결과 등을 DICOM으로 저장할 때
"""
from __future__ import annotations

import copy
import io
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import BinaryIO, Iterable

import numpy as np
import pydicom
from pydicom.dataset import Dataset, FileMetaDataset
from pydicom.errors import InvalidDicomError
from pydicom.uid import CTImageStorage, ExplicitVRLittleEndian, generate_uid
from pydicom.valuerep import DSfloat

# 예전 PNG를 만들 때 쓴 폐 창. 등록 케이스의 window_setting 기본값과 같다
DEFAULT_WINDOW = {"center": -600.0, "width": 1500.0}
MAX_DICOM_BYTES = 20 * 1024 * 1024  # .streamlit/config.toml의 maxUploadSize(20MB)와 맞춘다
MAX_IMAGE_DIMENSION = 4096
# 저장 전에 지우는 환자·기관 식별 정보 (TCIA 자료는 이미 비식별화돼 있지만, 업로드 자료는 알 수 없다)
IDENTIFYING_TAGS = (
    "PatientName", "PatientID", "PatientBirthDate", "PatientBirthTime", "PatientSex", "PatientAge",
    "PatientAddress", "PatientTelephoneNumbers", "OtherPatientIDs", "OtherPatientNames",
    "PatientMotherBirthName", "MilitaryRank", "EthnicGroup", "PatientComments",
    "ReferringPhysicianName", "PerformingPhysicianName", "OperatorsName", "PhysiciansOfRecord",
    "InstitutionName", "InstitutionAddress", "InstitutionalDepartmentName", "StationName",
    "AccessionNumber", "StudyID", "RequestingPhysician", "DeviceSerialNumber",
)


class DicomError(ValueError):
    """DICOM을 읽거나 검사하다 생긴 문제. 메시지는 화면에 그대로 보여 줄 수 있게 쓴다."""


@dataclass(frozen=True)
class CtSlice:
    """CT 한 장. hu는 (높이, 너비) float32 배열이고 나머지는 헤더에서 읽은 촬영 정보다. 없는 값은 None."""

    hu: np.ndarray
    pixel_spacing_mm: tuple[float, float] | None = None  # (행 간격, 열 간격)
    slice_thickness_mm: float | None = None
    z_mm: float | None = None  # 몸 길이 방향 위치 (ImagePositionPatient의 z, 없으면 SliceLocation)
    instance_number: int | None = None
    window: dict | None = None  # 헤더에 적힌 창 {"center", "width"}
    manufacturer: str = ""
    model: str = ""
    body_part: str = ""
    series_uid: str = ""
    sop_uid: str = ""
    dataset: Dataset | None = field(default=None, repr=False, compare=False)

    @property
    def shape(self) -> tuple[int, int]:
        return self.hu.shape

    def info(self) -> dict:
        """케이스·슬라이스 저장이나 화면 표시에 쓰는 촬영 정보 (JSON으로 저장 가능한 값만)."""
        return {
            "manufacturer": self.manufacturer,
            "model": self.model,
            "body_part": self.body_part,
            "slice_thickness_mm": self.slice_thickness_mm,
            "pixel_spacing_mm": list(self.pixel_spacing_mm) if self.pixel_spacing_mm else None,
            "z_mm": self.z_mm,
            "instance_number": self.instance_number,
            "rows": self.shape[0],
            "columns": self.shape[1],
        }


@dataclass(frozen=True)
class CtSeries:
    """위치 순서로 정렬한 CT 시리즈. volume은 (장 수, 높이, 너비) float32 HU."""

    volume: np.ndarray
    slices: tuple[CtSlice, ...]
    pixel_spacing_mm: tuple[float, float] | None
    slice_spacing_mm: float | None

    def spacing(self) -> dict | None:
        """modules.volume.reslice가 받는 {"pixel": [행 mm, 열 mm], "slice": mm}. 간격을 모르면 None."""
        if self.pixel_spacing_mm is None or not self.slice_spacing_mm:
            return None
        return {"pixel": list(self.pixel_spacing_mm), "slice": self.slice_spacing_mm}


# ---------- 읽기 ----------

def _open(source) -> Dataset:
    """경로·bytes·파일 객체에서 DICOM을 연다. DICOM이 아니면 DicomError."""
    try:
        if isinstance(source, (bytes, bytearray, memoryview)):
            return pydicom.dcmread(io.BytesIO(bytes(source)))
        if isinstance(source, (str, Path)):
            return pydicom.dcmread(Path(source))
        return pydicom.dcmread(source)
    except InvalidDicomError:
        raise DicomError("DICOM 파일이 아닙니다. (.dcm 파일인지 확인해 주세요)") from None
    except FileNotFoundError:
        raise DicomError(f"DICOM 파일을 찾을 수 없습니다: {source}") from None
    except (OSError, ValueError, EOFError, KeyError, TypeError) as e:
        raise DicomError(f"DICOM 파일이 손상되어 읽을 수 없습니다: {type(e).__name__}") from None


def _float(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if np.isfinite(number) else None


def _first(value):
    """창 값처럼 여러 개가 들어올 수 있는 태그의 첫 값."""
    if isinstance(value, (list, tuple, pydicom.multival.MultiValue)):
        return value[0] if len(value) else None
    return value


def _text(ds: Dataset, name: str) -> str:
    value = getattr(ds, name, "")
    return str(value).strip() if value is not None else ""


def to_hu(ds: Dataset) -> np.ndarray:
    """픽셀 값을 HU(float32)로 바꾼다: 값 × RescaleSlope + RescaleIntercept."""
    _check_pixel_format(ds)
    try:
        pixels = ds.pixel_array
    except (NotImplementedError, RuntimeError) as e:
        # 압축(JPEG 등)된 DICOM은 추가 라이브러리가 필요하다
        raise DicomError(f"압축된 DICOM은 지원하지 않습니다. 압축하지 않은 DICOM으로 저장해 주세요. ({e.__class__.__name__})") from None
    except (AttributeError, ValueError, KeyError) as e:
        raise DicomError(f"영상 데이터를 읽을 수 없습니다: {type(e).__name__}") from None
    slope = _float(getattr(ds, "RescaleSlope", 1)) or 1.0
    intercept = _float(getattr(ds, "RescaleIntercept", 0)) or 0.0
    return pixels.astype(np.float32) * np.float32(slope) + np.float32(intercept)


def _check_pixel_format(ds: Dataset) -> None:
    if "PixelData" not in ds:
        raise DicomError("영상 데이터가 없는 DICOM입니다.")
    if int(getattr(ds, "SamplesPerPixel", 1)) != 1:
        raise DicomError("흑백 영상만 지원합니다.")
    if int(getattr(ds, "NumberOfFrames", 1) or 1) != 1:
        raise DicomError("여러 장이 한 파일에 든 DICOM은 지원하지 않습니다. 한 장씩 저장된 파일을 올려 주세요.")
    rows, cols = int(getattr(ds, "Rows", 0) or 0), int(getattr(ds, "Columns", 0) or 0)
    if rows < 1 or cols < 1:
        raise DicomError("영상 크기 정보(Rows, Columns)가 없습니다.")
    if rows > MAX_IMAGE_DIMENSION or cols > MAX_IMAGE_DIMENSION:
        raise DicomError(f"영상이 너무 큽니다. 가로·세로 {MAX_IMAGE_DIMENSION}픽셀 이하만 올릴 수 있습니다. ({cols}×{rows})")


def _slice_from_dataset(ds: Dataset, hu: np.ndarray) -> CtSlice:
    spacing = getattr(ds, "PixelSpacing", None)
    pixel_spacing = None
    if spacing is not None and len(spacing) == 2:
        row_mm, col_mm = _float(spacing[0]), _float(spacing[1])
        if row_mm and col_mm and row_mm > 0 and col_mm > 0:
            pixel_spacing = (row_mm, col_mm)
    position = getattr(ds, "ImagePositionPatient", None)
    z_mm = _float(position[2]) if position is not None and len(position) == 3 else None
    if z_mm is None:
        z_mm = _float(getattr(ds, "SliceLocation", None))
    center, width = _float(_first(getattr(ds, "WindowCenter", None))), _float(_first(getattr(ds, "WindowWidth", None)))
    instance = getattr(ds, "InstanceNumber", None)
    thickness = _float(getattr(ds, "SliceThickness", None))
    return CtSlice(
        hu=hu,
        pixel_spacing_mm=pixel_spacing,
        slice_thickness_mm=thickness if thickness and thickness > 0 else None,
        z_mm=z_mm,
        instance_number=int(instance) if instance not in (None, "") else None,
        window={"center": center, "width": width} if center is not None and width and width > 0 else None,
        manufacturer=_text(ds, "Manufacturer"),
        model=_text(ds, "ManufacturerModelName"),
        body_part=_text(ds, "BodyPartExamined"),
        series_uid=_text(ds, "SeriesInstanceUID"),
        sop_uid=_text(ds, "SOPInstanceUID"),
        dataset=ds,
    )


def read_dicom(source: bytes | str | Path | BinaryIO) -> CtSlice:
    """DICOM 한 장을 읽어 HU와 촬영 정보를 돌려준다. 문제가 있으면 이유를 담아 DicomError."""
    ds = _open(source)
    return _slice_from_dataset(ds, to_hu(ds))


def read_header(source: bytes | str | Path | BinaryIO) -> Dataset:
    """영상 데이터 없이 헤더만 읽는다 (목록에서 촬영 정보만 필요할 때 빠르다)."""
    try:
        if isinstance(source, (bytes, bytearray, memoryview)):
            return pydicom.dcmread(io.BytesIO(bytes(source)), stop_before_pixels=True)
        return pydicom.dcmread(source, stop_before_pixels=True)
    except InvalidDicomError:
        raise DicomError("DICOM 파일이 아닙니다. (.dcm 파일인지 확인해 주세요)") from None
    except FileNotFoundError:
        raise DicomError(f"DICOM 파일을 찾을 수 없습니다: {source}") from None
    except (OSError, ValueError, EOFError, KeyError, TypeError) as e:
        raise DicomError(f"DICOM 파일이 손상되어 읽을 수 없습니다: {type(e).__name__}") from None


def check_upload(data: bytes, allowed_modalities: tuple[str, ...] = ("CT",)) -> CtSlice:
    """업로드한 파일을 검사한다. 크기, DICOM 형식, 검사 종류(CT), 흑백·한 장, 영상 크기, HU 변환까지 확인한다."""
    if not isinstance(data, (bytes, bytearray, memoryview)) or len(data) == 0:
        raise DicomError("빈 파일입니다.")
    if len(data) > MAX_DICOM_BYTES:
        raise DicomError(f"파일이 너무 큽니다. {MAX_DICOM_BYTES // (1024 * 1024)}MB 이하만 올릴 수 있습니다.")
    ds = _open(data)
    modality = _text(ds, "Modality").upper()
    if allowed_modalities and modality not in allowed_modalities:
        raise DicomError(f"CT 영상만 올릴 수 있습니다. (이 파일의 검사 종류: {modality or '없음'})")
    return _slice_from_dataset(ds, to_hu(ds))


# ---------- 창 적용 ----------

def apply_window(hu: np.ndarray, center: float = DEFAULT_WINDOW["center"], width: float = DEFAULT_WINDOW["width"]) -> np.ndarray:
    """HU를 창(center, width)으로 잘라 0~255 uint8로 바꾼다. 2차원·3차원 모두 된다.

    계산식은 예전 PNG 변환과 같다: clip(hu, 하한, 상한) → (hu - 하한) / width × 255 → 반올림.
    """
    center, width = _float(center), _float(width)
    if center is None or width is None or width <= 0:
        raise ValueError("창 너비는 0보다 큰 숫자여야 합니다.")
    hu = np.asarray(hu, dtype=np.float32)
    low = center - width / 2.0
    high = center + width / 2.0
    return ((np.clip(hu, low, high) - low) / width * 255.0).round().astype(np.uint8)


def window_to_hu(img: np.ndarray, center: float = DEFAULT_WINDOW["center"], width: float = DEFAULT_WINDOW["width"]) -> np.ndarray:
    """apply_window의 반대: 8비트 배열(필터 결과 등)을 창 범위 안의 HU(float32)로 되돌린다.

    처리 결과를 DICOM으로 저장할 때 쓴다 (dataset_from_hu에 넘긴다). 창 밖에서 잘린 값은 되살릴 수 없어서
    0은 창 하한, 255는 창 상한이 된다. 반올림 오차는 한 칸(width/255 HU)의 절반 이하다.
    """
    center, width = _float(center), _float(width)
    if center is None or width is None or width <= 0:
        raise ValueError("창 너비는 0보다 큰 숫자여야 합니다.")
    img = np.asarray(img)
    if img.dtype != np.uint8:
        raise ValueError("8비트(uint8) 영상만 되돌릴 수 있습니다.")
    low = center - width / 2.0
    return (img.astype(np.float32) / 255.0 * width + low).astype(np.float32)


def window_of(case_or_window: dict | None) -> dict:
    """케이스(window_setting을 가진 dict)나 창 dict에서 {"center", "width"}를 꺼낸다. 없거나 잘못되면 기본 폐 창."""
    window = case_or_window or {}
    if "window_setting" in window:
        window = window.get("window_setting") or {}
    center, width = _float(window.get("center")), _float(window.get("width"))
    if center is None or width is None or width <= 0:
        return dict(DEFAULT_WINDOW)
    return {"center": center, "width": width}


def load_image(source, window: dict | None = None) -> np.ndarray:
    """DICOM 한 장을 읽어 창을 적용한 8비트 배열로. 필터·ROI·추천에 넘기는 영상은 이것을 쓰면 된다."""
    w = window_of(window)
    return apply_window(read_dicom(source).hu, w["center"], w["width"])


# ---------- 시리즈 ----------

def read_series(sources: Iterable) -> CtSeries:
    """여러 장을 읽어 머리 쪽부터(z가 큰 쪽부터) 쌓는다. z가 없으면 InstanceNumber, 그것도 없으면 받은 순서.

    장마다 영상 크기가 다르면 DicomError. 슬라이스 간격은 위치 차이의 중앙값(없으면 SliceThickness).
    """
    slices = [read_dicom(s) for s in sources]
    if not slices:
        raise DicomError("슬라이스가 없습니다.")
    shapes = {s.shape for s in slices}
    if len(shapes) != 1:
        raise DicomError("시리즈 안에 영상 크기가 다른 슬라이스가 있습니다.")

    if all(s.z_mm is not None for s in slices):
        ordered = sorted(slices, key=lambda s: -s.z_mm)  # 머리 쪽(z가 큰 쪽)부터
    elif all(s.instance_number is not None for s in slices):
        ordered = sorted(slices, key=lambda s: s.instance_number)
    else:
        ordered = slices

    slice_spacing = None
    if len(ordered) > 1 and all(s.z_mm is not None for s in ordered):
        gaps = np.diff([s.z_mm for s in ordered])
        if np.any(gaps == 0):
            raise DicomError("같은 위치의 슬라이스가 두 번 들어 있습니다. 중복 파일을 확인해 주세요.")
        slice_spacing = round(float(np.median(np.abs(gaps))), 4)
    if slice_spacing is None:
        slice_spacing = ordered[0].slice_thickness_mm

    return CtSeries(
        volume=np.stack([s.hu for s in ordered]),
        slices=tuple(ordered),
        pixel_spacing_mm=ordered[0].pixel_spacing_mm,
        slice_spacing_mm=slice_spacing,
    )


# ---------- 익명화·쓰기 ----------

def identifying_fields(ds: Dataset) -> list[str]:
    """값이 들어 있는 식별 정보 태그 이름 목록 (경고·기록용)."""
    return [name for name in IDENTIFYING_TAGS if _text(ds, name)]


def anonymize(ds: Dataset, case_id: str) -> Dataset:
    """식별 정보를 지운 복사본을 돌려준다. 환자 이름·ID는 케이스 ID로 바꾸고, 원본 ds는 건드리지 않는다.

    개인 태그(제조사 전용 태그)도 지운다. UID는 원본 시리즈와 연결이 필요해서 그대로 둔다.
    """
    # ds.copy()는 얕은 복사라 값을 바꾸면 원본도 바뀐다. 원본을 지키려고 깊은 복사를 쓴다
    clean = copy.deepcopy(ds)
    for name in IDENTIFYING_TAGS:
        if name in clean:
            delattr(clean, name)
    clean.remove_private_tags()
    clean.PatientName = case_id
    clean.PatientID = case_id
    clean.PatientIdentityRemoved = "YES"
    return clean


def dataset_from_hu(
    hu: np.ndarray,
    *,
    case_id: str,
    pixel_spacing_mm: tuple[float, float] | list[float] | None = None,
    slice_thickness_mm: float | None = None,
    z_mm: float | None = None,
    instance_number: int = 1,
    window: dict | None = None,
    series_uid: str | None = None,
    study_uid: str | None = None,
    frame_uid: str | None = None,
    series_description: str = "",
    derived: bool = False,
    manufacturer: str = "",
    model: str = "",
    body_part: str = "CHEST",
) -> Dataset:
    """HU 배열로 압축하지 않은 CT DICOM을 만든다. 처리 결과 저장이나 테스트용 가짜 DICOM에 쓴다.

    값은 HU를 반올림한 int16으로 저장한다 (RescaleSlope 1, RescaleIntercept 0이라 저장값 = HU).
    derived=True면 처리 결과 영상임을 표시한다 (ImageType DERIVED\\SECONDARY).
    """
    hu = np.asarray(hu)
    if hu.ndim != 2:
        raise ValueError("2차원 배열만 저장할 수 있습니다.")
    if hu.shape[0] > MAX_IMAGE_DIMENSION or hu.shape[1] > MAX_IMAGE_DIMENSION:
        raise ValueError(f"영상이 너무 큽니다. 가로·세로 {MAX_IMAGE_DIMENSION}픽셀 이하만 저장할 수 있습니다.")
    if not np.all(np.isfinite(hu)):
        raise ValueError("영상에 NaN이나 무한대 값이 있습니다.")
    pixels = np.clip(np.rint(hu), -32768, 32767).astype(np.int16)

    now = datetime.now(timezone.utc)
    sop_uid = generate_uid()
    meta = FileMetaDataset()
    meta.MediaStorageSOPClassUID = CTImageStorage
    meta.MediaStorageSOPInstanceUID = sop_uid
    meta.TransferSyntaxUID = ExplicitVRLittleEndian

    ds = Dataset()
    ds.file_meta = meta
    ds.SOPClassUID = CTImageStorage
    ds.SOPInstanceUID = sop_uid
    ds.StudyInstanceUID = study_uid or generate_uid()
    ds.SeriesInstanceUID = series_uid or generate_uid()
    ds.FrameOfReferenceUID = frame_uid or generate_uid()
    ds.Modality = "CT"
    ds.ImageType = ["DERIVED", "SECONDARY"] if derived else ["ORIGINAL", "PRIMARY", "AXIAL"]
    ds.PatientName = case_id
    ds.PatientID = case_id
    ds.PatientIdentityRemoved = "YES"
    ds.ContentDate = now.strftime("%Y%m%d")
    ds.ContentTime = now.strftime("%H%M%S")
    ds.SeriesDescription = series_description
    ds.Manufacturer = manufacturer
    ds.ManufacturerModelName = model
    ds.BodyPartExamined = body_part
    ds.InstanceNumber = int(instance_number)
    if z_mm is not None:
        ds.ImagePositionPatient = [_ds_number(0), _ds_number(0), _ds_number(z_mm)]
        ds.SliceLocation = _ds_number(z_mm)
    ds.ImageOrientationPatient = [1, 0, 0, 0, 1, 0]
    if pixel_spacing_mm is not None:
        ds.PixelSpacing = [_ds_number(pixel_spacing_mm[0]), _ds_number(pixel_spacing_mm[1])]
    if slice_thickness_mm is not None:
        ds.SliceThickness = _ds_number(slice_thickness_mm)
    w = window_of(window)
    ds.WindowCenter = _ds_number(w["center"])
    ds.WindowWidth = _ds_number(w["width"])
    ds.RescaleSlope = 1
    ds.RescaleIntercept = 0
    ds.RescaleType = "HU"

    ds.SamplesPerPixel = 1
    ds.PhotometricInterpretation = "MONOCHROME2"
    ds.Rows, ds.Columns = pixels.shape
    ds.BitsAllocated = 16
    ds.BitsStored = 16
    ds.HighBit = 15
    ds.PixelRepresentation = 1  # 부호 있는 정수
    ds.PixelData = pixels.tobytes()
    return ds


def _ds_number(value: float) -> DSfloat:
    """DICOM 숫자 칸(DS)은 16글자까지라, 긴 소수(예: 1/3)는 표준 길이로 줄여 넣는다 (다른 뷰어에서도 열리게)."""
    return DSfloat(float(value), auto_format=True)


def to_bytes(ds: Dataset) -> bytes:
    """DICOM 파일 bytes로 (파일 앞부분 128바이트 + DICM 포함, 다른 프로그램에서도 열린다)."""
    buffer = io.BytesIO()
    ds.save_as(buffer, enforce_file_format=True)
    return buffer.getvalue()
