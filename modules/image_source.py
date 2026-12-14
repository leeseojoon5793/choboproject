"""화면(판독·추천)에서 케이스 영상을 읽는 곳. 모두 dicom_io를 거친다. Streamlit 없이 돌아간다.

- 화면 계산(필터·ROI·측정·추천)은 케이스 창으로 바꾼 8비트 영상을 그대로 쓴다.
- AI 폐 분할은 창에 잘리지 않은 HU를 바로 쓴다.
"""
from __future__ import annotations

import numpy as np

from modules.ct_quant import scan_conditions, scan_conditions_text
from modules.dicom_io import DicomError, apply_window, read_dicom, read_header, window_of
from modules.paths import data_path

LEGACY_MESSAGE = "DICOM이 아닌 예전 영상입니다. 원본 DICOM으로 케이스를 다시 등록해 주세요."


def _source(file_path: str):
    if not isinstance(file_path, str) or not file_path:
        raise DicomError("슬라이스 파일 경로가 없습니다.")
    if not file_path.lower().endswith(".dcm"):
        raise DicomError(LEGACY_MESSAGE)
    return data_path(file_path)


def load_slice_hu(file_path: str) -> np.ndarray:
    """슬라이스 한 장의 HU(float32)."""
    return read_dicom(_source(file_path)).hu


def load_slice(file_path: str, case_or_window=None) -> np.ndarray:
    """슬라이스 한 장을 케이스 창으로 바꾼 8비트 영상. 예전 PNG 화면과 같은 배열이다."""
    return apply_window(load_slice_hu(file_path), **window_of(case_or_window))


def load_volume_hu(file_paths) -> np.ndarray:
    """시리즈 전체 HU 볼륨 (슬라이스 수, 높이, 너비). 등록할 때 위치순으로 번호를 매기므로 받은 순서 그대로 쌓는다."""
    hus = [load_slice_hu(p) for p in file_paths]
    if not hus:
        raise DicomError("시리즈에 슬라이스가 없습니다.")
    if len({h.shape for h in hus}) != 1:
        raise DicomError("시리즈에 크기가 다른 슬라이스가 섞여 있습니다.")
    return np.stack(hus)


def load_volume(file_paths, case_or_window=None) -> np.ndarray:
    """관상·시상면용 8비트 볼륨."""
    return apply_window(load_volume_hu(file_paths), **window_of(case_or_window))


def slice_info(file_path: str) -> dict:
    """영상 없이 헤더만 읽은 촬영 정보 (장비, 두께, 간격, 위치)."""
    ds = read_header(_source(file_path))

    def num(value):
        try:
            return round(float(value), 3)
        except (TypeError, ValueError):
            return None

    spacing = ds.get("PixelSpacing")
    position = ds.get("ImagePositionPatient")
    z = num(position[2]) if position is not None and len(position) >= 3 else num(ds.get("SliceLocation"))
    return {
        "manufacturer": str(ds.get("Manufacturer", "") or "").strip(),
        "model": str(ds.get("ManufacturerModelName", "") or "").strip(),
        "slice_thickness_mm": num(ds.get("SliceThickness")),
        "pixel_spacing_mm": [num(spacing[0]), num(spacing[1])] if spacing is not None and len(spacing) >= 2 else None,
        "z_mm": z,
        "scan": scan_conditions(ds),
    }


def slice_info_text(info: dict) -> str:
    """화면 한 줄 표시용: "SIEMENS Somatom · 두께 1 mm · 간격 0.7×0.7 mm · 위치 -120.5 mm". 없는 값은 뺀다."""
    def fmt(v):
        return f"{v:g}"

    parts = []
    device = " ".join(x for x in (info.get("manufacturer"), info.get("model")) if x)
    if device:
        parts.append(device)
    if info.get("slice_thickness_mm") is not None:
        parts.append(f"두께 {fmt(info['slice_thickness_mm'])} mm")
    spacing = info.get("pixel_spacing_mm")
    if spacing and None not in spacing:
        parts.append(f"간격 {fmt(spacing[0])}×{fmt(spacing[1])} mm")
    if info.get("z_mm") is not None:
        parts.append(f"위치 {fmt(info['z_mm'])} mm")
    scan_text = scan_conditions_text(info.get("scan") or {})
    if scan_text:
        parts.append(scan_text)
    return " · ".join(parts) or "촬영 정보 없음"
