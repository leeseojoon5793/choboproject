"""DICOM HU로 가능한 정량 계산 (역할 C). Streamlit 없이 돌아간다.

- ROI HU 통계: 평균 HU(밀도)와 표준편차 HU(잡음, CT 화질의 표준 지표)
- 폐기종 지표 LAA-950: 폐 안에서 -950 HU 미만인 비율(%) (Low Attenuation Area)
- 촬영 조건: 관전압(kVp), 관전류·시간(mAs), 선량(CTDIvol), 재구성 커널
- MIP(최대값 투영): 두께(slab) 안에서 가장 큰 HU만 남겨 결절·혈관을 찾기 쉽게 한 보기
"""
from __future__ import annotations

import math

import numpy as np

from modules.dicom_io import window_of, window_to_hu
from modules.roi import crop_roi

LAA_THRESHOLD_HU = -950.0


# ---------- ROI HU ----------

def roi_hu_stats(hu: np.ndarray, roi: dict) -> dict:
    """진짜 HU 영상의 ROI 통계 {"mean", "std", "min", "max", "count"} (HU)."""
    region = crop_roi(np.asarray(hu), roi).astype(np.float64)
    return {
        "mean": float(region.mean()),
        "std": float(region.std()),
        "min": float(region.min()),
        "max": float(region.max()),
        "count": int(region.size),
    }


def windowed_roi_hu_stats(img: np.ndarray, roi: dict, window=None) -> dict:
    """창을 적용한 8비트 영상(필터 결과)의 ROI 통계를 HU로. 창 안의 값만 담겨 있어 창 밖은 창 끝값이 된다."""
    w = window_of(window)
    return roi_hu_stats(window_to_hu(np.asarray(img), w["center"], w["width"]), roi)


def noise_change_percent(before_std: float, after_std: float) -> float | None:
    """잡음(표준편차) 변화율(%). 음수면 줄어든 것. 원본 잡음이 0이면 None."""
    if before_std <= 0:
        return None
    return (after_std - before_std) / before_std * 100.0


def roi_hu_text(before: dict, after: dict | None = None) -> str:
    """"평균 -852 HU · 잡음 41.2 → 18.0 HU (-56%)" 형태의 한 줄."""
    if after is None:
        return f"평균 {before['mean']:.0f} HU · 잡음(SD) {before['std']:.1f} HU"
    change = noise_change_percent(before["std"], after["std"])
    tail = "" if change is None else f" ({change:+.0f}%)"
    return (f"평균 {before['mean']:.0f} → {after['mean']:.0f} HU · "
            f"잡음(SD) {before['std']:.1f} → {after['std']:.1f} HU{tail}")


# ---------- 폐기종 지표 ----------

def laa_index(hu: np.ndarray, mask: np.ndarray, threshold: float = LAA_THRESHOLD_HU) -> dict:
    """폐 마스크 안에서 threshold HU 미만 비율. 2차원·3차원 모두.

    반환: {"total": %, "right": %, "left": %, "lung_pixels": n, "low_pixels": n}. 폐가 없는 쪽은 None.
    """
    hu = np.asarray(hu)
    mask = np.asarray(mask)
    if hu.shape != mask.shape:
        raise ValueError(f"HU 영상과 폐 마스크의 크기가 다릅니다: {hu.shape} vs {mask.shape}")
    low = hu < threshold

    def percent(region):
        n = int(region.sum())
        return (None, n, 0) if n == 0 else (float((low & region).sum()) / n * 100.0, n, int((low & region).sum()))

    total, n_lung, n_low = percent(mask > 0)
    right, _, _ = percent(mask == 1)
    left, _, _ = percent(mask == 2)
    return {"total": total, "right": right, "left": left, "lung_pixels": n_lung, "low_pixels": n_low}


def laa_text(before: dict, after: dict | None = None, threshold: float = LAA_THRESHOLD_HU) -> str:
    """"LAA-950 12.3% (오른쪽 10.1 · 왼쪽 14.6)" 또는 "LAA-950 12.3% → 4.1%"."""
    name = f"LAA{threshold:.0f}"
    if before["total"] is None:
        return f"{name}: 폐 영역 없음"

    def fmt(v):
        return "-" if v is None else f"{v:.1f}"

    if after is None or after["total"] is None:
        return f"{name} {before['total']:.1f}% (오른쪽 {fmt(before['right'])} · 왼쪽 {fmt(before['left'])})"
    return f"{name} {before['total']:.1f}% → {after['total']:.1f}%"


# ---------- 촬영 조건 ----------

def _num(value) -> float | None:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def scan_conditions(ds) -> dict:
    """DICOM 헤더의 촬영 조건. 없는 값은 None.

    mAs는 Exposure가 없으면 관전류(mA) × 노출 시간(ms) / 1000으로 계산한다.
    """
    get = ds.get if hasattr(ds, "get") else (lambda k, d=None: d)
    mas = _num(get("Exposure"))
    if mas is None:
        current, time_ms = _num(get("XRayTubeCurrent")), _num(get("ExposureTime"))
        if current is not None and time_ms is not None:
            mas = current * time_ms / 1000.0
    kernel = get("ConvolutionKernel")
    if kernel is not None and not isinstance(kernel, str):
        kernel = "\\".join(str(k) for k in kernel)
    return {
        "kvp": _num(get("KVP")),
        "mas": mas,
        "ma": _num(get("XRayTubeCurrent")),
        "ctdi_vol": _num(get("CTDIvol")),
        "kernel": (str(kernel).strip() or None) if kernel is not None else None,
    }


def scan_conditions_text(cond: dict) -> str:
    """"120 kVp · 50 mAs · CTDIvol 1.2 mGy · 커널 B30f". 하나도 없으면 빈 문자열."""
    parts = []
    if cond.get("kvp") is not None:
        parts.append(f"{cond['kvp']:g} kVp")
    if cond.get("mas") is not None:
        parts.append(f"{cond['mas']:.0f} mAs")
    elif cond.get("ma") is not None:
        parts.append(f"{cond['ma']:.0f} mA")
    if cond.get("ctdi_vol") is not None:
        parts.append(f"CTDIvol {cond['ctdi_vol']:.2f} mGy")
    if cond.get("kernel"):
        parts.append(f"커널 {cond['kernel']}")
    return " · ".join(parts)


# ---------- MIP ----------

def slab_range(index: int, n_slices: int, slab_mm: float, slice_mm: float) -> tuple[int, int]:
    """index를 가운데로 두께 slab_mm 안에 드는 슬라이스 범위 [start, stop). 끝에서는 안쪽으로 잘린다."""
    if n_slices < 1 or not 0 <= index < n_slices:
        raise ValueError("슬라이스 번호가 범위를 벗어났습니다.")
    if slice_mm is None or slice_mm <= 0:
        raise ValueError("슬라이스 간격이 있어야 MIP를 만들 수 있습니다.")
    half = max(0, int(round(slab_mm / slice_mm / 2)))
    return max(0, index - half), min(n_slices, index + half + 1)


def axial_mip(volume_hu: np.ndarray, index: int, slab_mm: float, slice_mm: float) -> np.ndarray:
    """횡단면 MIP: index 주변 slab_mm 두께에서 픽셀마다 가장 큰 HU."""
    volume_hu = np.asarray(volume_hu)
    if volume_hu.ndim != 3:
        raise ValueError("3차원 HU 볼륨이어야 합니다.")
    start, stop = slab_range(index, volume_hu.shape[0], slab_mm, slice_mm)
    return volume_hu[start:stop].max(axis=0)
