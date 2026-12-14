"""TCIA 저선량/일반선량 흉부 CT DICOM 시리즈 PNG 변환 및 간격 메타데이터 추출 유틸리티."""

import argparse
import json
from pathlib import Path
import numpy as np
import pydicom
from PIL import Image


def extract_spacing_metadata(first_ds: pydicom.Dataset, second_ds: pydicom.Dataset | None = None) -> tuple[list[float], float]:
    """DICOM 헤더에서 PixelSpacing [행, 열]과 슬라이스 간격(mm)을 추출한다."""
    raw_px = getattr(first_ds, "PixelSpacing", [1.0, 1.0])
    pixel_spacing = [round(float(raw_px[0]), 4), round(float(raw_px[1]), 4)]

    spacing_between = getattr(first_ds, "SpacingBetweenSlices", None)
    if spacing_between is not None:
        slice_spacing = float(spacing_between)
    elif second_ds is not None and hasattr(first_ds, "ImagePositionPatient") and hasattr(second_ds, "ImagePositionPatient"):
        slice_spacing = abs(float(second_ds.ImagePositionPatient[2]) - float(first_ds.ImagePositionPatient[2]))
    else:
        slice_spacing = float(getattr(first_ds, "SliceThickness", 1.5))

    return pixel_spacing, round(slice_spacing, 4)


def dicom_to_windowed_png(ds: pydicom.Dataset, center: float = -600.0, width: float = 1500.0) -> Image.Image:
    """DICOM 픽셀 배열을 HU로 변환한 뒤 지정된 창 설정(center, width)으로 8-bit PNG 이미지를 생성한다."""
    slope = float(getattr(ds, "RescaleSlope", 1.0))
    intercept = float(getattr(ds, "RescaleIntercept", 0.0))
    hu = ds.pixel_array.astype(np.float32) * slope + intercept

    low_min = center - width / 2.0
    high_max = center + width / 2.0
    norm = ((np.clip(hu, low_min, high_max) - low_min) / width * 255.0).round().astype(np.uint8)
    return Image.fromarray(norm)


def export_continuous_series(
    dicom_dir: Path,
    out_dir: Path,
    start_slice: int = 17,
    end_slice: int = 250,
    step: int = 3,
    center: float = -600.0,
    width: float = 1500.0,
) -> dict:
    """지정 구간의 연속 슬라이스를 PNG로 저장하고 metadata.json을 생성한다."""
    if step < 1:
        raise ValueError(f"step은 1 이상이어야 합니다: {step}")
    if start_slice > end_slice:
        raise ValueError(f"시작 번호({start_slice})가 끝 번호({end_slice})보다 큽니다.")

    items = []
    for p in dicom_dir.rglob("*.dcm"):
        ds = pydicom.dcmread(p)
        items.append((int(getattr(ds, "InstanceNumber", 0)), ds))
    items.sort(key=lambda x: x[0])

    if len(items) < 2:
        raise ValueError("간격 계산을 위해 최소 2장 이상의 DICOM 파일이 필요합니다.")

    pixel_spacing, raw_slice_spacing = extract_spacing_metadata(items[0][1], items[1][1])
    selected = [it for it in items if start_slice <= it[0] <= end_slice][::step]
    if not selected:
        raise ValueError(
            f"{start_slice}~{end_slice}번에 해당하는 슬라이스가 없습니다. "
            f"이 시리즈는 {items[0][0]}~{items[-1][0]}번입니다."
        )
    effective_slice_spacing = round(raw_slice_spacing * step, 4)

    out_dir.mkdir(parents=True, exist_ok=True)
    for inst, ds in selected:
        dicom_to_windowed_png(ds, center=center, width=width).save(out_dir / f"slice_{inst:03d}.png")

    meta = {
        "slice_range": [selected[0][0], selected[-1][0]],
        "step": step,
        "num_slices": len(selected),
        "window": {"center": center, "width": width},
        "pixel_spacing_mm": pixel_spacing,
        "slice_spacing_mm": effective_slice_spacing,
    }
    (out_dir / "metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return meta


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DICOM 연속 슬라이스 PNG 변환 및 간격 추출")
    parser.add_argument("--dicom-dir", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--start", type=int, default=17)
    parser.add_argument("--end", type=int, default=250)
    parser.add_argument("--step", type=int, default=3)
    args = parser.parse_args()
    result = export_continuous_series(args.dicom_dir, args.out_dir, args.start, args.end, args.step)
    print(json.dumps(result, indent=2))
