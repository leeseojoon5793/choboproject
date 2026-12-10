"""테스트·개발용 가짜 흉부 CT DICOM. 실제 환자 자료가 아니라 도형으로 만든 모형(팬텀)이다.

- phantom_hu(size, z): 몸통(연부조직 40 HU) 안에 좌우 폐(-850 HU), 척추(700 HU), 심장(50 HU)이 있는 HU 배열
- make_slice_bytes(...) / make_series_bytes(...): 위 모형을 DICOM bytes로 (테스트에서 업로드 파일처럼 쓴다)
- write_series(folder, ...): .dcm 파일로 저장 (scripts/make_fake_dicom.py가 쓴다)

폐 크기가 z에 따라 조금씩 변해서 관상·시상면으로 잘라 보면 모양이 보인다. seed를 주면 잡음까지 항상 같다.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
from pydicom.uid import generate_uid

from modules.dicom_io import dataset_from_hu, to_bytes

AIR, LUNG, SOFT, HEART, BONE = -1000.0, -850.0, 40.0, 50.0, 700.0


def _ellipse(yy, xx, cy, cx, ry, rx):
    return ((yy - cy) / ry) ** 2 + ((xx - cx) / rx) ** 2 <= 1


# 저선량 흉부 CT 비슷한 촬영 조건 (가짜 값)
FAKE_SCAN = {"KVP": "120", "Exposure": "25", "CTDIvol": 1.5, "ConvolutionKernel": "B30f"}


def phantom_hu(size: int = 128, z: float = 0.0, noise: float = 0.0, seed: int | None = 0) -> np.ndarray:
    """size×size 흉부 모형 HU(float32). z는 -1~1 사이 위치(가운데 0)로, 끝으로 갈수록 폐가 작아진다.

    noise는 더할 가우스 잡음의 표준편차(HU). 저선량 영상처럼 보이게 하려면 30~60 정도.
    """
    if size < 16:
        raise ValueError("크기는 16 이상이어야 합니다.")
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    s = size / 128.0
    img = np.full((size, size), AIR, dtype=np.float32)
    img[_ellipse(yy, xx, 64 * s, 64 * s, 44 * s, 58 * s)] = SOFT
    lung_scale = max(0.3, 1.0 - 0.5 * abs(float(z)))
    for cx in (40 * s, 88 * s):
        img[_ellipse(yy, xx, 60 * s, cx, 30 * s * lung_scale, 18 * s * lung_scale)] = LUNG
    img[_ellipse(yy, xx, 70 * s, 70 * s, 14 * s, 12 * s)] = HEART
    img[_ellipse(yy, xx, 96 * s, 64 * s, 7 * s, 7 * s)] = BONE
    if noise:
        img = img + np.random.default_rng(seed).normal(0, noise, img.shape).astype(np.float32)
    return img


def make_slice_bytes(
    case_id: str = "FAKE001",
    size: int = 128,
    z: float = 0.0,
    instance_number: int = 1,
    z_mm: float | None = 0.0,
    noise: float = 0.0,
    seed: int | None = 0,
    pixel_spacing_mm: tuple[float, float] = (0.7, 0.7),
    slice_thickness_mm: float = 1.0,
    series_uid: str | None = None,
    hu: np.ndarray | None = None,
    scan: dict | None = None,
    **extra,
) -> bytes:
    """가짜 CT 한 장을 DICOM bytes로. hu를 주면 모형 대신 그 배열을 쓴다. extra는 dataset_from_hu로 넘긴다.

    scan은 헤더에 넣을 촬영 조건(KVP, Exposure, CTDIvol, ConvolutionKernel 등). 기본은 저선량 흉부 CT 비슷한 값.
    """
    image = phantom_hu(size, z, noise, seed) if hu is None else hu
    ds = dataset_from_hu(
        image, case_id=case_id, pixel_spacing_mm=pixel_spacing_mm, slice_thickness_mm=slice_thickness_mm,
        z_mm=z_mm, instance_number=instance_number, series_uid=series_uid,
        manufacturer=extra.pop("manufacturer", "SIEMENS"), model=extra.pop("model", "Somatom Definition Flash"),
        series_description=extra.pop("series_description", "FAKE PHANTOM (not patient data)"), **extra,
    )
    for key, value in (FAKE_SCAN if scan is None else scan).items():
        setattr(ds, key, value)
    return to_bytes(ds)


def make_series_bytes(
    n: int = 8,
    case_id: str = "FAKE001",
    size: int = 128,
    slice_spacing_mm: float = 1.0,
    start_z_mm: float = -100.0,
    noise: float = 0.0,
    seed: int | None = 0,
    shuffle: bool = False,
) -> list[bytes]:
    """한 시리즈(같은 SeriesInstanceUID)를 n장 만든다. shuffle=True면 순서를 섞어서 돌려준다 (정렬 확인용).

    실제 CT처럼 1번이 머리 쪽이다: 1번 z가 start_z_mm이고 번호가 늘수록 z가 작아진다 (DICOM z는 머리 쪽으로 커짐).
    """
    if n < 1:
        raise ValueError("장 수는 1 이상이어야 합니다.")
    series_uid = generate_uid()
    items = []
    for i in range(n):
        rel = 0.0 if n == 1 else (2 * i / (n - 1) - 1)
        items.append(make_slice_bytes(
            case_id=case_id, size=size, z=rel, instance_number=i + 1,
            z_mm=start_z_mm - i * slice_spacing_mm, noise=noise,
            seed=None if seed is None else seed + i, series_uid=series_uid,
            slice_thickness_mm=slice_spacing_mm,
        ))
    if shuffle:
        order = np.random.default_rng(seed).permutation(n)
        items = [items[k] for k in order]
    return items


def write_series(folder: str | Path, n: int = 20, case_id: str = "FAKE001", size: int = 256,
                 slice_spacing_mm: float = 1.0, noise: float = 40.0, seed: int = 0) -> list[Path]:
    """가짜 시리즈를 folder/slice_001.dcm … 으로 저장하고 경로 목록을 돌려준다."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    paths = []
    for i, data in enumerate(make_series_bytes(n, case_id, size, slice_spacing_mm, noise=noise, seed=seed), start=1):
        path = folder / f"slice_{i:03d}.dcm"
        path.write_bytes(data)
        paths.append(path)
    return paths
