import importlib.util
from functools import lru_cache
from pathlib import Path

import numpy as np

from algorithms.quality import validate_image

# 원본은 DICOM에서 읽은 HU를 그대로 넣는다 (segment_lungs_hu).
# 필터 결과처럼 창을 적용한 8비트 영상만 창 범위의 HU로 되돌려 넣는다 (기본 폐 창 center -600, width 1500)
WINDOW_CENTER = -600
WINDOW_WIDTH = 1500


def png_to_hu(
    img: np.ndarray,
    center: float = WINDOW_CENTER,
    width: float = WINDOW_WIDTH,
) -> np.ndarray:
    validate_image(img)
    low = center - width / 2
    return img.astype(np.float32) / 255 * width + low


def ai_available() -> bool:
    # torch를 설치할 수 없는 환경에서는 AI 기능만 끄고 나머지 화면은 그대로 씀
    return importlib.util.find_spec("lungmask") is not None


@lru_cache(maxsize=1)
def _load_model():
    # 무거운 모델은 최초 한 번만 불러와 재사용
    from lungmask import LMInferer

    return LMInferer(
        modelname="R231",
        force_cpu=True,
        tqdm_disable=True,
        batch_size=4,  # 서버 메모리(1.9GB)가 작아서 한 번에 4장씩만 계산
    )


def _check_hu(hu: np.ndarray, ndim: int) -> np.ndarray:
    if not isinstance(hu, np.ndarray):
        raise TypeError("입력은 numpy 배열이어야 합니다.")
    if hu.ndim != ndim:
        raise ValueError(f"HU 입력은 {ndim}차원 배열이어야 합니다.")
    if not np.issubdtype(hu.dtype, np.floating) and not np.issubdtype(hu.dtype, np.signedinteger):
        raise ValueError("HU 입력은 실수 또는 부호 있는 정수 배열이어야 합니다.")
    if any(size == 0 for size in hu.shape):
        raise ValueError("입력의 각 차원 크기는 0보다 커야 합니다.")
    hu = hu.astype(np.float32, copy=False)
    if not np.isfinite(hu).all():
        raise ValueError("HU 입력에 NaN이나 무한대 값이 있습니다.")
    return hu


def segment_lungs_hu(hu: np.ndarray) -> np.ndarray:
    """DICOM에서 읽은 2차원 HU 영상의 폐 영역 분할 (창에 잘리지 않은 값이라 가장 정확).

    반환: 0 배경, 1 오른쪽 폐, 2 왼쪽 폐 (uint8)
    """
    hu = _check_hu(hu, 2)
    mask = _load_model().apply(hu[None])[0]
    return mask.astype(np.uint8)


def segment_lungs(img: np.ndarray, center: float = WINDOW_CENTER, width: float = WINDOW_WIDTH) -> np.ndarray:
    """창을 적용한 8비트 영상(필터 결과 등)의 폐 영역 분할. 창 범위의 HU로 되돌려 모델에 넣는다.

    반환: 0 배경, 1 오른쪽 폐, 2 왼쪽 폐 (uint8)
    """
    return segment_lungs_hu(png_to_hu(img, center, width))


def segment_volume(volume: np.ndarray) -> np.ndarray:
    """
    CT 전체 볼륨의 3차원 폐 영역 분할.

    입력:
        volume: (슬라이스 수, 높이, 너비). DICOM에서 읽은 HU(실수) 볼륨이면 그대로,
                창을 적용한 uint8 볼륨이면 기본 폐 창으로 HU로 되돌려 넣는다.

    반환:
        입력과 같은 모양의 uint8 마스크
        0: 배경
        1: 오른쪽 폐
        2: 왼쪽 폐
    """
    if not isinstance(volume, np.ndarray):
        raise TypeError("입력은 numpy 배열이어야 합니다.")

    if volume.ndim != 3:
        raise ValueError("입력 볼륨은 3차원 배열이어야 합니다.")

    if any(size == 0 for size in volume.shape):
        raise ValueError("입력 볼륨의 각 차원 크기는 0보다 커야 합니다.")

    if volume.dtype == np.uint8:
        hu_volume = np.stack([png_to_hu(slice_img) for slice_img in volume], axis=0)
    elif np.issubdtype(volume.dtype, np.floating):
        hu_volume = _check_hu(volume, 3)
    else:
        raise ValueError("입력 볼륨은 HU(실수) 또는 uint8 형식이어야 합니다.")

    # 전체 볼륨을 모델에 전달
    mask = _load_model().apply(hu_volume)

    mask = np.asarray(mask)

    if mask.shape != volume.shape:
        raise ValueError(
            f"모델 출력 크기가 입력 볼륨과 다릅니다. "
            f"입력: {volume.shape}, 출력: {mask.shape}"
        )

    return mask.astype(np.uint8)


def _mask_dir() -> Path:
    from modules.paths import get_data_dir

    return get_data_dir() / "lung_masks"


def _mask_path(case_id: str) -> Path:
    """케이스 ID를 검사하고 마스크 저장 경로 반환."""
    if not isinstance(case_id, str) or not case_id.strip():
        raise ValueError("case_id는 비어 있지 않은 문자열이어야 합니다.")

    if case_id in {".", ".."} or Path(case_id).name != case_id:
        raise ValueError("case_id에 경로 구분자를 사용할 수 없습니다.")

    if "/" in case_id or "\\" in case_id:
        raise ValueError("case_id에 경로 구분자를 사용할 수 없습니다.")

    return _mask_dir() / f"{case_id}.npy"


def save_volume_mask(case_id: str, mask: np.ndarray) -> None:
    """
    3차원 폐 마스크 저장.

    저장 위치:
        data_dir/lung_masks/<case_id>.npy
    """
    if not isinstance(mask, np.ndarray):
        raise TypeError("마스크는 numpy 배열이어야 합니다.")

    if mask.ndim != 3:
        raise ValueError("저장할 마스크는 3차원 배열이어야 합니다.")

    if mask.dtype != np.uint8:
        raise ValueError("마스크는 uint8 형식이어야 합니다.")

    path = _mask_path(case_id)
    path.parent.mkdir(parents=True, exist_ok=True)

    np.save(path, mask, allow_pickle=False)


def load_volume_mask(case_id: str) -> np.ndarray | None:
    """
    저장된 3차원 폐 마스크 불러오기.

    파일이 없으면 None 반환.
    """
    path = _mask_path(case_id)

    if not path.exists():
        return None

    mask = np.load(path, allow_pickle=False)

    if mask.ndim != 3 or mask.dtype != np.uint8:
        raise ValueError("저장된 폐 마스크 형식이 올바르지 않습니다.")

    return mask


def mask_agreement(a: np.ndarray, b: np.ndarray) -> dict:
    if a.shape != b.shape:
        raise ValueError("두 마스크의 크기가 다릅니다.")

    lung_a, lung_b = a > 0, b > 0
    total = lung_a.sum() + lung_b.sum()

    dice = 1.0 if total == 0 else 2 * (lung_a & lung_b).sum() / total

    # 좌우 라벨이 다른 픽셀도 불일치로 셈
    diff = int((a != b).sum())

    return {
        "dice": float(dice),
        "diff_pixels": diff,
        "diff_percent": diff / a.size * 100,
    }