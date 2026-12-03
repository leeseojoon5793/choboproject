import importlib.util
from functools import lru_cache
from pathlib import Path

import numpy as np

from algorithms.quality import validate_image

# demo PNG는 폐 창(center -600, width 1500)으로 저장돼 있다고 보고 HU로 되돌림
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


def segment_lungs(img: np.ndarray) -> np.ndarray:
    """
    2차원 흑백 영상의 폐 영역 분할.

    반환:
        0: 배경
        1: 오른쪽 폐
        2: 왼쪽 폐
    """
    hu = png_to_hu(img)
    mask = _load_model().apply(hu[None])[0]
    return mask.astype(np.uint8)


def segment_volume(volume: np.ndarray) -> np.ndarray:
    """
    CT 전체 볼륨의 3차원 폐 영역 분할.

    입력:
        volume: (슬라이스 수, 높이, 너비) uint8 배열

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

    if volume.dtype != np.uint8:
        raise ValueError("입력 볼륨은 uint8 형식이어야 합니다.")

    if any(size == 0 for size in volume.shape):
        raise ValueError("입력 볼륨의 각 차원 크기는 0보다 커야 합니다.")

    # 각 슬라이스를 HU로 변환해 3차원 배열 구성
    hu_volume = np.stack(
        [png_to_hu(slice_img) for slice_img in volume],
        axis=0,
    )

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