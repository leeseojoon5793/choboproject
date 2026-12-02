import importlib.util
from functools import lru_cache

import numpy as np

from algorithms.quality import validate_image

# demo PNG는 폐 창(center -600, width 1500)으로 저장돼 있다고 보고 HU로 되돌림 (B 확인 필요)
WINDOW_CENTER = -600
WINDOW_WIDTH = 1500


def png_to_hu(img: np.ndarray, center: float = WINDOW_CENTER, width: float = WINDOW_WIDTH) -> np.ndarray:
    validate_image(img)
    low = center - width / 2
    return img.astype(np.float32) / 255 * width + low


def ai_available() -> bool:
    # torch를 설치할 수 없는 환경(예: macOS 13)에서는 AI 기능만 끄고 나머지 화면은 그대로 씀
    return importlib.util.find_spec("lungmask") is not None


@lru_cache(maxsize=1)
def _load_model():
    # torch·lungmask는 무거워서 실제로 분할할 때 한 번만 불러와 계속 씀
    from lungmask import LMInferer

    return LMInferer(modelname="R231", force_cpu=True, tqdm_disable=True)


def segment_lungs(img: np.ndarray) -> np.ndarray:
    # 결과: 0 배경, 1 오른쪽 폐, 2 왼쪽 폐 (영상에서는 오른쪽 폐가 왼쪽에 보임)
    hu = png_to_hu(img)
    mask = _load_model().apply(hu[None])[0]
    return mask.astype(np.uint8)


def mask_agreement(a: np.ndarray, b: np.ndarray) -> dict:
    if a.shape != b.shape:
        raise ValueError("두 마스크의 크기가 다릅니다.")
    lung_a, lung_b = a > 0, b > 0
    total = lung_a.sum() + lung_b.sum()
    dice = 1.0 if total == 0 else 2 * (lung_a & lung_b).sum() / total
    # 좌우 라벨이 다른 픽셀도 불일치로 셈
    diff = int((a != b).sum())
    return {"dice": float(dice), "diff_pixels": diff, "diff_percent": diff / a.size * 100}