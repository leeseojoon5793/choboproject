"""필터를 8비트가 아니라 DICOM HU(실수)에 바로 적용한다 (선택 기능, 기본은 8비트).

8비트 처리는 창(기본 폐 창 -1350~150 HU) 밖 값이 창 끝에 붙은 채로 필터가 돌아서
뼈·조영 혈관 가까이의 값이 뭉개지고, 결과도 창 범위 안의 값만 남는다.
HU에서 처리하면 결과가 진짜 HU라 어떤 창으로 봐도 잘리지 않고, HU 지표(잡음·LAA-950)를 정확히 잰다.

같은 화면 설정이 같은 뜻이 되도록 맞춘다.
- Median: 창 변환은 단조 함수라, HU에서 처리한 뒤 창을 적용한 결과가 8비트 처리 결과와 똑같다
- Gaussian: 같은 커널. 창 안에서는 반올림 차이만 난다
- Bilateral: 밝기 차이 허용(sigma_color)은 8비트 단계라, 창 한 단계의 HU(창 너비/255)를 곱해 HU로 바꾼다
- Otsu 이진화는 결과가 0/255라 HU 처리 대상이 아니다

실험 스크립트(PSNR 등)는 예전 수치를 지키려고 계속 8비트로 처리한다.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy import ndimage

from algorithms.registry import checked_params
from modules.dicom_io import window_of

HU_FILTERS = ("median", "gaussian", "bilateral")


def supports_hu(key: str) -> bool:
    return key in HU_FILTERS


def domain_label(key: str, metrics: dict | None) -> str:
    """처리 이력 '처리' 열 표시. HU 처리 대상이 아닌 알고리즘(Otsu 등)은 '-'."""
    if not supports_hu(key):
        return "-"
    return "HU" if (metrics or {}).get("domain") == "hu" else "8비트"


def run_on_hu(key: str, hu: np.ndarray, params: dict | None = None, window=None) -> np.ndarray:
    """HU 영상(2차원)에 필터를 적용한 HU(float32). window는 Bilateral 밝기 허용을 HU로 바꿀 때 쓰는 창."""
    if not supports_hu(key):
        raise ValueError("이 알고리즘은 HU 처리를 지원하지 않습니다 (Median·Gaussian·Bilateral만).")
    hu = np.asarray(hu)
    if hu.ndim != 2 or hu.size == 0:
        raise ValueError("HU 영상은 비어 있지 않은 2차원 배열이어야 합니다.")
    hu = hu.astype(np.float32)
    if not np.isfinite(hu).all():
        raise ValueError("HU 영상에 NaN이나 무한대 값이 있습니다.")
    p = checked_params(key, params)
    if "ksize" in p and int(p["ksize"]) % 2 == 0:
        raise ValueError("ksize는 홀수여야 합니다.")
    if key == "median":
        # cv2.medianBlur는 실수 영상에서 크기 5까지만 돼서 scipy를 쓴다 (가장자리 처리도 cv2와 같은 복제 방식)
        return ndimage.median_filter(hu, size=int(p["ksize"]), mode="nearest").astype(np.float32)
    if key == "gaussian":
        return cv2.GaussianBlur(hu, (int(p["ksize"]), int(p["ksize"])), 0)
    hu_per_level = window_of(window)["width"] / 255.0
    return cv2.bilateralFilter(hu, int(p["d"]), float(p["sigma_color"]) * hu_per_level, float(p["sigma_space"]))
