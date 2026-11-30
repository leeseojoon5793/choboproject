"""Otsu 이진화로 필터 비교 실험 (역할 A).

저선량(low)에 필터를 돌린 뒤 Otsu로 이진화한 결과가,
일반 선량(full)을 Otsu로 이진화한 결과와 얼마나 같은지 잰다.
- Dice: 두 마스크가 겹치는 정도. 1이면 완전히 같다
- 다른 픽셀(%): 정답 마스크와 값이 다른 픽셀 비율
- 덩어리 수: 흰 영역 덩어리 개수. 잡음이 많으면 작은 점이 많이 생겨 늘어난다
'처리 안 함'은 저선량을 그대로 이진화한 결과다.

실행 (레포 폴더에서):
    uv run python -m experiments.otsu_filters data/demo_pngs
영상은 data/ 아래(.gitignore)에만 두고 레포에 올리지 않는다.
"""
import sys
from pathlib import Path

import cv2
import numpy as np

from algorithms.otsu import otsu
from algorithms.registry import run_algorithm
from experiments.psnr_filters import SETTINGS, find_pairs, load, setting_name


def dice(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a > 0, b > 0
    total = a.sum() + b.sum()
    if total == 0:
        return 1.0
    return float(2 * (a & b).sum() / total)


def count_blobs(mask: np.ndarray) -> int:
    n, _ = cv2.connectedComponents((mask > 0).astype(np.uint8))
    return n - 1  # 배경 제외


def compare(results: list[np.ndarray], answers: list[np.ndarray]) -> tuple[float, float, float]:
    d = [dice(r, a) for r, a in zip(results, answers)]
    diff = [np.mean((r > 0) != (a > 0)) * 100 for r, a in zip(results, answers)]
    blobs = [count_blobs(r) for r in results]
    return float(np.mean(d)), float(np.mean(diff)), float(np.mean(blobs))


def main(folder: Path) -> None:
    pairs = find_pairs(folder)
    if not pairs:
        sys.exit(f"{folder}에서 low/full 짝을 찾지 못했습니다.")
    print(f"영상 짝 {len(pairs)}개: " + ", ".join(low.name for low, _ in pairs))

    lows = [load(low) for low, _ in pairs]
    answers = [otsu(load(full)) for _, full in pairs]

    rows = [("처리 안 함 (저선량 그대로)", *compare([otsu(img) for img in lows], answers))]
    for key, params in SETTINGS:
        results = [otsu(run_algorithm(key, img, params)) for img in lows]
        rows.append((setting_name(key, params), *compare(results, answers)))

    rows.sort(key=lambda r: r[1], reverse=True)
    print(f"\n일반 선량 Otsu 결과의 평균 덩어리 수: {np.mean([count_blobs(a) for a in answers]):.0f}")
    print(f"\n{'설정':<40}{'Dice':>10}{'다른 픽셀(%)':>14}{'덩어리 수':>12}")
    for name, d, diff, blobs in rows:
        print(f"{name:<40}{d:>10.4f}{diff:>14.2f}{blobs:>12.0f}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("사용법: uv run python -m experiments.otsu_filters <low/full PNG 폴더>")
    main(Path(sys.argv[1]))