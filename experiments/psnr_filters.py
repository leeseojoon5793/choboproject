"""PSNR로 필터 비교 실험 (역할 C).

같은 위치의 저선량(low)과 일반 선량(full) DICOM을 짝지어,
저선량에 필터를 돌린 결과가 일반 선량에 얼마나 가까워지는지 PSNR(dB)로 잰다.
'처리 안 함'은 저선량 그대로의 PSNR이라, 이보다 높아야 필터가 도움이 된 것이다.

실행 (레포 폴더에서):
    uv run python -m experiments.psnr_filters data/demo_dicom
짝 파일은 scripts/prepare_dicom_pairs.py로 만든다 (<케이스>_low_slice_NNN.dcm / _full_slice_NNN.dcm).
DICOM을 기본 폐 창(C -600 / W 1500)으로 바꾼 8비트 영상은 예전 PNG와 같은 배열이라 수치가 그대로다.
영상은 data/ 아래(.gitignore)에만 두고 레포에 올리지 않는다.
"""
import sys
import time
from pathlib import Path

import numpy as np

from algorithms.registry import ALGORITHMS, run_algorithm
from modules.dicom_io import DEFAULT_WINDOW, load_image
from modules.metrics import psnr

SETTINGS = [
    ("median", {"ksize": 3}),
    ("median", {"ksize": 5}),
    ("median", {"ksize": 7}),
    ("gaussian", {"ksize": 3}),
    ("gaussian", {"ksize": 5}),
    ("gaussian", {"ksize": 7}),
    ("bilateral", {"d": 5, "sigma_color": 25, "sigma_space": 25}),
    ("bilateral", {"d": 9, "sigma_color": 50, "sigma_space": 50}),
    ("bilateral", {"d": 9, "sigma_color": 75, "sigma_space": 75}),
]


def load(path: Path) -> np.ndarray:
    """DICOM을 기본 폐 창으로 바꾼 8비트 영상 (예전 PNG와 같은 배열)."""
    return load_image(path, DEFAULT_WINDOW)


def find_pairs(folder: Path) -> list[tuple[Path, Path]]:
    """*_low_slice_NNN.dcm과 같은 번호의 *_full_slice_NNN.dcm을 짝짓는다."""
    pairs = []
    for low in sorted(folder.glob("*_low_slice_*.dcm")):
        full = low.with_name(low.name.replace("_low_", "_full_"))
        if full.exists():
            pairs.append((low, full))
    return pairs


def setting_name(key: str, params: dict) -> str:
    specs = ALGORITHMS[key]["params"]
    text = ", ".join(f"{specs[k].get('label', k)} {v}" for k, v in params.items())
    return f"{ALGORITHMS[key]['label'].split(' (')[0]} ({text})"


def main(folder: Path) -> None:
    pairs = find_pairs(folder)
    if not pairs:
        sys.exit(f"{folder}에서 low/full 짝을 찾지 못했습니다.")
    print(f"영상 짝 {len(pairs)}개: " + ", ".join(low.name for low, _ in pairs))

    rows = []
    base = [psnr(load(full), load(low)) for low, full in pairs]
    rows.append(("처리 안 함 (저선량 그대로)", float(np.mean(base)), 0.0))

    for key, params in SETTINGS:
        values, times = [], []
        for low_path, full_path in pairs:
            low, full = load(low_path), load(full_path)
            run_algorithm(key, low, params)  # 첫 실행은 준비 시간이 섞여서 버림
            start = time.perf_counter()
            for _ in range(5):
                out = run_algorithm(key, low, params)
            times.append((time.perf_counter() - start) * 1000 / 5)
            values.append(psnr(full, out))
        rows.append((setting_name(key, params), float(np.mean(values)), float(np.mean(times))))

    rows.sort(key=lambda r: r[1], reverse=True)
    print(f"\n{'설정':<40}{'평균 PSNR(dB)':>14}{'평균 시간(ms)':>14}")
    for name, value, ms in rows:
        print(f"{name:<40}{value:>14.2f}{ms:>14.1f}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("사용법: uv run python -m experiments.psnr_filters <low/full DICOM 폴더>")
    main(Path(sys.argv[1]))
