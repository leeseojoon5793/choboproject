"""폐기종 지표(LAA-950) 필터 비교 실험 (역할 C).

저선량 CT는 잡음 때문에 폐 픽셀이 -950 HU 아래로 떨어져 LAA-950이 부풀려진다.
같은 위치의 일반 선량(full) DICOM에서 AI로 찾은 폐 영역 안에서
일반 선량 LAA-950(기준)과 저선량(처리 안 함·필터 9종) LAA-950을 비교한다.
기준과의 차이(%p)가 작을수록 필터가 정량 지표를 잘 되살린 것이다.

- 일반 선량·저선량 원본: DICOM의 진짜 HU
- 필터 결과 (두 가지를 나란히 비교)
  - 8비트: 폐 창 8비트 영상에 필터를 적용한 뒤 HU로 되돌림 (폐 창 하한 -1350 HU라 -950 기준은 창 안). 앱 기본 방식
  - HU: DICOM HU에 바로 필터 적용 (판독 화면 "HU에서 필터 적용" 옵션과 같은 방식)
- 폐 영역: 일반 선량 HU를 넣은 AI 분할 (모든 설정에 같은 마스크를 써서 영역 차이는 빼고 값만 비교)

실행:
    uv run python -m experiments.laa_filters data/demo_dicom
"""
import sys
from pathlib import Path

import numpy as np

from algorithms.hu_filters import run_on_hu
from algorithms.registry import run_algorithm
from experiments.psnr_filters import SETTINGS, find_pairs, load, setting_name
from modules.ct_quant import laa_index
from modules.dicom_io import DEFAULT_WINDOW, read_dicom, window_to_hu


def lung_mask(full_hu: np.ndarray) -> np.ndarray:
    from algorithms.lung_seg import segment_lungs_hu

    return segment_lungs_hu(full_hu)


def evaluate(pairs, segment=lung_mask) -> list[dict]:
    """설정마다 {"name", "laa", "diff", "laa_hu", "diff_hu"}.

    laa는 평균 LAA-950(%), diff는 기준과의 평균 절대 차이(%p). _hu는 HU에서 필터를 적용한 값(처리 안 함은 같음).
    """
    center, width = DEFAULT_WINDOW["center"], DEFAULT_WINDOW["width"]
    cases = []
    for low_path, full_path in pairs:
        full_hu = read_dicom(full_path).hu
        mask = segment(full_hu)
        reference = laa_index(full_hu, mask)["total"]
        if reference is None:
            continue
        cases.append((low_path, mask, reference))
    if not cases:
        raise ValueError("폐 영역을 찾은 영상이 없습니다.")

    ref = float(np.mean([c[2] for c in cases]))
    rows = [{"name": "일반 선량 (기준)", "laa": ref, "diff": 0.0, "laa_hu": ref, "diff_hu": 0.0}]
    settings = [("처리 안 함 (저선량 그대로)", None, None)] + [(setting_name(k, p), k, p) for k, p in SETTINGS]
    for name, key, params in settings:
        values, diffs, values_hu, diffs_hu = [], [], [], []
        for low_path, mask, reference in cases:
            low_hu = read_dicom(low_path).hu
            if key is None:
                hu = hu_direct = low_hu
            else:
                hu = window_to_hu(run_algorithm(key, load(low_path), params), center, width)
                hu_direct = run_on_hu(key, low_hu, params, DEFAULT_WINDOW)
            value, value_hu = laa_index(hu, mask)["total"], laa_index(hu_direct, mask)["total"]
            values.append(value)
            diffs.append(abs(value - reference))
            values_hu.append(value_hu)
            diffs_hu.append(abs(value_hu - reference))
        rows.append({
            "name": name, "laa": float(np.mean(values)), "diff": float(np.mean(diffs)),
            "laa_hu": float(np.mean(values_hu)), "diff_hu": float(np.mean(diffs_hu)),
        })
    return rows


def main(folder: Path, segment=lung_mask) -> None:
    pairs = find_pairs(folder)
    if not pairs:
        sys.exit(f"{folder}에서 low/full 짝을 찾지 못했습니다.")
    print(f"영상 짝 {len(pairs)}개")
    rows = evaluate(pairs, segment)
    reference, others = rows[0], sorted(rows[1:], key=lambda r: r["diff"])
    print(f"\n{'설정':<40}{'8비트 LAA(%)':>14}{'기준과 차이(%p)':>16}{'HU LAA(%)':>12}{'기준과 차이(%p)':>16}")
    for row in [reference] + others:
        print(f"{row['name']:<40}{row['laa']:>14.2f}{row['diff']:>16.2f}{row['laa_hu']:>12.2f}{row['diff_hu']:>16.2f}")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("사용법: uv run python -m experiments.laa_filters <low/full DICOM 폴더>")
    main(Path(sys.argv[1]))
