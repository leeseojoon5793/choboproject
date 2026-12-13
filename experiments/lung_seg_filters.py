"""
일반 선량 기준 일치도: AI 폐 분할 필터 비교 실험.

같은 위치의 저선량(low)과 일반 선량(full) DICOM을 짝지어,
일반 선량 영상의 AI 폐 분할 결과를 기준 마스크로 사용한다.
기준 마스크는 일반 선량 DICOM의 HU를 창에 자르지 않고 그대로 넣어 만든다.
저선량 후보(처리 안 함 포함)는 판독 화면과 같게 폐 창 8비트 영상에 필터를 적용한 뒤 HU로 되돌려 넣는다.

저선량 영상은 처리 안 함 + 필터 9종을 적용한 뒤
AI 폐 분할을 수행하고, 일반 선량 기준 일치도를
Dice와 불일치 픽셀 수로 비교한다.

주의:
일반 선량 영상의 AI 결과는 정답 마스크가 아니다.
따라서 결과는 정답 정확도가 아닌
'일반 선량 기준 일치도'로 해석한다.

실행:
uv run python -m experiments.lung_seg_filters data/demo_dicom

차이를 표시한 그림(PNG, 보고서용)은 data/ 아래에 저장한다.
"""

import re
import sys
from pathlib import Path

import numpy as np
from PIL import Image

from algorithms.lung_seg import mask_agreement, segment_lungs_hu
from algorithms.registry import run_algorithm
from modules.dicom_io import read_dicom, window_to_hu
from experiments.psnr_filters import (
    SETTINGS,
    find_pairs,
    load,
    setting_name,
)


def save_difference_image(
    low: np.ndarray,
    full_mask: np.ndarray,
    candidate_mask: np.ndarray,
    output_path: Path,
) -> None:
    """저선량 영상 위에 두 폐 분할 마스크의 차이를 빨간색으로 표시한다."""

    if full_mask.shape != candidate_mask.shape:
        raise ValueError("두 마스크의 크기가 다릅니다.")

    diff_mask = full_mask != candidate_mask

    # 흑백 저선량 영상을 RGB로 변환
    overlay = np.stack([low, low, low], axis=-1).astype(np.uint8)

    # 마스크가 다른 픽셀은 빨간색으로 표시
    overlay[diff_mask] = [255, 0, 0]

    output_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(overlay).save(output_path)


def safe_filename(name: str) -> str:
    """파일명에 사용할 수 없는 문자를 제거한다."""
    return re.sub(r"[^a-zA-Z0-9가-힣_-]", "_", name)


def main(folder: Path) -> None:
    pairs = find_pairs(folder)

    if not pairs:
        sys.exit(f"{folder}에서 low/full 영상 짝을 찾지 못했습니다.")

    print(f"\n영상 짝 {len(pairs)}개")
    for low_path, full_path in pairs:
        print(f"  저선량: {low_path.name} / 일반 선량: {full_path.name}")

    # 일반 선량 영상의 AI 분할 결과를 기준 마스크로 생성
    print("\n일반 선량 기준 마스크 생성 중...")

    references = {}

    for low_path, full_path in pairs:
        references[low_path] = segment_lungs_hu(read_dicom(full_path).hu)

    print("기준 마스크 생성 완료.")

    # 저선량 원본과 필터 9종 평가
    settings = [("처리 안 함", None, None)]

    for key, params in SETTINGS:
        settings.append((setting_name(key, params), key, params))

    summary_rows = []
    slice_results = {}

    for setting_label, key, params in settings:
        print(f"\n평가 중: {setting_label}")

        dice_values = []
        diff_values = []

        for low_path, _ in pairs:
            low = load(low_path)
            reference_mask = references[low_path]

            if key is None:
                processed = low
            else:
                processed = run_algorithm(key, low, params)

            candidate_mask = segment_lungs_hu(window_to_hu(processed))
            result = mask_agreement(reference_mask, candidate_mask)

            dice_values.append(result["dice"])
            diff_values.append(result["diff_pixels"])

            slice_results[(setting_label, low_path)] = {
                "dice": result["dice"],
                "diff_pixels": result["diff_pixels"],
                "candidate_mask": candidate_mask,
            }

        summary_rows.append({
            "name": setting_label,
            "avg_dice": float(np.mean(dice_values)),
            "avg_diff": float(np.mean(diff_values)),
        })

    # 불일치 픽셀 수가 적은 순으로 정렬
    # 동점이면 Dice가 높은 설정을 우선
    summary_rows.sort(
        key=lambda row: (row["avg_diff"], -row["avg_dice"])
    )

    # 전체 설정 비교표
    print("\n" + "=" * 78)
    print("일반 선량 기준 일치도 - 설정별 평균 결과")
    print("=" * 78)

    print(
        f"{'순위':<6}"
        f"{'설정':<40}"
        f"{'평균 Dice':>14}"
        f"{'평균 불일치 픽셀':>18}"
    )

    print("-" * 78)

    for rank, row in enumerate(summary_rows, start=1):
        print(
            f"{rank:<6}"
            f"{row['name']:<40}"
            f"{row['avg_dice']:>14.5f}"
            f"{row['avg_diff']:>18.1f}"
        )

    # 1위 설정
    best_setting = summary_rows[0]["name"]

    print("\n" + "=" * 78)
    print(f"1위 설정: {best_setting}")
    print("=" * 78)

    # 슬라이스별 처리 안 함 vs 1위 설정 비교
    print("\n슬라이스별 일반 선량 기준 일치도")

    print(
        f"{'슬라이스':<38}"
        f"{'처리 안 함':>16}"
        f"{'1위 설정':>16}"
    )

    print("-" * 70)

    slice_rows = []

    for low_path, _ in pairs:
        baseline = slice_results[("처리 안 함", low_path)]
        winner = slice_results[(best_setting, low_path)]

        print(
            f"{low_path.name:<38}"
            f"{baseline['diff_pixels']:>16}"
            f"{winner['diff_pixels']:>16}"
        )

        slice_rows.append({
            "path": low_path,
            "baseline": baseline,
            "winner": winner,
        })

    # 1위 설정 기준으로 가장 잘된 사례와 안 된 사례 선정
    best_slice = min(
        slice_rows,
        key=lambda row: row["winner"]["diff_pixels"],
    )

    worst_slice = max(
        slice_rows,
        key=lambda row: row["winner"]["diff_pixels"],
    )

    output_dir = Path("data")
    output_dir.mkdir(parents=True, exist_ok=True)

    setting_tag = safe_filename(best_setting)

    # 가장 잘된 사례: 처리 안 함 이미지 저장
    best_path = best_slice["path"]
    best_baseline_output = output_dir / (
        f"lung_seg_diff_best_{best_path.stem}_baseline.png"
    )

    save_difference_image(
        load(best_path),
        references[best_path],
        best_slice["baseline"]["candidate_mask"],
        best_baseline_output,
    )

    # 가장 잘된 사례: 1위 설정 이미지 저장
    best_output = output_dir / (
        f"lung_seg_diff_best_{best_path.stem}_{setting_tag}.png"
    )

    save_difference_image(
        load(best_path),
        references[best_path],
        best_slice["winner"]["candidate_mask"],
        best_output,
    )

    # 가장 안 된 사례: 처리 안 함 이미지 저장
    worst_path = worst_slice["path"]
    worst_baseline_output = output_dir / (
        f"lung_seg_diff_worst_{worst_path.stem}_baseline.png"
    )

    save_difference_image(
        load(worst_path),
        references[worst_path],
        worst_slice["baseline"]["candidate_mask"],
        worst_baseline_output,
    )

    # 가장 안 된 사례: 1위 설정 이미지 저장
    worst_output = output_dir / (
        f"lung_seg_diff_worst_{worst_path.stem}_{setting_tag}.png"
    )

    save_difference_image(
        load(worst_path),
        references[worst_path],
        worst_slice["winner"]["candidate_mask"],
        worst_output,
    )

    print("\n" + "=" * 78)
    print("잘된 사례 / 안 된 사례")
    print("=" * 78)

    print(
        f"가장 잘된 사례: {best_path.name} "
        f"(불일치 {best_slice['winner']['diff_pixels']}픽셀)"
    )
    print(f"처리 안 함 이미지: {best_baseline_output}")
    print(f"1위 설정 이미지: {best_output}")

    print(
        f"\n가장 안 된 사례: {worst_path.name} "
        f"(불일치 {worst_slice['winner']['diff_pixels']}픽셀)"
    )
    print(f"처리 안 함 이미지: {worst_baseline_output}")
    print(f"1위 설정 이미지: {worst_output}")

    print("\n빨간색 픽셀은 일반 선량 기준 마스크와 저선량 마스크가 다른 위치입니다.")
    print("주의: 일반 선량 기준 일치도는 정답 마스크와의 정확도를 의미하지 않습니다.")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(
            "사용법: uv run python -m experiments.lung_seg_filters "
            "<low/full DICOM 폴더>"
        )

    main(Path(sys.argv[1]))