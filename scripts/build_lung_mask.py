"""케이스 시리즈 전체의 3차원 AI 폐 마스크를 DICOM HU로 다시 만든다 (관상·시상면 AI 표시용).

예) uv run python -m scripts.build_lung_mask --case C002
슬라이스는 등록 기록(images)에서 번호 순서로 읽고, 창에 자르지 않은 HU를 그대로 모델에 넣는다.
결과는 data_dir/lung_masks/<케이스>.npy 에 저장한다 (이미 있으면 --force가 있어야 덮어씀).
"""
import argparse
import time

import numpy as np

from algorithms.lung_seg import ai_available, load_volume_mask, save_volume_mask, segment_volume
from modules.image_source import load_volume_hu
from modules.slice_repository import list_slices


def build_mask(case_id: str, firestore_client=None, force: bool = False, segment=segment_volume) -> dict:
    """마스크를 만들어 저장하고 요약을 돌려준다. segment는 테스트에서 가짜 모델로 바꾸려고 받는다."""
    if not force and load_volume_mask(case_id) is not None:
        raise FileExistsError(f"{case_id} 마스크가 이미 있습니다. 다시 만들려면 --force를 붙이세요.")
    slices = list_slices(case_id, firestore_client=firestore_client)
    if not slices:
        raise ValueError(f"{case_id}에 등록된 슬라이스가 없습니다.")
    start = time.perf_counter()
    volume_hu = load_volume_hu([s["file_path"] for s in slices])
    mask = segment(volume_hu)
    save_volume_mask(case_id, mask)
    return {
        "case_id": case_id,
        "slices": int(mask.shape[0]),
        "shape": list(mask.shape),
        "lung_voxels": int(np.count_nonzero(mask)),
        "seconds": round(time.perf_counter() - start, 1),
    }


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="케이스 3차원 AI 폐 마스크를 DICOM HU로 다시 만들기")
    parser.add_argument("--case", required=True, help="케이스 ID")
    parser.add_argument("--force", action="store_true", help="이미 있는 마스크를 덮어쓰기")
    parser.add_argument("--local", action="store_true", help="Firestore 대신 로컬 JSON 기록 사용")
    args = parser.parse_args(argv)

    if not ai_available():
        parser.error("lungmask가 설치되지 않아 AI 분할을 할 수 없습니다.")
    db = None
    if not args.local:
        from modules.db import get_db_or_none

        db = get_db_or_none()
    try:
        result = build_mask(args.case, firestore_client=db, force=args.force)
    except (FileExistsError, ValueError) as e:
        parser.error(str(e))
    print(f"{result['case_id']}: {result['slices']}장 {result['shape']} 폐 복셀 {result['lung_voxels']}개, "
          f"{result['seconds']}초")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
