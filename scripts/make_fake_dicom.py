"""개발용 가짜 흉부 CT DICOM 시리즈 만들기. 실제 환자 자료가 없어도 등록·판독 화면을 돌려 볼 수 있다.

예) uv run python -m scripts.make_fake_dicom --out data/fake_dicom/FAKE001 --slices 20 --size 256
만든 .dcm 파일을 케이스 등록 화면에서 올리면 된다. 도형으로 만든 모형이라 진단·실험 수치에는 쓰지 않는다.
"""
import argparse
from pathlib import Path

from modules.dicom_fake import write_series


def main(argv=None) -> list[Path]:
    parser = argparse.ArgumentParser(description="개발용 가짜 흉부 CT DICOM 시리즈 생성")
    parser.add_argument("--out", type=Path, required=True, help="저장할 폴더")
    parser.add_argument("--slices", type=int, default=20, help="장 수 (기본 20)")
    parser.add_argument("--size", type=int, default=256, help="가로·세로 픽셀 (기본 256)")
    parser.add_argument("--spacing", type=float, default=1.0, help="슬라이스 간격 mm (기본 1.0)")
    parser.add_argument("--noise", type=float, default=40.0, help="잡음 표준편차 HU (기본 40, 저선량처럼)")
    parser.add_argument("--case-id", default="FAKE001", help="환자 이름·ID 자리에 넣을 케이스 ID")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)
    if args.slices < 1 or not 16 <= args.size <= 1024 or args.spacing <= 0 or args.noise < 0:
        parser.error("장 수는 1 이상, 크기는 16~1024, 간격은 0보다 크고 잡음은 0 이상이어야 합니다.")
    paths = write_series(args.out, args.slices, args.case_id, args.size, args.spacing, args.noise, args.seed)
    print(f"{len(paths)}장 저장: {args.out}")
    return paths


if __name__ == "__main__":
    main()
