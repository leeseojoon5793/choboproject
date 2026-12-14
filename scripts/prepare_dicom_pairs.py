"""TCIA 저선량(low)·일반 선량(full) DICOM 시리즈에서 같은 번호의 슬라이스를 골라 실험용으로 복사한다.

예) uv run python -m scripts.prepare_dicom_pairs --low-dir D:/TCIA/L067/low --full-dir D:/TCIA/L067/full \\
        --out data/demo_dicom --case C002 --instances 101 151 201 251
결과: <out>/<케이스>_low_slice_001.dcm, <케이스>_full_slice_001.dcm ... (번호는 고른 순서)
experiments/*.py가 이 이름으로 짝을 찾는다. 복사할 때 환자 정보는 지운다(이름·ID는 케이스 ID).
"""
import argparse
from pathlib import Path

from modules.dicom_io import anonymize, read_dicom, read_header, to_bytes


def _by_instance(folder: Path) -> dict[int, Path]:
    found = {}
    for path in sorted(folder.rglob("*.dcm")):
        number = read_header(path).get("InstanceNumber")
        if number not in (None, ""):
            found.setdefault(int(number), path)
    return found


def prepare_pairs(low_dir: Path, full_dir: Path, out_dir: Path, case_id: str, instances: list[int]) -> list[tuple[Path, Path]]:
    if not instances:
        raise ValueError("고를 슬라이스 번호(--instances)를 하나 이상 주세요.")
    lows, fulls = _by_instance(low_dir), _by_instance(full_dir)
    missing = [n for n in instances if n not in lows or n not in fulls]
    if missing:
        raise ValueError(f"두 시리즈에 모두 있는 번호가 아닙니다: {missing}")
    out_dir.mkdir(parents=True, exist_ok=True)
    written = []
    for i, number in enumerate(instances, start=1):
        pair = []
        for kind, source in (("low", lows[number]), ("full", fulls[number])):
            ct = read_dicom(source)  # 읽을 수 있는 CT인지 확인
            target = out_dir / f"{case_id}_{kind}_slice_{i:03d}.dcm"
            target.write_bytes(to_bytes(anonymize(ct.dataset, case_id)))
            pair.append(target)
        written.append(tuple(pair))
    return written


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="실험용 low/full DICOM 짝 만들기")
    parser.add_argument("--low-dir", type=Path, required=True)
    parser.add_argument("--full-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--case", required=True)
    parser.add_argument("--instances", type=int, nargs="+", required=True, help="고를 InstanceNumber 목록")
    args = parser.parse_args(argv)
    try:
        written = prepare_pairs(args.low_dir, args.full_dir, args.out, args.case, args.instances)
    except ValueError as e:
        parser.error(str(e))
    for low, full in written:
        print(f"{low.name}  {full.name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
