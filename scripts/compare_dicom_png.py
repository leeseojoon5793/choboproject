"""원본 DICOM과 예전 PNG가 같은 8비트 배열인지 확인한다 (DICOM 전환 후 실험 수치 일치 확인용).

예) uv run python -m scripts.compare_dicom_png --dicom-dir D:/TCIA/L067/low --png-dir data/demo_pngs --pattern "C002_low_slice_*.png"
PNG 파일 이름 끝의 번호(slice_017.png → 17)와 DICOM의 InstanceNumber를 짝짓는다.
번호가 맞지 않게 다시 매겨진 PNG면 --by-order로 정렬 순서끼리 짝짓는다.
모두 같으면 종료 코드 0, 하나라도 다르면 1.
"""
import argparse
import re
from pathlib import Path

import numpy as np
from PIL import Image

from modules.dicom_io import DEFAULT_WINDOW, apply_window, read_dicom

NUMBER = re.compile(r"(\d+)$")


def _png_number(path: Path) -> int | None:
    match = NUMBER.search(path.stem)
    return int(match.group(1)) if match else None


def compare(dicom_paths, png_paths, center=DEFAULT_WINDOW["center"], width=DEFAULT_WINDOW["width"], by_order=False):
    """(짝지은 결과 목록, 짝 못 찾은 PNG 목록). 결과는 {"png", "dicom", "equal", "max_diff", "diff_pixels"}."""
    slices = [(Path(p), read_dicom(p)) for p in dicom_paths]
    pngs = sorted(Path(p) for p in png_paths)
    if by_order:
        # 예전 PNG 변환(prepare_ct_series.py)과 같은 순서: InstanceNumber 순 (실제 CT는 1번이 머리 쪽)
        slices.sort(key=lambda item: (item[1].instance_number is None, item[1].instance_number or 0))
        pairs = list(zip(pngs, slices))
        unmatched = pngs[len(slices):]
    else:
        by_number = {s.instance_number: (p, s) for p, s in slices if s.instance_number is not None}
        pairs, unmatched = [], []
        for png in pngs:
            hit = by_number.get(_png_number(png))
            if hit is None:
                unmatched.append(png)
            else:
                pairs.append((png, hit))

    results = []
    for png, (dicom_path, s) in pairs:
        old = np.array(Image.open(png).convert("L"))
        new = apply_window(s.hu, center, width)
        if old.shape != new.shape:
            results.append({"png": png.name, "dicom": dicom_path.name, "equal": False,
                            "max_diff": None, "diff_pixels": None, "note": f"크기 다름 {old.shape} vs {new.shape}"})
            continue
        diff = np.abs(old.astype(int) - new.astype(int))
        results.append({"png": png.name, "dicom": dicom_path.name, "equal": bool(diff.max() == 0),
                        "max_diff": int(diff.max()), "diff_pixels": int((diff > 0).sum()), "note": ""})
    return results, unmatched


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description="원본 DICOM과 예전 PNG의 배열 일치 확인")
    parser.add_argument("--dicom-dir", type=Path, required=True)
    parser.add_argument("--png-dir", type=Path, required=True)
    parser.add_argument("--pattern", default="*.png", help='PNG 파일 이름 패턴 (기본 "*.png")')
    parser.add_argument("--center", type=float, default=DEFAULT_WINDOW["center"])
    parser.add_argument("--width", type=float, default=DEFAULT_WINDOW["width"])
    parser.add_argument("--by-order", action="store_true", help="번호 대신 정렬 순서끼리 짝짓기")
    args = parser.parse_args(argv)

    dicoms = sorted(args.dicom_dir.rglob("*.dcm"))
    pngs = sorted(args.png_dir.glob(args.pattern))
    if not dicoms or not pngs:
        parser.error(f"DICOM {len(dicoms)}개, PNG {len(pngs)}개를 찾았습니다. 폴더와 패턴을 확인해 주세요.")
    results, unmatched = compare(dicoms, pngs, args.center, args.width, args.by_order)
    for r in results:
        mark = "같음" if r["equal"] else "다름"
        detail = r["note"] or f"최대 차이 {r['max_diff']}, 다른 픽셀 {r['diff_pixels']}"
        print(f"[{mark}] {r['png']} ↔ {r['dicom']}  ({detail})")
    for png in unmatched:
        print(f"[짝 없음] {png.name}")
    same = sum(r["equal"] for r in results)
    print(f"\n{len(results)}쌍 중 {same}쌍 같음, 짝 없는 PNG {len(unmatched)}개")
    return 0 if results and same == len(results) and not unmatched else 1


if __name__ == "__main__":
    raise SystemExit(main())
