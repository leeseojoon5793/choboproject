"""필터별 PSNR·잡음 감소율·경계 보존율 비교 실험 (역할 C).

psnr_filters.py와 같은 설정·같은 영상 짝으로, 뷰어·추천 화면이 쓰는 지표를 함께 잰다.
- PSNR: 필터 결과를 일반 선량(full)과 비교. 높을수록 정답에 가깝다
- 잡음 감소율: 평평한 영역 표준편차가 처리 전보다 얼마나 줄었는지. 클수록 좋다
- 경계 보존율: 구조물과 주변의 밝기 차이가 처리 전 대비 얼마나 남았는지. 1에 가까울수록 좋다
평평한 영역은 저선량 영상마다 find_flat_roi로 자동으로 잡고,
구조물·주변 영역은 ROI 파일(JSON)에 영상별로 적어 둔 좌표를 쓴다.

실행 (레포 폴더에서):
    uv run python -m experiments.quality_filters data/demo_dicom experiments/quality_rois.json
영상은 data/ 아래(.gitignore)에만 두고 레포에 올리지 않는다. ROI 파일에는 좌표만 있다.
"""
import json
import sys
from pathlib import Path

import numpy as np

from algorithms.auto_roi import find_flat_roi
from algorithms.registry import run_algorithm
from experiments.psnr_filters import SETTINGS, find_pairs, load, setting_name
from modules.metrics import compare_quality, psnr

ROI_KEYS = ("x", "y", "w", "h")


def _check_roi(roi, where: str) -> dict:
    if not isinstance(roi, dict) or set(roi) != set(ROI_KEYS):
        raise ValueError(f"{where}: x, y, w, h 네 값이 있어야 합니다.")
    for key in ROI_KEYS:
        value = roi[key]
        if isinstance(value, bool) or not isinstance(value, int):
            raise ValueError(f"{where}: {key} 값은 정수여야 합니다.")
    return {key: roi[key] for key in ROI_KEYS}


def load_rois(path: Path, names: list[str]) -> dict:
    """ROI 파일에서 영상 이름별 구조물(lesion)·주변(background) ROI를 읽는다."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    rois = {}
    for name in names:
        if name not in data:
            raise ValueError(f"ROI 파일에 {name} 좌표가 없습니다.")
        entry = data[name]
        rois[name] = {
            "lesion": _check_roi(entry.get("lesion"), f"{name}의 lesion"),
            "background": _check_roi(entry.get("background"), f"{name}의 background"),
        }
    return rois


def measure(lows, fulls, outs, flats, rois) -> tuple[float, float, float]:
    """영상별 PSNR·잡음 감소율·경계 보존율을 구해 평균을 낸다."""
    scores = []
    for low, full, out, flat, roi in zip(lows, fulls, outs, flats, rois):
        quality = compare_quality(low, out, flat, roi["lesion"], roi["background"])
        scores.append((psnr(full, out), quality["noise_reduction"], quality["edge_preservation"]))
    p, n, e = np.mean(scores, axis=0)
    return float(p), float(n), float(e)


def main(folder: Path, roi_path: Path) -> None:
    pairs = find_pairs(folder)
    if not pairs:
        sys.exit(f"{folder}에서 low/full 짝을 찾지 못했습니다.")
    names = [low.name for low, _ in pairs]
    print(f"영상 짝 {len(pairs)}개: " + ", ".join(names))

    try:
        roi_map = load_rois(roi_path, names)
    except (OSError, ValueError) as e:
        sys.exit(f"ROI 파일 오류: {e}")

    lows = [load(low) for low, _ in pairs]
    fulls = [load(full) for _, full in pairs]
    rois = [roi_map[name] for name in names]
    flats = [find_flat_roi(img) for img in lows]
    for name, flat in zip(names, flats):
        print(f"  {name} 평평한 영역(자동): x={flat['x']}, y={flat['y']}, w={flat['w']}, h={flat['h']}")

    rows = [("처리 안 함 (저선량 그대로)", *measure(lows, fulls, lows, flats, rois))]
    for key, params in SETTINGS:
        outs = [run_algorithm(key, img, params) for img in lows]
        rows.append((setting_name(key, params), *measure(lows, fulls, outs, flats, rois)))

    rows.sort(key=lambda r: r[1], reverse=True)
    print(f"\n{'PSNR(dB)':>9}{'잡음 감소율':>10}{'경계 보존율':>10}  설정")
    for name, p, n, e in rows:
        print(f"{p:>9.2f}{n:>10.1%}{e:>10.1%}  {name}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit("사용법: uv run python -m experiments.quality_filters <low/full DICOM 폴더> <ROI 파일>")
    main(Path(sys.argv[1]), Path(sys.argv[2]))
