"""AI 폐 분할 마스크를 뷰어에 그리기 위한 계산 (역할 C). Streamlit·torch 없이 돌아간다.

마스크 값: 0 배경, 1 오른쪽 폐, 2 왼쪽 폐 (영상에서는 오른쪽 폐가 왼쪽에 보인다)
"""
import cv2
import numpy as np

LUNG_LABELS = {1: "오른쪽 폐", 2: "왼쪽 폐"}
LUNG_COLORS = {1: "#00e5ff", 2: "#ffb300"}


def _check_mask(mask: np.ndarray) -> None:
    if not isinstance(mask, np.ndarray) or mask.ndim != 2:
        raise ValueError("마스크는 2차원 배열이어야 합니다.")


def lung_areas(mask: np.ndarray) -> dict:
    """오른쪽·왼쪽 폐의 면적(픽셀 수)."""
    _check_mask(mask)
    return {"right": int((mask == 1).sum()), "left": int((mask == 2).sum())}


def lung_contours(mask: np.ndarray) -> dict:
    """라벨(1, 2)별 윤곽선 목록. 윤곽선 하나는 (x 좌표 목록, y 좌표 목록)이고, 처음 점으로 돌아와 닫혀 있다."""
    _check_mask(mask)
    contours = {}
    for label in LUNG_LABELS:
        binary = (mask == label).astype(np.uint8)
        found, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        lines = []
        for contour in found:
            points = contour[:, 0, :]
            xs = [int(x) for x in points[:, 0]] + [int(points[0, 0])]
            ys = [int(y) for y in points[:, 1]] + [int(points[0, 1])]
            lines.append((xs, ys))
        contours[label] = lines
    return contours
