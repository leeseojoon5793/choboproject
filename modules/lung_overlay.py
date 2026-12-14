"""AI 폐 분할 마스크를 뷰어에 그리기 위한 계산 (역할 C). Streamlit·torch 없이 돌아간다.

마스크 값: 0 배경, 1 오른쪽 폐, 2 왼쪽 폐
"""
import math

import cv2
import numpy as np

LUNG_LABELS = {1: "오른쪽 폐", 2: "왼쪽 폐"}
LUNG_COLORS = {1: "#00e5ff", 2: "#ffb300"}


def _check_mask(mask: np.ndarray) -> None:
    if not isinstance(mask, np.ndarray) or mask.ndim != 2:
        raise ValueError("마스크는 2차원 배열이어야 합니다.")


def _check_volume_mask(mask: np.ndarray) -> None:
    if not isinstance(mask, np.ndarray) or mask.ndim != 3:
        raise ValueError("3차원 마스크여야 합니다.")


def _valid_spacing(values) -> bool:
    return (
        isinstance(values, (list, tuple))
        and all(
            not isinstance(v, bool)
            and isinstance(v, (int, float))
            and math.isfinite(v)
            and v > 0
            for v in values
        )
    )


def lung_areas(mask: np.ndarray) -> dict:
    """오른쪽·왼쪽 폐의 면적(픽셀 수)."""
    _check_mask(mask)
    return {"right": int((mask == 1).sum()), "left": int((mask == 2).sum())}


def lung_areas_cm2(mask: np.ndarray, pixel_spacing: list | tuple) -> dict:
    """2차원 마스크의 좌·우 폐 면적(cm²).

    pixel_spacing은 [행 간격(mm), 열 간격(mm)]이다.
    """
    _check_mask(mask)
    if not _valid_spacing(pixel_spacing) or len(pixel_spacing) != 2:
        raise ValueError("픽셀 간격은 양수인 행·열 간격(mm)이어야 합니다.")

    pixel_area_cm2 = pixel_spacing[0] * pixel_spacing[1] / 100
    areas = lung_areas(mask)
    return {
        side: count * pixel_area_cm2
        for side, count in areas.items()
    }


def lung_volumes_l(mask: np.ndarray, spacing: dict) -> dict:
    """3차원 마스크의 좌·우 폐 부피(L).

    spacing은 {"pixel": [행 간격(mm), 열 간격(mm)], "slice": 간격(mm)}이다.
    """
    _check_volume_mask(mask)

    if not isinstance(spacing, dict):
        raise ValueError("간격 정보가 올바르지 않습니다.")

    pixel = spacing.get("pixel")
    slice_mm = spacing.get("slice")

    if (
        not _valid_spacing(pixel)
        or len(pixel) != 2
        or not _valid_spacing((slice_mm,))
    ):
        raise ValueError("3차원 부피 계산에 필요한 간격 정보가 올바르지 않습니다.")

    voxel_volume_l = pixel[0] * pixel[1] * slice_mm / 1_000_000
    return {
        "right": int((mask == 1).sum()) * voxel_volume_l,
        "left": int((mask == 2).sum()) * voxel_volume_l,
    }


def lung_contours(mask: np.ndarray) -> dict:
    """라벨(1, 2)별 윤곽선 목록. 영상에서는 오른쪽 폐가 왼쪽에 보인다."""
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


def overlay_contours(gray: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """회색 CT 영상 위에 좌우 폐 윤곽선을 그린 RGB 컬러 영상을 반환한다."""
    if not isinstance(gray, np.ndarray) or gray.ndim != 2:
        raise ValueError("회색 영상은 2차원 배열이어야 합니다.")

    if gray.dtype != np.uint8:
        raise ValueError("회색 영상은 uint8 형식이어야 합니다.")

    _check_mask(mask)

    if gray.shape != mask.shape:
        raise ValueError("회색 영상과 폐 마스크의 크기가 다릅니다.")

    # 회색 영상을 RGB 3채널로 변환한다.
    output = cv2.cvtColor(gray, cv2.COLOR_GRAY2RGB)

    contours = lung_contours(mask)

    for label, lines in contours.items():
        color_hex = LUNG_COLORS[label].lstrip("#")
        color = tuple(
            int(color_hex[index:index + 2], 16)
            for index in (0, 2, 4)
        )

        for xs, ys in lines:
            points = np.array(
                list(zip(xs, ys)),
                dtype=np.int32,
            ).reshape((-1, 1, 2))

            cv2.polylines(
                output,
                [points],
                isClosed=True,
                color=color,
                thickness=2,
                lineType=cv2.LINE_8,
            )

    return output