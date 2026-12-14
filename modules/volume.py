import cv2
import numpy as np

PLANES = ("axial", "coronal", "sagittal")
PLANE_LABELS = {"axial": "횡단면", "coronal": "관상면", "sagittal": "시상면"}


def stack_slices(images: list[np.ndarray]) -> np.ndarray:
    # 횡단면을 slice_index 순서대로 넣으면 (슬라이스 수, 높이, 너비) 배열이 된다
    if not images:
        raise ValueError("슬라이스가 없습니다.")
    shape = images[0].shape
    for img in images:
        if not isinstance(img, np.ndarray) or img.ndim != 2:
            raise ValueError("슬라이스는 2차원 흑백 배열이어야 합니다.")
        if img.shape != shape:
            raise ValueError("슬라이스 크기가 서로 다릅니다.")
    return np.stack(images)


def _check_plane(plane: str) -> None:
    if plane not in PLANES:
        raise ValueError(f"단면은 {', '.join(PLANES)} 중 하나여야 합니다.")


def plane_size(volume: np.ndarray, plane: str) -> int:
    _check_plane(plane)
    depth, height, width = volume.shape
    return {"axial": depth, "coronal": height, "sagittal": width}[plane]


def reslice(volume: np.ndarray, plane: str, index: int, spacing: dict, is_mask: bool = False) -> np.ndarray:
    # spacing = {"pixel": [행 mm, 열 mm], "slice": 슬라이스 간격 mm}
    # 관상·시상면은 세로가 슬라이스 방향이라, 화면 한 칸이 정사각형이 되게 세로 길이를 간격 비율만큼 늘린다
    if volume.ndim != 3:
        raise ValueError("3차원 배열이어야 합니다.")
    if not 0 <= index < plane_size(volume, plane):
        raise ValueError("단면 번호가 범위를 벗어났습니다.")
    row_mm, col_mm = spacing["pixel"]
    slice_mm = spacing["slice"]
    if plane == "axial":
        img, horizontal_mm, vertical_mm = volume[index], col_mm, row_mm
    elif plane == "coronal":
        img, horizontal_mm, vertical_mm = volume[:, index, :], col_mm, slice_mm
    else:
        img, horizontal_mm, vertical_mm = volume[:, :, index], row_mm, slice_mm

    height = round(img.shape[0] * vertical_mm / horizontal_mm)
    if height == img.shape[0]:
        return img.copy()
    # 마스크는 라벨 값(0, 1, 2)이 섞이면 안 돼서 가장 가까운 값을 그대로 쓴다
    method = cv2.INTER_NEAREST if is_mask else cv2.INTER_LINEAR
    return cv2.resize(img, (img.shape[1], height), interpolation=method)