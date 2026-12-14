import cv2
import numpy as np

from algorithms.quality import validate_image


def body_mask(img: np.ndarray) -> np.ndarray:
    # 흐리게 한 뒤 Otsu로 밝은 조직과 나머지를 나누고, 가장 큰 덩어리만 몸으로 본다
    blurred = cv2.GaussianBlur(img, (15, 15), 0)
    _, mask = cv2.threshold(blurred, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if n < 2:
        raise ValueError("영상에서 몸 영역을 찾지 못했습니다.")
    biggest = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    return labels == biggest


def find_flat_roi(img: np.ndarray, size: int = 30) -> dict:
    validate_image(img)
    height, width = img.shape
    if isinstance(size, bool) or not isinstance(size, int) or size < 2:
        raise ValueError("ROI 크기는 2 이상의 정수여야 합니다.")
    if size > height or size > width:
        raise ValueError("ROI 크기가 영상보다 큽니다.")

    # anchor=(0, 0)이면 (y, x) 값이 그 점을 왼쪽 위로 하는 size×size 창의 평균이 된다
    def window_mean(a):
        res = cv2.blur(a.astype(np.float64), (size, size), anchor=(0, 0))
        return res[:height - size + 1, :width - size + 1]

    f = img.astype(np.float64)
    mean = window_mean(f)
    std = np.sqrt(np.maximum(window_mean(f * f) - mean * mean, 0))
    inside = window_mean(body_mask(img)) > 0.999

    # 창(window) 설정 때문에 최솟값·최댓값으로 잘린 픽셀이 많으면 잡음이 실제보다 작게 측정된다.
    # 그래서 잘린 비율이 낮은 위치 10%만 후보로 두고 그중 표준편차가 가장 작은 곳을 고른다
    clipped = window_mean((img == img.min()) | (img == img.max()))
    if not inside.any():
        raise ValueError("몸 안에 ROI를 놓을 자리가 없습니다. ROI 크기를 줄여 주세요.")
    limit = np.percentile(clipped[inside], 10)
    ok = inside & (clipped <= limit) & (std > 1e-3)
    if not ok.any():
        raise ValueError("밝기 변화가 있는 평평한 부위를 찾지 못했습니다.")

    y, x = np.unravel_index(np.argmin(np.where(ok, std, np.inf)), std.shape)
    return {"x": int(x), "y": int(y), "w": size, "h": size}