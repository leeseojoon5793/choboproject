import numpy as np
import pytest

from algorithms.auto_roi import body_mask, find_flat_roi
from modules.roi import validate_roi


def make_body(seed=0):
    # 어두운 배경 위에 잡음 낀 원형 몸통
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[:200, :200]
    body = (yy - 100) ** 2 + (xx - 100) ** 2 < 80 ** 2
    img = np.full((200, 200), 20.0)
    img[body] = 150 + rng.normal(0, 20, body.sum())
    return img, body, rng


def to_u8(img):
    return np.clip(img, 0, 255).astype(np.uint8)


def overlaps(roi, y0, y1, x0, x1):
    return roi["x"] < x1 and roi["x"] + roi["w"] > x0 and roi["y"] < y1 and roi["y"] + roi["h"] > y0


def test_finds_quiet_patch():
    img, _, rng = make_body()
    img[100:140, 60:100] = 150 + rng.normal(0, 3, (40, 40))
    roi = find_flat_roi(to_u8(img), size=30)
    assert 60 <= roi["x"] and roi["x"] + 30 <= 100
    assert 100 <= roi["y"] and roi["y"] + 30 <= 140


def test_roi_is_valid_and_inside_body():
    img, body, _ = make_body()
    img = to_u8(img)
    roi = find_flat_roi(img, size=20)
    validate_roi(roi, img.shape)
    assert all(type(roi[k]) is int for k in ("x", "y", "w", "h"))
    assert body[roi["y"]:roi["y"] + 20, roi["x"]:roi["x"] + 20].all()


def test_avoids_saturated_patch():
    # 255로 잘린 부위는 표준편차가 작게 나오지만 고르면 안 된다
    img, _, rng = make_body()
    img[90:130, 90:130] = 250 + rng.normal(0, 20, (40, 40))
    roi = find_flat_roi(to_u8(img), size=30)
    assert not overlaps(roi, 90, 130, 90, 130)


def test_body_mask_keeps_largest_region():
    img, body, _ = make_body()
    img[5:15, 5:15] = 150
    mask = body_mask(to_u8(img))
    assert not mask[5:15, 5:15].any()
    assert mask[100, 100]


def test_errors():
    img, _, _ = make_body()
    img = to_u8(img)
    with pytest.raises(ValueError):
        find_flat_roi(img, size=300)
    with pytest.raises(ValueError):
        find_flat_roi(img, size=True)
    with pytest.raises(ValueError):
        find_flat_roi(np.full((100, 100), 50, np.uint8))