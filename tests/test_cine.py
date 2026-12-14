import base64
import re

import cv2
import numpy as np
import pytest

from modules.cine import cine_data, cine_frame_position, cine_start_frame


def extract_frames(data):
    """플레이어 데이터에 담긴 JPEG 프레임을 꺼낸다."""
    encoded_frames = re.findall(
        r"data:image/jpeg;base64,([A-Za-z0-9+/=]+)",
        "\n".join(data["frames"]),
    )
    return [
        cv2.imdecode(
            np.frombuffer(base64.b64decode(encoded), dtype=np.uint8),
            cv2.IMREAD_UNCHANGED,
        )
        for encoded in encoded_frames
    ]


def test_cine_data_contains_all_frames():
    images = [
        np.zeros((100, 100), dtype=np.uint8),
        np.ones((100, 100), dtype=np.uint8),
        np.full((100, 100), 255, dtype=np.uint8),
    ]

    data = cine_data(images)

    assert len(extract_frames(data)) == 3


def test_cine_data_accepts_color_frames():
    images = [
        np.zeros((100, 100, 3), dtype=np.uint8),
        np.full((100, 100, 3), 128, dtype=np.uint8),
    ]

    data = cine_data(images)

    frames = extract_frames(data)

    assert len(frames) == 2
    assert frames[0].ndim == 3
    assert frames[0].shape[2] == 3


def test_cine_data_rejects_empty_images():
    with pytest.raises(ValueError):
        cine_data([])


def test_cine_data_rejects_invalid_image_dimensions():
    images = [np.zeros((100, 100, 4), dtype=np.uint8)]

    with pytest.raises(ValueError):
        cine_data(images)


def test_cine_data_rejects_non_uint8_image():
    images = [np.zeros((100, 100), dtype=np.float32)]

    with pytest.raises(ValueError):
        cine_data(images)


def test_cine_data_accepts_different_aspect_ratios():
    images = [
        np.zeros((100, 200), dtype=np.uint8),
        np.zeros((200, 100), dtype=np.uint8),
    ]

    data = cine_data(images)

    assert len(extract_frames(data)) == 2


def test_cine_data_start_selects_initial_frame():
    images = [
        np.zeros((100, 100), dtype=np.uint8),
        np.ones((100, 100), dtype=np.uint8),
        np.full((100, 100), 255, dtype=np.uint8),
    ]

    data = cine_data(images, start=2)

    assert data["start"] == 2
    assert len(data["frames"]) == 3


@pytest.mark.parametrize("start", [-1, 3, 100])
def test_cine_data_rejects_start_out_of_range(start):
    images = [np.zeros((100, 100), dtype=np.uint8) for _ in range(3)]

    with pytest.raises(ValueError):
        cine_data(images, start=start)


def test_cine_data_rejects_non_integer_start():
    images = [np.zeros((100, 100), dtype=np.uint8)]

    with pytest.raises(ValueError):
        cine_data(images, start=0.5)


def test_cine_data_default_max_size_is_512():
    images = [np.zeros((1200, 600), dtype=np.uint8)]

    frames = extract_frames(cine_data(images))

    assert frames[0].shape[:2] == (512, 256)


def test_cine_data_accepts_custom_max_size():
    images = [np.zeros((1200, 600), dtype=np.uint8)]

    frames = extract_frames(cine_data(images, max_size=1024))

    assert frames[0].shape[:2] == (1024, 512)


def test_cine_data_rejects_invalid_max_size():
    images = [np.zeros((100, 100), dtype=np.uint8)]

    with pytest.raises(ValueError):
        cine_data(images, max_size=0)

def test_cine_start_frame_follows_current_position():
    assert cine_start_frame("axial", 39, 78) == 39
    assert cine_start_frame("axial", 100, 78) == 77  # 범위를 넘으면 마지막 프레임
    assert cine_start_frame("coronal", 257, 129) == 64  # 4칸마다 한 프레임
    assert cine_start_frame("sagittal", 511, 129) == 128
    with pytest.raises(ValueError):
        cine_start_frame("axial", 0, 0)


def test_cine_frame_position_round_trips_with_start_frame():
    assert cine_frame_position("axial", 39, 78) == 40  # 슬라이더는 1부터
    assert cine_frame_position("coronal", 64, 512) == 257
    assert cine_frame_position("sagittal", 128, 512) == 512  # 마지막 프레임은 끝 위치
    for position in (1, 100, 257, 512):
        frame = cine_start_frame("coronal", position - 1, 129)
        assert abs(cine_frame_position("coronal", frame, 512) - position) <= 2
