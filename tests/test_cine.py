import re

import numpy as np
import pytest

from modules.cine import cine_html


def test_cine_html_contains_all_frames():
    images = [
        np.zeros((100, 100), dtype=np.uint8),
        np.ones((100, 100), dtype=np.uint8),
        np.full((100, 100), 255, dtype=np.uint8),
    ]

    html = cine_html(images)

    embedded_frames = re.findall(
        r"data:image/jpeg;base64,[A-Za-z0-9+/=]+",
        html,
    )

    assert len(embedded_frames) == 3


def test_cine_html_rejects_empty_images():
    with pytest.raises(ValueError):
        cine_html([])


def test_cine_html_rejects_3d_image():
    images = [np.zeros((100, 100, 3), dtype=np.uint8)]

    with pytest.raises(ValueError):
        cine_html(images)


def test_cine_html_accepts_different_aspect_ratios():
    images = [
        np.zeros((100, 200), dtype=np.uint8),
        np.zeros((200, 100), dtype=np.uint8),
    ]

    html = cine_html(images)

    embedded_frames = re.findall(
        r"data:image/jpeg;base64,[A-Za-z0-9+/=]+",
        html,
    )

    assert len(embedded_frames) == 2