import numpy as np

from modules.viewer_figure import build_compare_figure, roi_from_box


def images():
    a = np.zeros((20, 30), dtype=np.uint8)
    b = np.full((20, 30), 100, dtype=np.uint8)
    return a, b


def test_two_images_side_by_side():
    a, b = images()
    fig = build_compare_figure(a, b)
    assert len(fig.data) == 2
    assert np.array_equal(np.asarray(fig.data[0].z), a)
    assert np.array_equal(np.asarray(fig.data[1].z), b)


def test_no_roi_no_rectangle():
    fig = build_compare_figure(*images())
    assert len(fig.layout.shapes) == 0


def test_roi_drawn_on_both_images():
    roi = {"x": 2, "y": 3, "w": 4, "h": 5}
    fig = build_compare_figure(*images(), roi=roi)
    assert len(fig.layout.shapes) == 2
    rect = fig.layout.shapes[0]
    assert (rect.x0, rect.y0, rect.x1, rect.y1) == (1.5, 2.5, 5.5, 7.5)


def test_axes_hidden_and_black_background():
    fig = build_compare_figure(*images())
    assert fig.layout.xaxis.visible is False
    assert fig.layout.yaxis.visible is False
    assert fig.layout.paper_bgcolor == "black"


def test_corner_labels_on_each_image():
    fig = build_compare_figure(*images(), labels=("C900 · 3/8 · 원본", "Median 필터 · 필터 크기 3"))
    texts = [a.text for a in fig.layout.annotations]
    assert texts == ["C900 · 3/8 · 원본", "Median 필터 · 필터 크기 3"]


def test_box_becomes_roi():
    # 빨간 사각형 좌표(1.5~5.5, 2.5~7.5)를 다시 넣으면 원래 ROI가 나온다
    assert roi_from_box({"x": [1.5, 5.5], "y": [2.5, 7.5]}, (20, 30)) == {"x": 2, "y": 3, "w": 4, "h": 5}


def test_box_drawn_backwards_and_outside_is_clipped():
    roi = roi_from_box({"x": [40.0, 25.2], "y": [-3.0, 4.1]}, (20, 30))
    assert roi == {"x": 25, "y": 0, "w": 5, "h": 4}


def test_tiny_box_is_ignored():
    assert roi_from_box({"x": [3.0, 3.2], "y": [3.0, 9.0]}, (20, 30)) is None
