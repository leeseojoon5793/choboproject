import numpy as np
import pytest

from modules.lung_overlay import LUNG_COLORS, lung_areas, lung_contours
from modules.viewer_figure import build_compare_figure


def make_mask():
    mask = np.zeros((20, 20), np.uint8)
    mask[2:10, 3:8] = 1     # 8×5 = 40픽셀
    mask[5:15, 12:18] = 2   # 10×6 = 60픽셀
    return mask


def test_areas_count_each_lung():
    assert lung_areas(make_mask()) == {"right": 40, "left": 60}


def test_empty_mask_has_no_area_and_no_contour():
    empty = np.zeros((10, 10), np.uint8)
    assert lung_areas(empty) == {"right": 0, "left": 0}
    assert lung_contours(empty) == {1: [], 2: []}


def test_contour_follows_square_edge_and_is_closed():
    xs, ys = lung_contours(make_mask())[1][0]
    assert (xs[0], ys[0]) == (xs[-1], ys[-1])
    assert (min(xs), max(xs), min(ys), max(ys)) == (3, 7, 2, 9)


def test_separate_pieces_give_separate_contours():
    mask = np.zeros((20, 20), np.uint8)
    mask[1:4, 1:4] = 1
    mask[10:14, 10:14] = 1
    assert len(lung_contours(mask)[1]) == 2


def test_rejects_non_2d_mask():
    with pytest.raises(ValueError):
        lung_areas(np.zeros((4, 4, 3), np.uint8))
    with pytest.raises(ValueError):
        lung_contours([[0, 1], [1, 0]])


def test_figure_without_contours_has_only_images():
    img = np.zeros((20, 20), np.uint8)
    fig = build_compare_figure(img, img)
    assert [t.type for t in fig.data] == ["heatmap", "heatmap"]


def test_figure_draws_contours_in_lung_colors():
    img = np.zeros((20, 20), np.uint8)
    contours = lung_contours(make_mask())
    fig = build_compare_figure(img, img, contours=(contours, contours))
    lines = [t for t in fig.data if t.type == "scatter"]
    assert len(lines) == 4
    assert {t.line.color for t in lines} == {LUNG_COLORS[1], LUNG_COLORS[2]}


def test_figure_can_draw_contours_on_one_side_only():
    img = np.zeros((20, 20), np.uint8)
    contours = lung_contours(make_mask())
    fig = build_compare_figure(img, img, contours=(None, contours))
    assert len([t for t in fig.data if t.type == "scatter"]) == 2


def test_lung_areas_cm2():
    from modules.lung_overlay import lung_areas_cm2

    result = lung_areas_cm2(make_mask(), [0.5, 0.5])

    assert result["right"] == pytest.approx(0.1)
    assert result["left"] == pytest.approx(0.15)


def test_lung_volumes_l():
    from modules.lung_overlay import lung_volumes_l

    mask = np.zeros((10, 20, 20), np.uint8)
    mask[:2, 2:10, 3:8] = 1
    mask[:3, 5:15, 12:18] = 2

    result = lung_volumes_l(
        mask,
        {"pixel": [0.5, 0.5], "slice": 2.0},
    )

    assert result["right"] == pytest.approx(0.00004)
    assert result["left"] == pytest.approx(0.00009)


def test_lung_volumes_rejects_2d_mask():
    from modules.lung_overlay import lung_volumes_l

    with pytest.raises(ValueError):
        lung_volumes_l(
            make_mask(),
            {"pixel": [0.5, 0.5], "slice": 2.0},
        )


def test_lung_areas_cm2_rejects_invalid_spacing():
    from modules.lung_overlay import lung_areas_cm2

    with pytest.raises(ValueError):
        lung_areas_cm2(make_mask(), [0, 0.5])


def test_lung_volumes_rejects_invalid_spacing():
    from modules.lung_overlay import lung_volumes_l

    mask = np.zeros((2, 10, 10), np.uint8)

    with pytest.raises(ValueError):
        lung_volumes_l(mask, {"pixel": [0.5, 0.5], "slice": 0})
