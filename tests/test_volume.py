import numpy as np
import pytest

from modules.volume import plane_size, reslice, stack_slices

SPACING = {"pixel": [0.5, 0.5], "slice": 2.0}


def make_volume():
    # 슬라이스 4장, 높이 6, 너비 8. 값 = 100*z + 10*y + x 라서 위치를 값으로 확인할 수 있다
    z, y, x = np.mgrid[:4, :6, :8]
    return (100 * z + 10 * y + x).astype(np.uint16)


def test_stack_slices_order_and_shape():
    imgs = [np.full((3, 5), i, np.uint8) for i in range(4)]
    vol = stack_slices(imgs)
    assert vol.shape == (4, 3, 5)
    assert [vol[i, 0, 0] for i in range(4)] == [0, 1, 2, 3]


def test_stack_slices_rejects_bad_input():
    with pytest.raises(ValueError):
        stack_slices([])
    with pytest.raises(ValueError):
        stack_slices([np.zeros((3, 5), np.uint8), np.zeros((3, 4), np.uint8)])
    with pytest.raises(ValueError):
        stack_slices([np.zeros((3, 5, 3), np.uint8)])


def test_plane_size():
    vol = make_volume()
    assert [plane_size(vol, p) for p in ("axial", "coronal", "sagittal")] == [4, 6, 8]
    with pytest.raises(ValueError):
        plane_size(vol, "oblique")


def test_axial_is_original_slice():
    vol = make_volume()
    assert np.array_equal(reslice(vol, "axial", 2, SPACING), vol[2])


def test_coronal_and_sagittal_stretched_by_spacing():
    vol = make_volume()
    cor = reslice(vol, "coronal", 3, SPACING, is_mask=True)
    sag = reslice(vol, "sagittal", 5, SPACING, is_mask=True)
    # 슬라이스 간격 2mm / 픽셀 0.5mm = 4배 → 세로 4장이 16칸
    assert cor.shape == (16, 8) and sag.shape == (16, 6)
    assert cor[0, 0] == 30 and cor[-1, -1] == 337
    assert sag[0, 0] == 5 and sag[-1, -1] == 355


def test_mask_keeps_label_values():
    mask = np.zeros((4, 6, 8), np.uint8)
    mask[1:3, :, :4] = 1
    mask[1:3, :, 4:] = 2
    cor = reslice(mask, "coronal", 2, SPACING, is_mask=True)
    assert set(np.unique(cor)) == {0, 1, 2}


def test_reslice_rejects_out_of_range():
    vol = make_volume()
    with pytest.raises(ValueError):
        reslice(vol, "coronal", 6, SPACING)
    with pytest.raises(ValueError):
        reslice(vol, "axial", -1, SPACING)