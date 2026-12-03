from types import SimpleNamespace
import numpy as np

from scripts.prepare_ct_series import dicom_to_windowed_png, extract_spacing_metadata


def test_extract_spacing_with_spacing_between_slices():
    ds1 = SimpleNamespace(PixelSpacing=[0.7422, 0.7422], SpacingBetweenSlices=1.0)
    px, sl = extract_spacing_metadata(ds1)
    assert px == [0.7422, 0.7422]
    assert sl == 1.0


def test_extract_spacing_fallback_to_image_position_z():
    ds1 = SimpleNamespace(PixelSpacing=[0.65, 0.65], ImagePositionPatient=[0.0, 0.0, -120.5])
    ds2 = SimpleNamespace(PixelSpacing=[0.65, 0.65], ImagePositionPatient=[0.0, 0.0, -119.0])
    px, sl = extract_spacing_metadata(ds1, ds2)
    assert px == [0.65, 0.65]
    assert sl == 1.5


def test_dicom_to_windowed_png_range():
    ds = SimpleNamespace(
        pixel_array=np.array([[-1350, -600], [150, 900]], dtype=np.int16),
        RescaleSlope=1.0,
        RescaleIntercept=0.0,
    )
    img = dicom_to_windowed_png(ds, center=-600.0, width=1500.0)
    arr = np.array(img)
    assert arr.shape == (2, 2)
    assert arr[0, 0] == 0
    assert arr[0, 1] == 128
    assert arr[1, 1] == 255
