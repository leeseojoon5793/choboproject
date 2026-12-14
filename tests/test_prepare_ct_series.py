from types import SimpleNamespace
import numpy as np
import pytest

import scripts.prepare_ct_series as prep
from scripts.prepare_ct_series import dicom_to_windowed_png, export_continuous_series, extract_spacing_metadata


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


def _fake_series(tmp_path, monkeypatch, numbers):
    dicom_dir = tmp_path / "dicom"
    dicom_dir.mkdir()
    for n in numbers:
        (dicom_dir / f"{n:03d}.dcm").write_bytes(b"")

    def fake_read(path):
        n = int(path.stem)
        return SimpleNamespace(
            InstanceNumber=n, PixelSpacing=[0.7, 0.7], ImagePositionPatient=[0, 0, n * 1.0],
            pixel_array=np.full((4, 4), -600, dtype=np.int16),
        )

    monkeypatch.setattr(prep.pydicom, "dcmread", fake_read)
    return dicom_dir


def test_export_writes_selected_slices_and_metadata(tmp_path, monkeypatch):
    dicom_dir = _fake_series(tmp_path, monkeypatch, range(1, 11))
    meta = export_continuous_series(dicom_dir, tmp_path / "out", start_slice=2, end_slice=8, step=3)

    assert meta["slice_range"] == [2, 8]
    assert meta["num_slices"] == 3
    assert meta["slice_spacing_mm"] == 3.0
    assert sorted(p.name for p in (tmp_path / "out").glob("*.png")) == [
        "slice_002.png", "slice_005.png", "slice_008.png",
    ]


@pytest.mark.parametrize("start, end, step, message", [
    (1, 10, 0, "step"),
    (1, 10, -1, "step"),
    (9, 2, 1, "시작 번호"),
    (50, 60, 1, "1~10번"),
])
def test_export_rejects_bad_arguments(tmp_path, monkeypatch, start, end, step, message):
    dicom_dir = _fake_series(tmp_path, monkeypatch, range(1, 11))

    with pytest.raises(ValueError, match=message):
        export_continuous_series(dicom_dir, tmp_path / "out", start_slice=start, end_slice=end, step=step)

    assert not (tmp_path / "out").exists()
