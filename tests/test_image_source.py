import numpy as np
import pytest

from modules.dicom_fake import make_series_bytes, make_slice_bytes, phantom_hu
from modules.dicom_io import DicomError, apply_window, read_dicom
from modules.image_source import (
    load_slice, load_slice_hu, load_volume, load_volume_hu, slice_info, slice_info_text,
)


@pytest.fixture
def data_dir(tmp_path, monkeypatch):
    monkeypatch.setattr("modules.image_source.data_path", lambda rel: tmp_path / rel)
    return tmp_path


def _write(data_dir, rel, data):
    path = data_dir / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return rel


def test_load_slice_uses_case_window(data_dir):
    hu = phantom_hu(32, noise=50, seed=1)
    rel = _write(data_dir, "low_dose_images/C1/001.dcm", make_slice_bytes(hu=hu))

    assert np.array_equal(load_slice_hu(rel), read_dicom(data_dir / rel).hu)
    assert np.array_equal(load_slice(rel), apply_window(np.rint(hu), -600, 1500))
    case = {"window_setting": {"center": 40, "width": 400}}
    assert np.array_equal(load_slice(rel, case), apply_window(np.rint(hu), 40, 400))


def test_volume_keeps_given_order(data_dir):
    rels = [_write(data_dir, f"v/{i:03d}.dcm", b) for i, b in enumerate(make_series_bytes(3, size=16), 1)]
    vol = load_volume_hu(rels[::-1])
    assert vol.shape == (3, 16, 16)
    assert np.array_equal(vol[0], load_slice_hu(rels[2]))
    assert load_volume(rels).dtype == np.uint8


def test_volume_rejects_mixed_sizes_and_empty(data_dir):
    a = _write(data_dir, "a.dcm", make_slice_bytes(size=16))
    b = _write(data_dir, "b.dcm", make_slice_bytes(size=32))
    with pytest.raises(DicomError, match="크기가 다른"):
        load_volume_hu([a, b])
    with pytest.raises(DicomError):
        load_volume_hu([])


def test_legacy_png_case_gets_clear_message(data_dir):
    with pytest.raises(DicomError, match="다시 등록"):
        load_slice("low_dose_images/C1/001.png")
    with pytest.raises(DicomError):
        load_slice("")


def test_slice_info_and_text(data_dir):
    rel = _write(data_dir, "x.dcm", make_slice_bytes(size=16, z_mm=-120.5, pixel_spacing_mm=(0.7, 0.7),
                                                     slice_thickness_mm=1.0))
    info = slice_info(rel)
    assert info == {"manufacturer": "SIEMENS", "model": "Somatom Definition Flash", "slice_thickness_mm": 1.0,
                    "pixel_spacing_mm": [0.7, 0.7], "z_mm": -120.5,
                    "scan": {"kvp": 120.0, "mas": 25.0, "ma": None, "ctdi_vol": 1.5, "kernel": "B30f"}}
    assert slice_info_text(info) == ("SIEMENS Somatom Definition Flash · 두께 1 mm · 간격 0.7×0.7 mm · 위치 -120.5 mm · "
                                     "120 kVp · 25 mAs · CTDIvol 1.50 mGy · 커널 B30f")
    assert slice_info_text({}) == "촬영 정보 없음"
