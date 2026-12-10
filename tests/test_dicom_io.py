import io

import numpy as np
import pydicom
import pytest
from PIL import Image

from algorithms.registry import run_algorithm
from modules import dicom_io
from modules.dicom_fake import make_series_bytes, make_slice_bytes, phantom_hu
from modules.dicom_io import (
    DEFAULT_WINDOW, DicomError, anonymize, apply_window, check_upload, dataset_from_hu, identifying_fields,
    load_image, read_dicom, read_header, read_series, to_bytes, window_of,
)
from modules.roi import roi_stats
from scripts.prepare_ct_series import dicom_to_windowed_png


def _ds(data: bytes) -> pydicom.Dataset:
    return pydicom.dcmread(io.BytesIO(data))


# ---------- 읽기 ----------

def test_roundtrip_keeps_hu_and_metadata():
    hu = np.array([[-1000, -600, -1], [0, 40, 1500]], dtype=np.float32)
    data = make_slice_bytes(hu=hu, z_mm=-120.5, instance_number=7, pixel_spacing_mm=(0.6, 0.7), slice_thickness_mm=1.5)

    s = read_dicom(data)

    assert s.hu.dtype == np.float32 and np.array_equal(s.hu, hu)
    assert s.pixel_spacing_mm == (0.6, 0.7)
    assert s.slice_thickness_mm == 1.5 and s.z_mm == -120.5 and s.instance_number == 7
    assert s.manufacturer == "SIEMENS" and s.model == "Somatom Definition Flash" and s.body_part == "CHEST"
    assert s.window == DEFAULT_WINDOW
    info = s.info()
    assert info["rows"] == 2 and info["columns"] == 3 and info["pixel_spacing_mm"] == [0.6, 0.7]


def test_reads_path_and_file_object(tmp_path):
    data = make_slice_bytes(size=32)
    path = tmp_path / "a.dcm"
    path.write_bytes(data)
    assert np.array_equal(read_dicom(path).hu, read_dicom(data).hu)
    assert np.array_equal(read_dicom(str(path)).hu, read_dicom(io.BytesIO(data)).hu)


def test_rescale_slope_and_intercept_applied():
    # 실제 CT처럼 부호 없는 저장값 + RescaleIntercept -1024
    ds = _ds(make_slice_bytes(size=16))
    raw = np.array([[0, 1024], [1064, 2048]], dtype=np.uint16)
    ds.Rows, ds.Columns = raw.shape
    ds.PixelRepresentation = 0
    ds.PixelData = raw.tobytes()
    ds.RescaleIntercept = -1024
    ds.RescaleSlope = 1

    assert read_dicom(to_bytes(ds)).hu.tolist() == [[-1024, 0], [40, 1024]]


def test_missing_optional_tags_become_none():
    ds = _ds(make_slice_bytes(size=16))
    for name in ("PixelSpacing", "SliceThickness", "ImagePositionPatient", "SliceLocation", "WindowCenter",
                 "WindowWidth", "InstanceNumber", "Manufacturer"):
        delattr(ds, name)
    s = read_dicom(to_bytes(ds))
    assert s.pixel_spacing_mm is None and s.slice_thickness_mm is None and s.z_mm is None
    assert s.window is None and s.instance_number is None and s.manufacturer == ""


def test_read_header_skips_pixels():
    ds = read_header(make_slice_bytes(size=32))
    assert ds.Rows == 32 and "PixelData" not in ds


@pytest.mark.parametrize("data", [b"not a dicom", b"\x89PNG\r\n\x1a\n" + b"0" * 200])
def test_non_dicom_rejected(data):
    with pytest.raises(DicomError, match="DICOM 파일이 아닙니다"):
        read_dicom(data)


def test_png_upload_rejected():
    buffer = io.BytesIO()
    Image.fromarray(np.zeros((8, 8), np.uint8)).save(buffer, format="PNG")
    with pytest.raises(DicomError, match="DICOM 파일이 아닙니다"):
        check_upload(buffer.getvalue())


def test_truncated_file_rejected():
    data = make_slice_bytes(size=64)
    with pytest.raises(DicomError):
        read_dicom(data[: len(data) // 2])


def test_missing_file_message(tmp_path):
    with pytest.raises(DicomError, match="찾을 수 없습니다"):
        read_dicom(tmp_path / "none.dcm")


# ---------- 업로드 검사 ----------

def test_check_upload_accepts_ct():
    s = check_upload(make_slice_bytes(size=32))
    assert s.shape == (32, 32)


def test_check_upload_rejects_empty_and_large(monkeypatch):
    with pytest.raises(DicomError, match="빈 파일"):
        check_upload(b"")
    monkeypatch.setattr(dicom_io, "MAX_DICOM_BYTES", 100)
    with pytest.raises(DicomError, match="너무 큽니다"):
        check_upload(make_slice_bytes(size=32))


def test_check_upload_rejects_other_modality():
    ds = _ds(make_slice_bytes(size=16))
    ds.Modality = "MR"
    with pytest.raises(DicomError, match="CT 영상만"):
        check_upload(to_bytes(ds))


def test_check_upload_rejects_huge_dimensions(monkeypatch):
    data = make_slice_bytes(size=32)
    monkeypatch.setattr(dicom_io, "MAX_IMAGE_DIMENSION", 16)
    with pytest.raises(DicomError, match="너무 큽니다"):
        check_upload(data)


def test_color_and_multiframe_rejected():
    ds = _ds(make_slice_bytes(size=16))
    ds.SamplesPerPixel = 3
    with pytest.raises(DicomError, match="흑백"):
        check_upload(to_bytes(ds))
    ds = _ds(make_slice_bytes(size=16))
    ds.NumberOfFrames = 2
    with pytest.raises(DicomError, match="여러 장"):
        check_upload(to_bytes(ds))


def test_no_pixel_data_rejected():
    ds = _ds(make_slice_bytes(size=16))
    del ds.PixelData
    with pytest.raises(DicomError, match="영상 데이터가 없는"):
        check_upload(to_bytes(ds))


def test_compressed_dicom_gives_clear_message(monkeypatch):
    def fail(self):
        raise NotImplementedError("no handler")

    monkeypatch.setattr(pydicom.Dataset, "pixel_array", property(fail))
    with pytest.raises(DicomError, match="압축된 DICOM"):
        check_upload(make_slice_bytes(size=16))


# ---------- 창 ----------

def test_window_matches_old_png_conversion_exactly():
    # 예전 PNG 변환(prepare_ct_series)과 같은 배열이 나와야 실험 수치가 그대로다. 창 밖 값·경계·잡음 포함
    hu = phantom_hu(96, noise=300, seed=3)
    hu[0, :6] = [-3000, -1350, -1349.5, 149.5, 150, 3000]
    ds = _ds(make_slice_bytes(hu=hu))

    for center, width in ((-600, 1500), (40, 400), (400, 1800)):
        old = np.array(dicom_to_windowed_png(ds, center=center, width=width))
        new = apply_window(read_dicom(to_bytes(ds)).hu, center, width)
        assert new.dtype == np.uint8
        assert np.array_equal(old, new), (center, width)


def test_apply_window_values_and_3d():
    hu = np.array([[-1350, -600, 150, 2000]], dtype=np.float32)
    assert apply_window(hu).tolist() == [[0, 128, 255, 255]]
    volume = np.stack([hu, hu])
    assert apply_window(volume).shape == (2, 1, 4)


@pytest.mark.parametrize("width", [0, -10, float("nan"), "x"])
def test_apply_window_bad_width(width):
    with pytest.raises(ValueError):
        apply_window(np.zeros((2, 2)), 0, width)


def test_window_of_case_and_defaults():
    assert window_of({"window_setting": {"center": 40, "width": 400}}) == {"center": 40.0, "width": 400.0}
    assert window_of({"center": -500, "width": 1000}) == {"center": -500.0, "width": 1000.0}
    for bad in (None, {}, {"window_setting": None}, {"center": 1}, {"center": 0, "width": 0}):
        assert window_of(bad) == DEFAULT_WINDOW


def test_load_image_feeds_existing_algorithms():
    data = make_slice_bytes(size=64, noise=40)
    img = load_image(data, {"window_setting": {"center": -600, "width": 1500}})

    assert img.dtype == np.uint8 and img.shape == (64, 64)
    assert np.array_equal(img, apply_window(read_dicom(data).hu))
    # 필터·ROI 통계는 고치지 않고 그대로 동작해야 한다
    assert run_algorithm("median", img, {"ksize": 3}).shape == img.shape
    assert roi_stats(img, {"x": 10, "y": 10, "w": 8, "h": 8})["count"] == 64


# ---------- 시리즈 ----------

def test_series_sorted_by_position_with_spacing():
    s = read_series(make_series_bytes(6, size=32, slice_spacing_mm=2.5, shuffle=True, seed=1))

    assert s.volume.shape == (6, 32, 32)
    assert [x.instance_number for x in s.slices] == [1, 2, 3, 4, 5, 6]
    assert [x.z_mm for x in s.slices] == sorted((x.z_mm for x in s.slices), reverse=True)  # 머리 쪽부터
    assert s.spacing() == {"pixel": [0.7, 0.7], "slice": 2.5}


def test_series_falls_back_to_instance_number():
    items = []
    for i in (3, 1, 2):
        ds = _ds(make_slice_bytes(size=16, instance_number=i, hu=np.full((16, 16), i * 100.0)))
        del ds.ImagePositionPatient
        del ds.SliceLocation
        items.append(to_bytes(ds))
    s = read_series(items)
    assert [x.instance_number for x in s.slices] == [1, 2, 3]
    assert s.volume[:, 0, 0].tolist() == [100, 200, 300]
    assert s.slice_spacing_mm == 1.0  # 위치가 없으면 SliceThickness


def test_series_rejects_mixed_sizes_duplicates_and_empty():
    with pytest.raises(DicomError, match="크기가 다른"):
        read_series([make_slice_bytes(size=16), make_slice_bytes(size=32, z_mm=1)])
    with pytest.raises(DicomError, match="같은 위치"):
        read_series([make_slice_bytes(size=16, z_mm=5), make_slice_bytes(size=16, z_mm=5)])
    with pytest.raises(DicomError, match="없습니다"):
        read_series([])


def test_series_spacing_none_without_pixel_spacing():
    ds = _ds(make_slice_bytes(size=16))
    del ds.PixelSpacing
    assert read_series([to_bytes(ds)]).spacing() is None


# ---------- 익명화·쓰기 ----------

def test_anonymize_removes_identifiers_and_keeps_original():
    ds = _ds(make_slice_bytes(size=16))
    ds.PatientName = "Hong^Gildong"
    ds.PatientBirthDate = "19800101"
    ds.InstitutionName = "Some Hospital"
    ds.add_new(0x00091010, "LO", "private value")
    assert {"PatientName", "PatientBirthDate", "InstitutionName"} <= set(identifying_fields(ds))

    clean = anonymize(ds, "C001")

    assert str(clean.PatientName) == "C001" and clean.PatientID == "C001"
    assert "PatientBirthDate" not in clean and "InstitutionName" not in clean
    assert (0x0009, 0x1010) not in clean
    assert clean.PatientIdentityRemoved == "YES"
    assert identifying_fields(clean) == ["PatientName", "PatientID"]  # 케이스 ID만 남음
    assert str(ds.PatientName) == "Hong^Gildong"  # 원본은 그대로
    assert np.array_equal(read_dicom(to_bytes(clean)).hu, read_dicom(to_bytes(ds)).hu)


def test_dataset_from_hu_derived_and_limits():
    ds = dataset_from_hu(np.array([[-40000.0, 40000.0]]), case_id="C001", derived=True, series_description="median")
    s = read_dicom(to_bytes(ds))
    assert s.hu.tolist() == [[-32768, 32767]]  # int16 범위로 잘림
    assert list(ds.ImageType) == ["DERIVED", "SECONDARY"] and ds.SeriesDescription == "median"

    with pytest.raises(ValueError, match="2차원"):
        dataset_from_hu(np.zeros((2, 2, 2)), case_id="C001")
    with pytest.raises(ValueError, match="NaN"):
        dataset_from_hu(np.array([[np.nan]]), case_id="C001")


def test_saved_file_is_standard_dicom():
    data = to_bytes(dataset_from_hu(np.zeros((4, 4)), case_id="C001"))
    assert data[128:132] == b"DICM"  # 다른 DICOM 뷰어에서도 열리는 표준 파일 형식


# ---------- 가짜 자료 ----------

def test_phantom_regions_and_determinism():
    hu = phantom_hu(128)
    assert hu[0, 0] == -1000  # 몸 밖 공기
    assert hu[60, 40] == -850 and hu[60, 88] == -850  # 좌우 폐
    assert hu[96, 64] == 700  # 척추
    assert np.array_equal(phantom_hu(64, noise=40, seed=5), phantom_hu(64, noise=40, seed=5))
    assert (phantom_hu(128, z=1.0) == -850).sum() < (hu == -850).sum()  # 끝으로 갈수록 폐가 작다
    with pytest.raises(ValueError):
        phantom_hu(8)


def test_fake_series_share_series_uid():
    slices = [read_dicom(b) for b in make_series_bytes(3, size=16)]
    assert len({s.series_uid for s in slices}) == 1
    assert len({s.sop_uid for s in slices}) == 3


def test_make_fake_dicom_script(tmp_path):
    from scripts.make_fake_dicom import main

    paths = main(["--out", str(tmp_path / "FAKE"), "--slices", "3", "--size", "32"])

    assert [p.name for p in paths] == ["slice_001.dcm", "slice_002.dcm", "slice_003.dcm"]
    assert read_series(paths).volume.shape == (3, 32, 32)
    with pytest.raises(SystemExit):
        main(["--out", str(tmp_path / "X"), "--slices", "0"])


def test_window_to_hu_inverts_apply_window():
    from modules.dicom_io import window_to_hu

    hu = phantom_hu(64, noise=50, seed=2)
    img = apply_window(hu, -600, 1500)
    back = window_to_hu(img, -600, 1500)

    inside = (hu >= -1350) & (hu <= 150)
    assert np.abs(back[inside] - hu[inside]).max() <= 1500 / 255 / 2 + 1e-3  # 반 칸 이하 오차
    assert np.array_equal(apply_window(back, -600, 1500), img)  # 다시 창을 적용하면 같은 영상
    # 필터 결과를 DICOM으로 저장했다가 읽어도 같은 8비트 영상이 나온다
    saved = read_dicom(to_bytes(dataset_from_hu(window_to_hu(img), case_id="C001", derived=True))).hu
    assert np.abs(apply_window(saved).astype(int) - img.astype(int)).max() <= 1

    with pytest.raises(ValueError, match="8비트"):
        window_to_hu(hu)
    with pytest.raises(ValueError):
        window_to_hu(img, 0, 0)


# ---------- 잘못 만들어진 파일 ----------

def test_header_claims_larger_image_than_data():
    ds = _ds(make_slice_bytes(size=16))
    ds.Rows, ds.Columns = 4000, 4000  # 헤더만 크고 실제 데이터는 16×16
    with pytest.raises(DicomError, match="영상 데이터를 읽을 수 없습니다"):
        check_upload(to_bytes(ds))


def test_zero_size_header_rejected():
    ds = _ds(make_slice_bytes(size=16))
    ds.Rows = 0
    with pytest.raises(DicomError, match="크기 정보"):
        check_upload(to_bytes(ds))


def test_garbage_rescale_values_fall_back():
    ds = _ds(make_slice_bytes(hu=np.array([[100.0]])))
    # 잘못 만든 파일처럼 숫자 칸에 글자를 넣는다 (pydicom은 DS 칸에 직접 넣는 것을 막아서 문자 칸으로 넣는다)
    ds[0x00281053] = pydicom.DataElement(0x00281053, "LO", "abc")  # RescaleSlope
    ds[0x00281052] = pydicom.DataElement(0x00281052, "LO", "")  # RescaleIntercept
    assert read_dicom(to_bytes(ds)).hu.tolist() == [[100.0]]


# ---------- DICOM·PNG 비교 스크립트 ----------

def _write_case(tmp_path, n=3, rename=False):
    dicom_dir, png_dir = tmp_path / "dcm", tmp_path / "png"
    dicom_dir.mkdir()
    png_dir.mkdir()
    for i, data in enumerate(make_series_bytes(n, size=32, noise=200, seed=4), start=1):
        (dicom_dir / f"IM{i}.dcm").write_bytes(data)
        ds = _ds(data)
        number = i + 10 if rename else int(ds.InstanceNumber)
        dicom_to_windowed_png(ds).save(png_dir / f"C900_low_slice_{number:03d}.png")
    return dicom_dir, png_dir


def test_compare_script_reports_equal(tmp_path, capsys):
    from scripts.compare_dicom_png import main

    dicom_dir, png_dir = _write_case(tmp_path)
    assert main(["--dicom-dir", str(dicom_dir), "--png-dir", str(png_dir)]) == 0
    assert "3쌍 중 3쌍 같음" in capsys.readouterr().out


def test_compare_script_detects_difference_and_renumbered(tmp_path, capsys):
    from scripts.compare_dicom_png import main

    dicom_dir, png_dir = _write_case(tmp_path, rename=True)
    assert main(["--dicom-dir", str(dicom_dir), "--png-dir", str(png_dir)]) == 1  # 번호가 안 맞음
    assert main(["--dicom-dir", str(dicom_dir), "--png-dir", str(png_dir), "--by-order"]) == 0

    png = sorted(png_dir.glob("*.png"))[0]
    arr = np.array(Image.open(png))
    arr[0, 0] = 255 - arr[0, 0]
    Image.fromarray(arr).save(png)
    assert main(["--dicom-dir", str(dicom_dir), "--png-dir", str(png_dir), "--by-order"]) == 1
    assert "다른 픽셀 1" in capsys.readouterr().out


def test_long_decimals_fit_dicom_number_length():
    # DICOM 숫자 칸(DS)은 16글자까지. 1/3 같은 값도 표준 길이로 저장돼야 다른 뷰어에서 열린다
    ds = dataset_from_hu(np.zeros((4, 4)), case_id="C001", pixel_spacing_mm=(1 / 3, 0.68359375),
                         slice_thickness_mm=2 / 3, z_mm=-123.45678901234567, window={"center": 1 / 3, "width": 1500.123456789})
    saved = _ds(to_bytes(ds))
    for name in ("PixelSpacing", "ImagePositionPatient", "SliceLocation", "SliceThickness", "WindowCenter", "WindowWidth"):
        value = saved.data_element(name).value
        values = value if isinstance(value, (list, pydicom.multival.MultiValue)) else [value]
        assert all(len(str(v)) <= 16 for v in values), (name, values)
    s = read_dicom(to_bytes(ds))
    assert s.pixel_spacing_mm == pytest.approx((1 / 3, 0.68359375), rel=1e-9)
    assert s.z_mm == pytest.approx(-123.45678901234567, abs=1e-9)


def test_other_reader_sees_same_values(tmp_path):
    # 다른 프로그램(lungmask가 쓰는 SimpleITK)으로 열어도 같은 HU·간격·위치가 나와야 한다
    sitk = pytest.importorskip("SimpleITK")
    hu = phantom_hu(64, noise=30, seed=1)
    path = tmp_path / "a.dcm"
    path.write_bytes(make_slice_bytes(hu=hu, pixel_spacing_mm=(0.6, 0.7), z_mm=-50.5))

    image = sitk.ReadImage(str(path))

    assert np.array_equal(sitk.GetArrayFromImage(image)[0].astype(np.float32), read_dicom(path).hu)
    assert image.GetSpacing()[:2] == pytest.approx((0.7, 0.6))  # SimpleITK은 (열, 행) 순서
    assert image.GetOrigin()[2] == pytest.approx(-50.5)
