from datetime import datetime, timezone

import numpy as np
import pytest
import pydicom

from modules.dicom_fake import make_slice_bytes
from modules.dicom_io import apply_window, read_dicom

from modules.result_image import make_result_path, save_processed_result, save_result_image


def test_result_path_format():
    now = datetime(2026, 11, 27, 11, 30, 5, tzinfo=timezone.utc)
    path = make_result_path("C001", "C001_003", "median", now=now, token="ab12cd34")
    assert path == "results/C001/C001_003_median_20261127T113005Z_ab12cd34.dcm"


def test_same_second_paths_differ():
    now = datetime(2026, 11, 27, 11, 30, 5, tzinfo=timezone.utc)
    paths = {make_result_path("C001", "C001_003", "median", now=now) for _ in range(50)}
    assert len(paths) == 50


def test_existing_file_never_overwritten(tmp_path, monkeypatch):
    monkeypatch.setattr("modules.paths.get_data_dir", lambda: tmp_path)
    save_result_image(np.zeros((4, 4), np.uint8), "results/C001/a.dcm")

    with pytest.raises(FileExistsError):
        save_result_image(np.full((4, 4), 255, np.uint8), "results/C001/a.dcm")

    assert apply_window(read_dicom(tmp_path / "results/C001/a.dcm").hu).max() == 0


def test_failed_second_save_keeps_first_result(tmp_path, monkeypatch):
    # 같은 초에 두 번 저장하고 두 번째 이력 기록이 실패해도, 첫 번째 결과 영상은 남아야 한다
    monkeypatch.setattr("modules.paths.get_data_dir", lambda: tmp_path)
    fixed = datetime(2026, 11, 27, 11, 30, 5, tzinfo=timezone.utc)
    import modules.result_image as ri
    real = ri.make_result_path
    monkeypatch.setattr(ri, "make_result_path", lambda *a, **k: real(*a, now=fixed, **k))

    first = save_processed_result(**save_args(tmp_path))
    with pytest.raises(RuntimeError):
        save_processed_result(**save_args(tmp_path, firestore_client=BrokenFirestore()))

    assert (tmp_path / first["result_path"]).exists()
    assert saved_results(tmp_path) == [tmp_path / first["result_path"]]


def test_saved_image_has_same_pixels(tmp_path, monkeypatch):
    monkeypatch.setattr("modules.paths.get_data_dir", lambda: tmp_path)
    img = np.arange(0, 256, 16, dtype=np.uint8).reshape(4, 4)

    save_result_image(img, "results/C001/a.dcm", {"case_id": "C001", "window_setting": {"center": 40, "width": 400}})

    saved = read_dicom(tmp_path / "results/C001/a.dcm")
    # HU를 정수로 저장해서 같은 창으로 다시 바꾸면 최대 1단계 차이
    assert np.abs(apply_window(saved.hu, 40, 400).astype(int) - img.astype(int)).max() <= 1
    assert saved.window == {"center": 40.0, "width": 400.0}
    assert list(saved.dataset.ImageType)[:2] == ["DERIVED", "SECONDARY"]


def test_bad_path_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr("modules.paths.get_data_dir", lambda: tmp_path)
    with pytest.raises(ValueError):
        save_result_image(np.zeros((2, 2), np.uint8), "../outside.dcm")


CASE = {"case_id": "C001", "created_by": "reg-1", "assignee": "rev-1", "status": "in_review"}


def save_args(tmp_path, **kwargs):
    args = dict(
        role="reviewer", uid="rev-1", case=CASE, image_id="C001_001",
        algorithm="median", algorithm_version="1.0", params={"ksize": 3},
        roi={"x": 0, "y": 0, "w": 2, "h": 2}, img=np.zeros((4, 4), np.uint8),
        metrics={"after": {"std": 1.0}}, local_db_path=tmp_path / "logs.json",
    )
    args.update(kwargs)
    return args


def saved_results(tmp_path):
    return list(tmp_path.rglob("*.dcm"))


def test_save_processed_result_keeps_image_and_log(tmp_path, monkeypatch):
    monkeypatch.setattr("modules.paths.get_data_dir", lambda: tmp_path)

    log = save_processed_result(**save_args(tmp_path))

    assert (tmp_path / log["result_path"]).exists()
    assert (tmp_path / "logs.json").exists()


def test_no_permission_leaves_no_image(tmp_path, monkeypatch):
    monkeypatch.setattr("modules.paths.get_data_dir", lambda: tmp_path)

    with pytest.raises(PermissionError):
        save_processed_result(**save_args(tmp_path, uid="rev-2"))  # 담당이 아닌 reviewer

    assert saved_results(tmp_path) == []


class BrokenFirestore:
    """저장할 때 네트워크 오류 같은 예외를 내는 가짜 Firestore."""

    def collection(self, name):
        return self

    def document(self, doc_id):
        return self

    def set(self, value):
        raise RuntimeError("연결 실패")


def test_other_error_also_removes_image(tmp_path, monkeypatch):
    monkeypatch.setattr("modules.paths.get_data_dir", lambda: tmp_path)

    with pytest.raises(RuntimeError):
        save_processed_result(**save_args(tmp_path, firestore_client=BrokenFirestore()))

    assert saved_results(tmp_path) == []


def test_result_follows_source_slice(tmp_path, monkeypatch):
    monkeypatch.setattr("modules.paths.get_data_dir", lambda: tmp_path)
    src = tmp_path / "low_dose_images/C001/001.dcm"
    src.parent.mkdir(parents=True)
    src.write_bytes(make_slice_bytes(size=16, z_mm=-42.5, instance_number=7, pixel_spacing_mm=(0.6, 0.7)))

    log = save_processed_result(**save_args(tmp_path, img=np.zeros((16, 16), np.uint8),
                                            source_file="low_dose_images/C001/001.dcm"))

    out = read_dicom(tmp_path / log["result_path"])
    original = pydicom.dcmread(src)
    assert out.z_mm == -42.5 and out.instance_number == 7 and out.pixel_spacing_mm == (0.6, 0.7)
    assert out.dataset.StudyInstanceUID == original.StudyInstanceUID  # 같은 검사로 묶임
    assert out.dataset.SeriesInstanceUID != original.SeriesInstanceUID  # 결과는 새 시리즈
    assert out.dataset.SeriesDescription == "median 1.0"
    assert str(out.dataset.PatientName) == "C001"


def test_missing_source_still_saves(tmp_path, monkeypatch):
    monkeypatch.setattr("modules.paths.get_data_dir", lambda: tmp_path)
    log = save_processed_result(**save_args(tmp_path, source_file="low_dose_images/none.dcm"))
    assert (tmp_path / log["result_path"]).exists()


def test_non_uint8_result_rejected(tmp_path, monkeypatch):
    monkeypatch.setattr("modules.paths.get_data_dir", lambda: tmp_path)
    with pytest.raises(ValueError, match="8비트"):
        save_result_image(np.zeros((4, 4), np.float32), "results/C001/b.dcm")


def test_hu_result_saved_exactly(tmp_path, monkeypatch):
    monkeypatch.setattr("modules.paths.get_data_dir", lambda: tmp_path)
    hu = np.array([[-1200.4, -600.0], [40.0, 1500.6]], dtype=np.float32)  # 창 밖 값 포함
    log = save_processed_result(**save_args(tmp_path, img=apply_window(hu), result_hu=hu))
    saved = read_dicom(tmp_path / log["result_path"])
    assert saved.hu.tolist() == [[-1200, -600], [40, 1501]]  # 정수 HU 그대로 (창에 잘리지 않음)
    assert saved.dataset.SeriesDescription == "median 1.0 HU"
    with pytest.raises(ValueError, match="크기"):
        save_result_image(np.zeros((2, 2), np.uint8), "results/C001/z.dcm", hu=np.zeros((3, 3)))
