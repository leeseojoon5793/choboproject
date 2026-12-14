import pytest

import modules.case_repository as repo
from modules.case_repository import register_case_series
from modules.case_validator import CaseValidationError
from modules.json_store import load_json
from modules.dicom_fake import make_slice_bytes


SERIES_UID = "1.2.826.0.1.3680043.8.498.1"


def _png(value=128):
    # 한 시리즈의 value번째 슬라이스 (위치 value mm)
    return make_slice_bytes(size=64, z_mm=float(value), instance_number=value, series_uid=SERIES_UID)


def _files(n):
    return [(f"{i:03d}.dcm", _png(i)) for i in range(1, n + 1)]


def _register(tmp_path, files, **kwargs):
    return register_case_series("C010", "시리즈", "reg-1", files, data_dir=tmp_path, **kwargs)


def _fail_on_slice(monkeypatch, failing_index):
    original = repo.register_slice

    def flaky(case_id, slice_index, *args, **kwargs):
        if slice_index == failing_index:
            raise RuntimeError("디스크 오류")
        return original(case_id, slice_index, *args, **kwargs)

    monkeypatch.setattr(repo, "register_slice", flaky)


def test_saves_case_and_all_slices(tmp_path):
    case = _register(tmp_path, _files(3))

    assert case["total_slices"] == 3
    images = load_json(tmp_path / "images_local.json")
    assert sorted(images) == ["C010_001", "C010_002", "C010_003"]
    assert sorted(p.name for p in (tmp_path / "low_dose_images" / "C010").iterdir()) == [
        "001.dcm", "002.dcm", "003.dcm",
    ]


def test_failure_midway_rolls_back_everything(tmp_path, monkeypatch):
    _fail_on_slice(monkeypatch, 3)

    with pytest.raises(RuntimeError, match="디스크 오류"):
        _register(tmp_path, _files(4))

    assert load_json(tmp_path / "cases_local.json") == {}
    assert load_json(tmp_path / "images_local.json") == {}
    assert list((tmp_path / "low_dose_images" / "C010").iterdir()) == []


def test_same_id_can_be_registered_after_failure(tmp_path, monkeypatch):
    _fail_on_slice(monkeypatch, 2)
    with pytest.raises(RuntimeError):
        _register(tmp_path, _files(2))
    monkeypatch.undo()

    assert _register(tmp_path, _files(2))["case_id"] == "C010"


def test_rollback_keeps_other_cases(tmp_path, monkeypatch):
    register_case_series("C001", "기존", "reg-1", _files(1), data_dir=tmp_path)
    _fail_on_slice(monkeypatch, 2)

    with pytest.raises(RuntimeError):
        _register(tmp_path, _files(2))

    assert list(load_json(tmp_path / "cases_local.json")) == ["C001"]
    assert list(load_json(tmp_path / "images_local.json")) == ["C001_001"]


def test_invalid_file_saves_nothing(tmp_path):
    files = _files(2) + [("003.dcm", b"not an image")]

    with pytest.raises(CaseValidationError):
        _register(tmp_path, files)

    assert not (tmp_path / "cases_local.json").exists()
    assert not (tmp_path / "low_dose_images").exists()


def test_empty_file_list_is_rejected(tmp_path):
    with pytest.raises(CaseValidationError):
        _register(tmp_path, [])


class FakeFirestore:
    """collection/document의 get·set·delete만 흉내 내고, n번째 images.set에서 실패한다."""

    def __init__(self, fail_on_image_set=None):
        self.data = {"cases": {}, "images": {}}
        self.fail_on_image_set = fail_on_image_set
        self.image_sets = 0

    def collection(self, name):
        return _Collection(self, name)


class _Collection:
    def __init__(self, db, name):
        self.db, self.name = db, name

    def document(self, doc_id):
        return _Doc(self.db, self.name, doc_id)


class _Doc:
    def __init__(self, db, collection, doc_id):
        self.db, self.collection, self.doc_id = db, collection, doc_id

    def get(self):
        exists = self.doc_id in self.db.data[self.collection]
        return type("Snap", (), {"exists": exists})()

    def set(self, value):
        if self.collection == "images":
            self.db.image_sets += 1
            if self.db.image_sets == self.db.fail_on_image_set:
                raise RuntimeError("Firestore 연결 실패")
        self.db.data[self.collection][self.doc_id] = value

    def delete(self):
        self.db.data[self.collection].pop(self.doc_id, None)


def test_firestore_failure_midway_rolls_back(tmp_path):
    db = FakeFirestore(fail_on_image_set=3)

    with pytest.raises(RuntimeError, match="Firestore"):
        _register(tmp_path, _files(3), firestore_client=db)

    assert db.data == {"cases": {}, "images": {}}
    assert list((tmp_path / "low_dose_images" / "C010").iterdir()) == []


# ---------- DICOM 시리즈 ----------

def test_slices_numbered_by_position_not_file_name(tmp_path):
    files = [("a.dcm", _png(3)), ("b.dcm", _png(1)), ("c.dcm", _png(2))]
    _register(tmp_path, files)
    images = load_json(tmp_path / "images_local.json")
    assert [images[f"C010_{i:03d}"]["z_position"] for i in (1, 2, 3)] == [3.0, 2.0, 1.0]  # 머리 쪽(z 큰 쪽)이 1번


def test_scan_info_read_from_dicom(tmp_path):
    case = _register(tmp_path, _files(3))
    assert case["manufacturer"] == "SIEMENS" and case["model"] == "Somatom Definition Flash"
    assert case["body_part"] == "CHEST" and case["slice_thickness_mm"] == 1.0
    assert case["pixel_spacing_mm"] == [0.7, 0.7] and case["slice_spacing_mm"] == 1.0
    assert case["window_setting"] == {"center": -600.0, "width": 1500.0}


def test_uneven_or_single_series_has_no_spacing(tmp_path):
    # 띄엄띄엄 뽑은 슬라이스는 관상·시상면을 만들면 안 된다
    case = register_case_series("C011", "띄엄", "reg-1", [("1.dcm", _png(1)), ("2.dcm", _png(2)), ("9.dcm", _png(9))],
                                data_dir=tmp_path)
    assert case["pixel_spacing_mm"] is None and case["slice_spacing_mm"] is None
    one = register_case_series("C012", "한 장", "reg-1", _files(1), data_dir=tmp_path)
    assert one["slice_spacing_mm"] is None


def test_mixed_series_and_duplicates_rejected(tmp_path):
    from modules.dicom_fake import make_slice_bytes

    other = make_slice_bytes(size=64, z_mm=5.0, series_uid="1.2.3.4")
    with pytest.raises(CaseValidationError, match="다른 시리즈"):
        _register(tmp_path, _files(2) + [("x.dcm", other)])
    same = _png(1)
    with pytest.raises(CaseValidationError, match="두 번"):
        _register(tmp_path, [("a.dcm", same), ("b.dcm", same)])
    with pytest.raises(CaseValidationError, match="같은 위치"):
        _register(tmp_path, [("a.dcm", _png(1)), ("b.dcm", _png(1))])
    assert load_json(tmp_path / "cases_local.json") == {}


def test_saved_files_are_anonymized(tmp_path):
    import io

    import pydicom

    from modules.dicom_io import to_bytes

    ds = pydicom.dcmread(io.BytesIO(_png(1)))
    ds.PatientName = "Hong^Gildong"
    ds.PatientBirthDate = "19800101"
    ds.InstitutionName = "Some Hospital"
    _register(tmp_path, [("1.dcm", to_bytes(ds))])

    saved = pydicom.dcmread(tmp_path / "low_dose_images" / "C010" / "001.dcm")
    assert str(saved.PatientName) == "C010" and saved.PatientID == "C010"
    assert "PatientBirthDate" not in saved and "InstitutionName" not in saved


def test_missing_thickness_is_not_invented(tmp_path):
    import pydicom, io
    ds = pydicom.dcmread(io.BytesIO(_png(1)))
    del ds.SliceThickness
    buf = io.BytesIO(); ds.save_as(buf, enforce_file_format=True)
    case = _register(tmp_path, [("a.dcm", buf.getvalue())])
    assert case["slice_thickness_mm"] is None
