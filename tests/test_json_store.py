import json

import cv2
import numpy as np
import pytest

from modules.case_repository import register_case, register_slice
from modules.case_validator import CaseValidationError
from modules.json_store import load_json, save_json


def _png_bytes():
    ok, encoded = cv2.imencode(".png", np.full((64, 64), 128, dtype=np.uint8))
    assert ok
    return encoded.tobytes()


def test_missing_file_is_empty(tmp_path):
    assert load_json(tmp_path / "none.json") == {}


def test_save_then_load_keeps_korean(tmp_path):
    path = tmp_path / "sub" / "a.json"
    save_json(path, {"C001": {"title": "흉부"}})

    assert load_json(path) == {"C001": {"title": "흉부"}}
    assert "흉부" in path.read_text(encoding="utf-8")


def test_save_leaves_no_temp_files(tmp_path):
    save_json(tmp_path / "a.json", {"x": 1})
    save_json(tmp_path / "a.json", {"x": 2})

    assert [p.name for p in tmp_path.iterdir()] == ["a.json"]


def test_failed_save_keeps_old_file(tmp_path):
    path = tmp_path / "a.json"
    save_json(path, {"old": 1})

    with pytest.raises(TypeError):
        save_json(path, {"bad": object()})

    assert load_json(path) == {"old": 1}
    assert [p.name for p in tmp_path.iterdir()] == ["a.json"]


def test_corrupted_file_raises(tmp_path):
    path = tmp_path / "a.json"
    path.write_text('{"C001": {', encoding="utf-8")

    with pytest.raises(ValueError, match="손상"):
        load_json(path)


def test_register_does_not_wipe_corrupted_cases_file(tmp_path):
    # 손상된 파일을 빈 목록으로 읽고 덮어쓰면 기존 케이스가 모두 사라진다
    db_path = tmp_path / "cases_local.json"
    broken = '{"C001": {"case_id": "C001"'
    db_path.write_text(broken, encoding="utf-8")

    with pytest.raises(ValueError):
        register_case("C002", "새 케이스", "reg-1", local_db_path=db_path, data_dir=tmp_path)

    assert db_path.read_text(encoding="utf-8") == broken


@pytest.mark.parametrize("bad_id", ["../evil", "C001/../../x", "..", "C 001", ""])
def test_register_slice_rejects_path_like_case_id(tmp_path, bad_id):
    with pytest.raises(CaseValidationError):
        register_slice(bad_id, 1, "001.png", _png_bytes(), "reg-1", data_dir=tmp_path)

    assert not (tmp_path / "low_dose_images").exists()
    assert not (tmp_path / "images_local.json").exists()


def test_register_slice_still_saves_valid_case(tmp_path):
    doc = register_slice("C001", 2, "002.png", _png_bytes(), "reg-1", data_dir=tmp_path)

    assert doc["file_path"] == "low_dose_images/C001/002.png"
    assert (tmp_path / "low_dose_images" / "C001" / "002.png").exists()
    assert "C001_002" in json.loads((tmp_path / "images_local.json").read_text(encoding="utf-8"))
