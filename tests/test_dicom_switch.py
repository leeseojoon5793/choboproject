"""DICOM 전환: 실험 스크립트·3D 마스크·실험용 짝 만들기."""
import io

import numpy as np
import pydicom
import pytest

from algorithms.registry import run_algorithm
from modules.dicom_fake import make_slice_bytes, phantom_hu
from modules.dicom_io import read_dicom
from modules.metrics import psnr
from scripts.prepare_ct_series import dicom_to_windowed_png


def _pair_folder(tmp_path, n=2):
    folder = tmp_path / "pairs"
    folder.mkdir()
    for i in range(1, n + 1):
        full = phantom_hu(64, z=i / 10, seed=i)
        low = full + np.random.default_rng(i).normal(0, 80, full.shape)
        (folder / f"C900_full_slice_{i:03d}.dcm").write_bytes(make_slice_bytes(hu=full, instance_number=i))
        (folder / f"C900_low_slice_{i:03d}.dcm").write_bytes(make_slice_bytes(hu=low, instance_number=i))
    return folder


def test_experiment_numbers_match_old_png_pipeline(tmp_path):
    # 같은 DICOM에서 예전처럼 PNG로 바꿔 잰 PSNR과 지금 DICOM에서 바로 잰 PSNR이 똑같아야 한다
    from experiments.psnr_filters import find_pairs, load

    pairs = find_pairs(_pair_folder(tmp_path))
    assert len(pairs) == 2

    def old_load(path):
        return np.array(dicom_to_windowed_png(pydicom.dcmread(path)))

    for low_path, full_path in pairs:
        for key, params in (("median", {"ksize": 3}), ("gaussian", {"ksize": 5})):
            new = psnr(load(full_path), run_algorithm(key, load(low_path), params))
            old = psnr(old_load(full_path), run_algorithm(key, old_load(low_path), params))
            assert new == old


def test_psnr_experiment_runs_on_dicom(tmp_path, capsys):
    from experiments.psnr_filters import main

    main(_pair_folder(tmp_path))
    out = capsys.readouterr().out
    assert "영상 짝 2개" in out and "처리 안 함" in out


def test_lung_seg_experiment_reference_uses_raw_hu(tmp_path, monkeypatch, capsys):
    import experiments.lung_seg_filters as exp

    seen = []

    def fake_hu(hu):
        seen.append(float(hu.max()))
        return (hu > -500).astype(np.uint8)

    monkeypatch.setattr(exp, "segment_lungs_hu", fake_hu)
    monkeypatch.setattr(
        exp,
        "window_to_hu",
        lambda img: img.astype(np.float32),
    )
    monkeypatch.setattr(exp, "save_difference_image", lambda *a, **k: None)

    exp.main(_pair_folder(tmp_path))

    # 척추(700 HU)는 폐 창(최대 150 HU)이면 잘리는 값.
    # 기준 마스크에는 그대로 들어갔다.
    assert seen and max(seen) >= 700

def test_build_mask_from_dicom_series(tmp_path, monkeypatch):
    from modules.case_repository import register_case_series
    from modules.dicom_fake import make_series_bytes
    from scripts.build_lung_mask import build_mask

    monkeypatch.setattr("modules.paths.get_data_dir", lambda: tmp_path)
    monkeypatch.setattr("modules.case_repository.get_base_data_dir", lambda: tmp_path)
    monkeypatch.setattr("modules.slice_repository.get_base_data_dir", lambda: tmp_path)
    files = [(f"{i}.dcm", b) for i, b in enumerate(make_series_bytes(4, size=64, shuffle=True), 1)]
    register_case_series("C020", "마스크", "reg-1", files)

    seen = {}

    def fake_segment(volume):
        seen["dtype"], seen["shape"] = volume.dtype, volume.shape
        seen["first_z_lung"] = int((volume[0] == -850).sum())
        return (volume < -500).astype(np.uint8)

    result = build_mask("C020", segment=fake_segment)

    assert seen["dtype"] == np.float32 and seen["shape"] == (4, 64, 64)  # 창 적용 전 HU
    assert result["slices"] == 4 and (tmp_path / "lung_masks" / "C020.npy").exists()
    with pytest.raises(FileExistsError):
        build_mask("C020", segment=fake_segment)
    assert build_mask("C020", force=True, segment=fake_segment)["shape"] == [4, 64, 64]
    with pytest.raises(ValueError, match="슬라이스가 없습니다"):
        build_mask("NONE", segment=fake_segment)


def test_prepare_dicom_pairs(tmp_path):
    from scripts.prepare_dicom_pairs import main

    low_dir, full_dir = tmp_path / "low", tmp_path / "full"
    for folder in (low_dir, full_dir):
        folder.mkdir()
        for n in (10, 20, 30):
            ds = pydicom.dcmread(io.BytesIO(make_slice_bytes(size=16, instance_number=n)))
            ds.PatientName = "Real^Name"
            (folder / f"IM{n}.dcm").write_bytes(ds_bytes(ds))
    out = tmp_path / "out"

    assert main(["--low-dir", str(low_dir), "--full-dir", str(full_dir), "--out", str(out),
                 "--case", "C002", "--instances", "30", "10"]) == 0

    names = sorted(p.name for p in out.iterdir())
    assert names == ["C002_full_slice_001.dcm", "C002_full_slice_002.dcm",
                     "C002_low_slice_001.dcm", "C002_low_slice_002.dcm"]
    first = read_dicom(out / "C002_low_slice_001.dcm")
    assert first.instance_number == 30 and str(first.dataset.PatientName) == "C002"
    with pytest.raises(SystemExit):
        main(["--low-dir", str(low_dir), "--full-dir", str(full_dir), "--out", str(out),
              "--case", "C002", "--instances", "99"])


def ds_bytes(ds):
    from modules.dicom_io import to_bytes

    return to_bytes(ds)


def test_laa_experiment_filters_bring_low_dose_closer(tmp_path, capsys):
    # 잡음 때문에 부풀려진 저선량 LAA-950이 필터로 일반 선량 쪽으로 돌아오는지
    from experiments.laa_filters import evaluate, main
    from experiments.psnr_filters import find_pairs

    folder = tmp_path / "laa"
    folder.mkdir()
    rng = np.random.default_rng(0)
    full = phantom_hu(96)
    full[full == -850] = -900  # 폐를 -950 근처에 두어 잡음 영향이 드러나게
    for i in (1, 2):
        low = full + rng.normal(0, 70, full.shape)
        (folder / f"C900_full_slice_{i:03d}.dcm").write_bytes(make_slice_bytes(hu=full, instance_number=i))
        (folder / f"C900_low_slice_{i:03d}.dcm").write_bytes(make_slice_bytes(hu=low, instance_number=i))

    def fake_segment(hu):
        return np.where(np.isclose(hu, -900), 1, 0).astype(np.uint8)

    rows = {r["name"]: r for r in evaluate(find_pairs(folder), segment=fake_segment)}
    assert rows["일반 선량 (기준)"]["laa"] == 0
    raw = rows["처리 안 함 (저선량 그대로)"]
    assert raw["laa"] > 10  # 잡음이 LAA를 부풀림
    best = min(r["diff"] for name, r in rows.items() if name not in ("일반 선량 (기준)", "처리 안 함 (저선량 그대로)"))
    assert best < raw["diff"] / 2  # 필터가 기준에 훨씬 가깝게
    best_hu = min(r["diff_hu"] for name, r in rows.items() if name not in ("일반 선량 (기준)", "처리 안 함 (저선량 그대로)"))
    assert best_hu < raw["diff_hu"] / 2  # HU에서 처리해도 마찬가지
    assert raw["laa"] == raw["laa_hu"]  # 처리 안 함은 두 방식이 같다
    main(folder, segment=fake_segment)
    assert "기준과 차이" in capsys.readouterr().out
