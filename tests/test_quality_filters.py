import json

import numpy as np
import pytest

from experiments.quality_filters import load_rois, measure

ROI = {"x": 0, "y": 0, "w": 4, "h": 4}


def write_rois(tmp_path, data):
    path = tmp_path / "rois.json"
    path.write_text(json.dumps(data), encoding="utf-8")
    return path


def test_load_rois_reads_each_image(tmp_path):
    path = write_rois(tmp_path, {"a.png": {"lesion": ROI, "background": {**ROI, "x": 4}}})
    rois = load_rois(path, ["a.png"])
    assert rois["a.png"]["lesion"] == ROI
    assert rois["a.png"]["background"]["x"] == 4


def test_load_rois_missing_image(tmp_path):
    path = write_rois(tmp_path, {"a.png": {"lesion": ROI, "background": ROI}})
    with pytest.raises(ValueError, match="b.png"):
        load_rois(path, ["a.png", "b.png"])


def test_load_rois_missing_key(tmp_path):
    path = write_rois(tmp_path, {"a.png": {"lesion": {"x": 0, "y": 0, "w": 4}, "background": ROI}})
    with pytest.raises(ValueError, match="x, y, w, h"):
        load_rois(path, ["a.png"])


def test_load_rois_rejects_non_integer(tmp_path):
    path = write_rois(tmp_path, {"a.png": {"lesion": {**ROI, "w": 4.5}, "background": ROI}})
    with pytest.raises(ValueError, match="정수"):
        load_rois(path, ["a.png"])


def test_load_rois_rejects_bool(tmp_path):
    path = write_rois(tmp_path, {"a.png": {"lesion": {**ROI, "x": True}, "background": ROI}})
    with pytest.raises(ValueError, match="정수"):
        load_rois(path, ["a.png"])


def make_images():
    rng = np.random.default_rng(0)
    full = np.zeros((20, 20), dtype=np.uint8)
    full[:, 10:] = 200
    low = np.clip(full.astype(int) + rng.integers(-20, 21, full.shape), 0, 255).astype(np.uint8)
    return low, full


def test_measure_unprocessed_keeps_noise_and_edge():
    low, full = make_images()
    flat = {"x": 0, "y": 0, "w": 8, "h": 8}
    roi = {"lesion": {"x": 12, "y": 0, "w": 8, "h": 8}, "background": {"x": 0, "y": 10, "w": 8, "h": 8}}
    _, noise, edge = measure([low], [full], [low], [flat], [roi])
    assert noise == pytest.approx(0.0)
    assert edge == pytest.approx(1.0)


def test_measure_perfect_result_removes_noise():
    low, full = make_images()
    flat = {"x": 0, "y": 0, "w": 8, "h": 8}
    roi = {"lesion": {"x": 12, "y": 0, "w": 8, "h": 8}, "background": {"x": 0, "y": 10, "w": 8, "h": 8}}
    p, noise, _ = measure([low], [full], [full], [flat], [roi])
    assert noise == pytest.approx(1.0)
    assert p == float("inf") or p > 40
