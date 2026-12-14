import pytest

from algorithms.recommend import generate_candidates
from modules.recommend_handoff import apply_filter_handoff, apply_slice_handoff, handoff_from_candidate


def candidate(name):
    return next(c for c in generate_candidates() if c["filter"] == name)


def test_every_recommend_candidate_maps_to_viewer_settings():
    for c in generate_candidates(median_ksizes=(3, 9), gaussian_ksizes=(5,), bilateral_d=15):
        handoff = handoff_from_candidate(c)
        assert handoff["filter"] == c["filter"]
        assert all(handoff["params"][k] == c[k] for k in handoff["params"])


def test_filter_handoff_sets_viewer_widget_keys():
    state = {}
    text = apply_filter_handoff(state, handoff_from_candidate(candidate("bilateral")))
    assert state["viewer_filter"] == "bilateral"
    assert (state["bilateral_d"], state["bilateral_sigma_color"], state["bilateral_sigma_space"]) == (9, 75, 75)
    assert "주변 범위 9" in text

    state = {}
    apply_filter_handoff(state, handoff_from_candidate({"filter": "gaussian", "ksize": 3}))
    assert state == {"viewer_filter": "gaussian", "gaussian_ksize": 3}


def test_slice_handoff_only_for_same_case():
    handoff = handoff_from_candidate({"filter": "median", "ksize": 3}, "C002-DCM", 40)
    state = {"plane_C002-DCM": "sagittal"}
    assert apply_slice_handoff(state, handoff, "C002-DCM", 78)
    assert state == {"plane_C002-DCM": "axial", "slice_C002-DCM": 40}

    state = {}
    assert not apply_slice_handoff(state, handoff, "C004", 78)  # 다른 케이스가 열리면 슬라이스는 그대로
    assert state == {}
    assert not apply_slice_handoff(state, handoff_from_candidate({"filter": "median", "ksize": 3}), "C002-DCM", 78)
    assert apply_slice_handoff(state, handoff, "C002-DCM", 10) and state["slice_C002-DCM"] == 10  # 범위 안으로


def test_handoff_rejects_unknown_filter_or_out_of_range():
    with pytest.raises(ValueError):
        handoff_from_candidate({"filter": "sharpen"})
    with pytest.raises(ValueError):
        handoff_from_candidate({"filter": "median", "ksize": 99})
