import pytest

from modules.roi_state import (
    clear_roi,
    initialize_roi_state,
    is_roi_set,
    mark_roi_set,
    roi_state_key,
)


@pytest.fixture
def state():
    return {}


def test_roi_initially_not_set(state):
    assert not is_roi_set(state, "C002", "axial")


def test_mark_roi_set(state):
    mark_roi_set(state, "C002", "axial")

    assert is_roi_set(state, "C002", "axial")


def test_roi_states_are_separated_by_case_and_plane(state):
    mark_roi_set(state, "C002", "axial")

    assert is_roi_set(state, "C002", "axial")
    assert not is_roi_set(state, "C002", "coronal")
    assert not is_roi_set(state, "C003", "axial")


def test_initialize_first_context(state):
    changed = initialize_roi_state(state, "C002", "axial")

    assert changed
    assert not is_roi_set(state, "C002", "axial")


def test_initialize_same_context_keeps_roi(state):
    initialize_roi_state(state, "C002", "axial")

    state.update({
        "roi_x": 100,
        "roi_y": 120,
        "roi_w": 64,
        "roi_h": 64,
    })
    mark_roi_set(state, "C002", "axial")

    changed = initialize_roi_state(state, "C002", "axial")

    assert not changed
    assert is_roi_set(state, "C002", "axial")
    assert all(
        key in state for key in ("roi_x", "roi_y", "roi_w", "roi_h")
    )


def test_initialize_same_context_clears_roi_when_coordinates_missing(state):
    initialize_roi_state(state, "C002", "axial")

    state.update({
        "roi_x": 100,
        "roi_y": 120,
        "roi_w": 64,
        "roi_h": 64,
    })
    mark_roi_set(state, "C002", "axial")

    # 정상적으로 좌표가 있으면 ROI 지정 상태를 유지한다.
    initialize_roi_state(state, "C002", "axial")
    assert is_roi_set(state, "C002", "axial")

    # Streamlit 페이지 이동으로 좌표 키가 사라진 상황을 재현한다.
    state.pop("roi_x")

    initialize_roi_state(state, "C002", "axial")

    assert not is_roi_set(state, "C002", "axial")
    assert not any(
        key in state for key in ("roi_x", "roi_y", "roi_w", "roi_h")
    )


def test_case_change_resets_roi(state):
    initialize_roi_state(state, "C002", "axial")
    mark_roi_set(state, "C002", "axial")

    changed = initialize_roi_state(state, "C003", "axial")

    assert changed
    assert not is_roi_set(state, "C003", "axial")


def test_plane_change_resets_roi(state):
    initialize_roi_state(state, "C002", "axial")
    mark_roi_set(state, "C002", "axial")

    changed = initialize_roi_state(state, "C002", "coronal")

    assert changed
    assert not is_roi_set(state, "C002", "coronal")


def test_clear_roi_resets_state_and_coordinates(state):
    initialize_roi_state(state, "C002", "axial")
    mark_roi_set(state, "C002", "axial")

    state.update({
        "roi_x": 10,
        "roi_y": 20,
        "roi_w": 30,
        "roi_h": 30,
        "roi_box_used": {"x": 10},
    })

    clear_roi(state, "C002", "axial")

    assert not is_roi_set(state, "C002", "axial")
    assert not any(
        key in state for key in ("roi_x", "roi_y", "roi_w", "roi_h")
    )
    assert "roi_box_used" not in state


def test_roi_state_key():
    assert roi_state_key("C002", "axial") == "viewer_roi_set_C002_axial"