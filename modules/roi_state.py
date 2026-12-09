"""판독 화면에서 ROI 지정 여부와 케이스·단면별 상태를 관리한다."""

ROI_STATE_PREFIX = "viewer_roi_set_"
ROI_CONTEXT_KEY = "viewer_roi_context"


def roi_state_key(case_id: str, plane: str) -> str:
    """케이스와 단면에 대응하는 ROI 상태 키를 만든다."""
    return f"{ROI_STATE_PREFIX}{case_id}_{plane}"


def is_roi_set(state, case_id: str, plane: str) -> bool:
    """현재 케이스·단면에 ROI가 지정되어 있는지 확인한다."""
    return bool(state.get(roi_state_key(case_id, plane), False))


def mark_roi_set(state, case_id: str, plane: str) -> None:
    """현재 케이스·단면의 ROI를 지정된 상태로 바꾼다."""
    state[roi_state_key(case_id, plane)] = True


def clear_roi(state, case_id: str, plane: str, roi_keys=("x", "y", "w", "h")) -> None:
    """현재 케이스·단면의 ROI 지정 상태와 좌표를 초기화한다."""
    state[roi_state_key(case_id, plane)] = False

    for key in roi_keys:
        state.pop(f"roi_{key}", None)

    state.pop("roi_box_used", None)


def initialize_roi_state(
    state,
    case_id: str,
    plane: str,
    roi_keys=("x", "y", "w", "h"),
) -> bool:
    """케이스나 단면이 바뀌거나 ROI 좌표가 사라지면 ROI를 해제한다."""
    context = (case_id, plane)

    if state.get(ROI_CONTEXT_KEY) == context:
        if is_roi_set(state, case_id, plane) and any(
            f"roi_{key}" not in state for key in roi_keys
        ):
            clear_roi(state, case_id, plane, roi_keys)
        return False

    state[ROI_CONTEXT_KEY] = context
    clear_roi(state, case_id, plane, roi_keys)
    return True