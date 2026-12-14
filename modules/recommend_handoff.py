"""필터 추천 결과를 영상 판독 화면으로 넘기는 로직. 추천 화면이 담고, 판독 화면이 위젯을 그리기 전에 꺼내 쓴다."""
from collections.abc import MutableMapping

from algorithms.registry import ALGORITHMS

HANDOFF_KEY = "recommended_filter"


def handoff_from_candidate(candidate: dict, case_id: str | None = None, position: int | None = None) -> dict:
    """추천 후보(generate_candidates의 한 항목)를 판독 화면에 넘길 값으로 바꾼다.

    판독 화면 필터 설정과 이름이 같은 값만 고른다. case_id·position은 등록 케이스로 추천했을 때만 준다.
    """
    key = candidate.get("filter")
    if key not in ALGORITHMS:
        raise ValueError(f"판독 화면에 없는 필터입니다: {key}")
    params = {}
    for name, spec in ALGORITHMS[key]["params"].items():
        if name not in candidate:
            continue
        value = int(candidate[name])
        if not spec["min"] <= value <= spec["max"]:
            raise ValueError(f"{spec.get('label', name)} 값 {value}이(가) 판독 화면 범위를 벗어났습니다.")
        params[name] = value
    return {"filter": key, "params": params, "case_id": case_id, "position": position}


def apply_filter_handoff(state: MutableMapping, handoff: dict) -> str:
    """넘겨받은 필터와 세부 설정을 판독 화면 위젯 key에 넣는다. 화면에 보여줄 설명 글자를 돌려준다."""
    key = handoff["filter"]
    state["viewer_filter"] = key
    for name, value in handoff["params"].items():
        state[f"{key}_{name}"] = value
    label = ALGORITHMS[key]["label"].split(" (")[0]
    specs = ALGORITHMS[key]["params"]
    detail = ", ".join(f"{specs[name].get('label', name)} {value}" for name, value in handoff["params"].items())
    return f"{label} · {detail}" if detail else label


def apply_slice_handoff(state: MutableMapping, handoff: dict, case_id: str, n_slices: int) -> bool:
    """추천한 케이스를 열었으면 그 슬라이스를 횡단면으로 연다. 적용했으면 True."""
    position = handoff.get("position")
    if handoff.get("case_id") != case_id or position is None or n_slices < 1:
        return False
    state[f"plane_{case_id}"] = "axial"
    state[f"slice_{case_id}"] = min(max(int(position), 1), n_slices)
    return True
