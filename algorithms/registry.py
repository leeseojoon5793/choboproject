"""알고리즘 실행 틀.

화면은 이 목록(ALGORITHMS)을 읽어서 알고리즘 선택 상자와 파라미터 입력칸을 만든다.
새 알고리즘을 붙이려면 함수를 만든 뒤 아래 ALGORITHMS에 한 칸만 추가하면 된다.

파라미터 정보
- 숫자: {"label", "min", "max", "step", "default"}
  - 네 값이 모두 int면 정수 슬라이더, 하나라도 float면 실수 슬라이더
  - 홀수만 받는 커널은 min을 홀수로, step을 2로 두면 슬라이더에서 홀수만 나온다
- 참/거짓: {"label", "default": True 또는 False} → 화면에서는 체크박스
"quality_metrics": False인 알고리즘(이진화 등)은 결과가 0/255뿐이라 ROI 통계·화질 지표를 보여 주지 않는다.
"""
import numpy as np

from algorithms.filters import bilateral_filter, gaussian_filter, median_filter
from algorithms.otsu import otsu

ALGORITHMS = {
    "median": {
        "label": "Median 필터 (노이즈 제거)",
        "func": median_filter,
        "version": "1.0",
        "params": {
            "ksize": {"label": "필터 크기", "min": 3, "max": 15, "step": 2, "default": 3},
        },
    },
    "bilateral": {
        "label": "Bilateral 필터 (노이즈 제거, 경계 보존)",
        "func": bilateral_filter,
        "version": "1.0",
        "params": {
            "d": {"label": "주변 범위", "min": 1, "max": 15, "step": 1, "default": 9},
            "sigma_color": {"label": "밝기 차이 허용", "min": 1, "max": 150, "step": 1, "default": 75},
            "sigma_space": {"label": "거리 반영 정도", "min": 1, "max": 150, "step": 1, "default": 75},
        },
    },
    "gaussian": {
        "label": "Gaussian 필터 (비교 기준)",
        "func": gaussian_filter,
        "version": "1.0",
        "params": {
            "ksize": {"label": "필터 크기", "min": 3, "max": 15, "step": 2, "default": 5},
        },
    },
    "otsu": {
        "label": "Otsu 이진화 (자동 임계값)",
        "func": otsu,
        "version": "1.0",
        "quality_metrics": False,
        "params": {
            "invert": {"label": "흑백 뒤집기", "default": False},
        },
    },
    # 다른 팀원 알고리즘은 여기에 같은 모양으로 추가
}


def _get(key: str) -> dict:
    if key not in ALGORITHMS:
        raise ValueError(f"등록되지 않은 알고리즘입니다: {key}")
    return ALGORITHMS[key]


def default_params(key: str) -> dict:
    """알고리즘의 파라미터 기본값을 {이름: 기본값} 딕셔너리로 돌려준다."""
    result = {}
    for name, spec in _get(key)["params"].items():
        result[name] = spec["default"]
    return result


def uses_quality_metrics(key: str) -> bool:
    """결과 영상에 ROI 통계·화질 지표를 적용할 수 있는 알고리즘인지 돌려준다."""
    return _get(key).get("quality_metrics", True)


def run_algorithm(key: str, img: np.ndarray, params: dict | None = None) -> np.ndarray:
    """알고리즘을 찾아서 파라미터를 검사한 뒤 실행한다. 빠진 파라미터는 기본값으로 채운다."""
    return _get(key)["func"](img, **checked_params(key, params))


def checked_params(key: str, params: dict | None = None) -> dict:
    """파라미터를 검사하고 빠진 값을 기본값으로 채운 dict. 문제가 있으면 ValueError."""
    algo = _get(key)
    specs = algo["params"]
    if params is None:
        params = {}
    if not isinstance(params, dict):
        raise ValueError("params는 {이름: 값} 형태의 딕셔너리여야 합니다.")

    unknown = set(params) - set(specs)
    if unknown:
        raise ValueError(f"{algo['label']}에 없는 파라미터입니다: {', '.join(sorted(unknown))}")

    merged = default_params(key)
    merged.update(params)
    for name, value in merged.items():
        spec = specs[name]
        if isinstance(spec["default"], bool):
            # 참/거짓 파라미터는 True/False만 받는다 (1, "yes" 같은 값은 거절)
            if not isinstance(value, (bool, np.bool_)):
                raise ValueError(f"{name} 값은 참/거짓(True/False)이어야 합니다.")
            merged[name] = bool(value)
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float, np.integer, np.floating)):
            raise ValueError(f"{name} 값은 숫자여야 합니다.")
        if isinstance(spec["default"], int) and not isinstance(value, (int, np.integer)):
            raise ValueError(f"{name} 값은 정수여야 합니다.")
        if not spec["min"] <= value <= spec["max"]:
            raise ValueError(f"{name} 값은 {spec['min']}~{spec['max']} 사이여야 합니다.")

    return merged
