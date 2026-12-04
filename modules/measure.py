"""판독 화면 길이 측정 계산. Streamlit 없이 돌아간다."""
import math


def line_from_lasso(lasso: dict, shape: tuple) -> dict | None:
    """올가미(lasso) 선택 경로의 첫 점과 마지막 점을 측정선으로 쓴다. 영상 밖은 가장자리로 당기고, 1픽셀보다 짧으면 None."""
    xs, ys = lasso.get("x") or [], lasso.get("y") or []
    if len(xs) < 2 or len(xs) != len(ys):
        return None
    height, width = shape
    x0, x1 = (min(max(float(v), 0.0), width - 1.0) for v in (xs[0], xs[-1]))
    y0, y1 = (min(max(float(v), 0.0), height - 1.0) for v in (ys[0], ys[-1]))
    if math.hypot(x1 - x0, y1 - y0) < 1:
        return None
    return {"x0": x0, "y0": y0, "x1": x1, "y1": y1}


def pixel_mm(plane: str, spacing: dict | None, shape: tuple, depth: int) -> tuple[float, float] | None:
    """화면 한 픽셀의 (가로 mm, 세로 mm). 간격 정보가 없으면 None."""
    if spacing is None:
        return None
    row_mm, col_mm = spacing["pixel"]
    if plane == "axial":
        return col_mm, row_mm
    horizontal = col_mm if plane == "coronal" else row_mm
    # reslice가 세로를 간격 비율만큼 늘려 놓아서, 실제 깊이(장 수 × 간격)를 화면 높이로 나눈다
    return horizontal, depth * spacing["slice"] / shape[0]


def line_length(line: dict, mm: tuple[float, float] | None) -> float:
    """측정선 길이. mm가 None이면 픽셀 단위."""
    sx, sy = mm if mm is not None else (1.0, 1.0)
    return math.hypot((line["x1"] - line["x0"]) * sx, (line["y1"] - line["y0"]) * sy)
