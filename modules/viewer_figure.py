"""원본·결과 비교용 Plotly 그림 (역할 C)."""
import math

import numpy as np
import plotly.graph_objects as go
from plotly.subplots import make_subplots

from modules.lung_overlay import LUNG_COLORS

GRAY = [[0, "black"], [1, "white"]]
GRAY_INVERTED = [[0, "white"], [1, "black"]]
# 영상 네 모서리 글자 위치 (PACS 오버레이처럼 영상 위에 검사·처리 정보를 깔아 둔다)
CORNERS = {
    "tl": dict(x=0.01, y=0.99, xanchor="left", yanchor="top", align="left"),
    "tr": dict(x=0.99, y=0.99, xanchor="right", yanchor="top", align="right"),
    "bl": dict(x=0.01, y=0.01, xanchor="left", yanchor="bottom", align="left"),
    "br": dict(x=0.99, y=0.01, xanchor="right", yanchor="bottom", align="right"),
}
PANEL_BORDERS = ("#2a3441", "#4c9aff")  # 원본 칸, 결과 칸 (결과 칸을 지금 보고 있는 칸으로 강조)
# ROI는 PACS 측정 도구처럼 가는 노란 선으로 (빨강 두께 2는 영상보다 눈에 띄었다)
ROI_LINE = dict(color="#ffd54f", width=1)
MEASURE_COLOR = "#7ee787"


def build_compare_figure(
    original: np.ndarray, processed: np.ndarray, roi: dict | None = None,
    labels: tuple[str, str] = ("원본", "결과"),
    contours: tuple[dict | None, dict | None] | None = None,
    corners: tuple[dict, dict] | None = None,
    height: int = 460,
    line: dict | None = None,
    zranges: tuple | None = None,
    invert: bool = False,
    value_labels: tuple[str, str] = ("밝기", "밝기"),
) -> go.Figure:
    """원본과 결과를 나란히 그린다. 두 칸은 확대·이동이 같이 움직이고, ROI가 있으면 노란 사각형을 그린다.

    labels는 각 영상 왼쪽 위 모서리에 작게 쓰는 글자다. (케이스·슬라이스·필터 정보)
    contours는 (원본 칸, 결과 칸)에 그릴 폐 윤곽선이다. lung_contours()의 결과를 넣고, 안 그릴 칸은 None.
    corners는 (원본 칸, 결과 칸)의 네 모서리 글자로 {"tl", "tr", "bl", "br"} 중 필요한 것만 넣는다.
    corners를 주면 labels 대신 이것을 그린다. 줄바꿈은 "<br>".
    line은 길이 측정선 {"x0", "y0", "x1", "y1", "text"}로, 두 칸에 같이 그린다.
    zranges는 (원본 칸, 결과 칸)의 표시 밝기 범위 (zmin, zmax)로, 밝기·대비 조절용이다. None이면 0~255.
    invert가 True면 흑백을 뒤집어 그린다. 둘 다 색만 바꾸고 영상 값과 마우스를 올렸을 때 보이는 밝기는 그대로다.
    """
    fig = make_subplots(rows=1, cols=2, shared_xaxes="all", shared_yaxes="all", horizontal_spacing=0.01)
    for col, img in enumerate((original, processed), start=1):
        _add_panel(
            fig, col, img, roi,
            contour=contours[col - 1] if contours is not None else None,
            label=labels[col - 1],
            corner_texts=corners[col - 1] if corners is not None else None,
            border=PANEL_BORDERS[col - 1], line=line,
            zrange=zranges[col - 1] if zranges is not None else None, invert=invert,
            value_label=value_labels[col - 1],
        )
    return _finish(fig, height)


def build_single_figure(
    img: np.ndarray, roi: dict | None = None, contour: dict | None = None,
    corners: dict | None = None, label: str = "", border: str = PANEL_BORDERS[0], height: int = 650,
    line: dict | None = None, zrange: tuple | None = None, invert: bool = False, value_label: str = "밝기",
) -> go.Figure:
    """영상 한 장을 크게 그린다(1×1). ROI·윤곽선·모서리 글자는 build_compare_figure의 한 칸과 같다."""
    fig = make_subplots(rows=1, cols=1)
    _add_panel(
        fig, 1, img, roi, contour=contour, label=label, corner_texts=corners, border=border, line=line,
        zrange=zrange, invert=invert, value_label=value_label,
    )
    return _finish(fig, height)


def _add_panel(
    fig: go.Figure, col: int, img: np.ndarray, roi: dict | None,
    contour: dict | None, label: str, corner_texts: dict | None, border: str, line: dict | None = None,
    zrange: tuple | None = None, invert: bool = False, value_label: str = "밝기",
) -> None:
    """영상 한 칸: 히트맵, ROI 사각형, 폐 윤곽선, 모서리 글자, 테두리."""
    zmin, zmax = zrange if zrange is not None else (0, 255)
    fig.add_trace(
        go.Heatmap(
            z=img, colorscale=GRAY_INVERTED if invert else GRAY, zmin=zmin, zmax=zmax, showscale=False,
            hovertemplate=f"x=%{{x}}, y=%{{y}}, {value_label}=%{{z}}<extra></extra>",
        ),
        row=1, col=col,
    )
    if roi is not None:
        # 히트맵의 픽셀 중심은 정수 좌표라서, 칸 테두리에 맞추려고 0.5씩 뺀다
        fig.add_shape(
            type="rect",
            x0=roi["x"] - 0.5, y0=roi["y"] - 0.5,
            x1=roi["x"] + roi["w"] - 0.5, y1=roi["y"] + roi["h"] - 0.5,
            line=ROI_LINE, row=1, col=col,
        )
    if contour:
        for lung, lines in contour.items():
            for xs, ys in lines:
                fig.add_trace(
                    go.Scatter(
                        x=xs, y=ys, mode="lines", line=dict(color=LUNG_COLORS[lung], width=2),
                        hoverinfo="skip", showlegend=False,
                    ),
                    row=1, col=col,
                )
    axis = "" if col == 1 else str(col)
    if line is not None:
        fig.add_trace(
            go.Scatter(
                x=[line["x0"], line["x1"]], y=[line["y0"], line["y1"]], mode="lines+markers",
                line=dict(color=MEASURE_COLOR, width=2), marker=dict(size=6, color=MEASURE_COLOR),
                hoverinfo="skip", showlegend=False,
            ),
            row=1, col=col,
        )
        fig.add_annotation(
            x=line["x1"], y=line["y1"], xref=f"x{axis}", yref=f"y{axis}", text=line["text"],
            showarrow=False, xshift=8, yshift=-12, xanchor="left",
            font=dict(size=12, color=MEASURE_COLOR), bgcolor="rgba(0,0,0,0.6)",
        )
    if corner_texts is None:
        texts = {"tl": label}
        font = dict(size=12, color="#e0e0e0")
        bg = "rgba(0,0,0,0.5)"
    else:
        texts = corner_texts
        font = dict(size=11, color="#d8dde6")
        bg = "rgba(0,0,0,0.45)"  # 밝은 몸통 위에서도 글자가 보이게
    for corner, text in texts.items():
        if text:
            fig.add_annotation(
                text=text, xref=f"x{axis} domain", yref=f"y{axis} domain", showarrow=False,
                font=font, bgcolor=bg, **CORNERS[corner],
            )
    if corner_texts is not None:
        fig.add_shape(
            type="rect", xref=f"x{axis} domain", yref=f"y{axis} domain", x0=0, y0=0, x1=1, y1=1,
            line=dict(color=border, width=1),
        )


def _finish(fig: go.Figure, height: int) -> go.Figure:
    # 영상은 위가 0행이라 y축을 뒤집고, 픽셀이 정사각형으로 보이게 비율을 고정. 축과 눈금은 숨긴다
    fig.update_yaxes(autorange="reversed", scaleanchor="x", scaleratio=1)
    fig.update_xaxes(constrain="domain", visible=False)
    fig.update_yaxes(constrain="domain", visible=False)
    fig.update_layout(
        height=height, margin=dict(l=0, r=0, t=0, b=0), dragmode="select",
        paper_bgcolor="black", plot_bgcolor="black",
    )
    return fig


def roi_from_box(box: dict, shape: tuple) -> dict | None:
    """마우스로 그린 박스(x, y 범위)를 영상 안쪽 정수 ROI로 바꾼다. 너비나 높이가 0이면 None."""
    height, width = shape
    x0, x1 = sorted(box["x"])
    y0, y1 = sorted(box["y"])
    # 픽셀 i는 i-0.5 ~ i+0.5 칸이라서, 0.5를 더한 뒤 내림하면 칸 번호가 된다 (ROI 사각형 그리기의 반대)
    left = max(0, math.floor(x0 + 0.5))
    right = min(width, math.floor(x1 + 0.5))
    top = max(0, math.floor(y0 + 0.5))
    bottom = min(height, math.floor(y1 + 0.5))
    if right - left < 1 or bottom - top < 1:
        return None
    return {"x": left, "y": top, "w": right - left, "h": bottom - top}