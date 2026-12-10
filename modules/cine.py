import base64
import json

import cv2
import numpy as np
import streamlit.components.v1 as components

# 관상·시상면 시네는 위치가 많아(512개) 이 간격마다 한 장씩만 프레임으로 만든다
RESLICE_STEP = 4


def cine_start_frame(plane: str, index: int, n_frames: int) -> int:
    """지금 보고 있는 위치(0부터)에 해당하는 시네 첫 프레임. 관상·시상면은 RESLICE_STEP 간격 프레임 중 가까운 쪽."""
    if n_frames <= 0:
        raise ValueError("프레임이 한 장 이상 필요합니다.")
    frame = index if plane == "axial" else round(index / RESLICE_STEP)
    return min(max(int(frame), 0), n_frames - 1)


def cine_html(
    images: list[np.ndarray],
    fps: int = 10,
    start: int = 0,
    max_size: int = 512,
) -> str:
    """2D 흑백 또는 RGB 컬러 영상 목록으로 시네 플레이어 HTML을 생성한다."""
    if not images:
        raise ValueError("이미지가 한 장 이상 필요합니다.")

    if not isinstance(start, (int, np.integer)) or isinstance(start, bool):
        raise ValueError("시작 프레임은 정수여야 합니다.")

    if not 0 <= start < len(images):
        raise ValueError("시작 프레임이 이미지 범위를 벗어났습니다.")

    if (
        not isinstance(max_size, (int, np.integer))
        or isinstance(max_size, bool)
        or max_size <= 0
    ):
        raise ValueError("최대 이미지 크기는 양의 정수여야 합니다.")

    frames = []

    for image in images:
        if not isinstance(image, np.ndarray) or image.ndim not in (2, 3):
            raise ValueError("각 이미지는 2차원 또는 3차원 배열이어야 합니다.")

        if image.ndim == 3 and image.shape[2] != 3:
            raise ValueError("컬러 이미지는 RGB 3채널이어야 합니다.")

        if image.dtype != np.uint8:
            raise ValueError("각 이미지는 uint8 형식이어야 합니다.")

        height, width = image.shape[:2]

        if height == 0 or width == 0:
            raise ValueError("이미지 크기는 0일 수 없습니다.")

        max_dimension = max(height, width)

        if max_dimension > max_size:
            scale = max_size / max_dimension
            new_width = max(1, round(width * scale))
            new_height = max(1, round(height * scale))

            image = cv2.resize(
                image,
                (new_width, new_height),
                interpolation=cv2.INTER_AREA,
            )

        # OpenCV JPEG 인코더는 BGR을 사용하므로 RGB를 변환한다.
        if image.ndim == 3:
            image = cv2.cvtColor(image, cv2.COLOR_RGB2BGR)

        success, encoded = cv2.imencode(
            ".jpg",
            image,
            [cv2.IMWRITE_JPEG_QUALITY, 75],
        )

        if not success:
            raise ValueError("이미지 인코딩에 실패했습니다.")

        image_data = base64.b64encode(encoded).decode("ascii")
        frames.append(f"data:image/jpeg;base64,{image_data}")

    frame_json = json.dumps(frames)
    initial_fps = fps if fps in (5, 10, 15, 20) else 10

    return f"""
<!DOCTYPE html>
<html lang="ko">
<head>
<meta charset="UTF-8">

<style>
    * {{
        box-sizing: border-box;
    }}

    body {{
        margin: 0;
        padding: 8px;
        background: #0F141A;
        color: #AAB4BE;
        font-family: sans-serif;
    }}

    .player {{
        display: flex;
        flex-direction: column;
        align-items: center;
        gap: 8px;
    }}

    .screen {{
        width: 100%;
        height: 420px;
        display: flex;
        align-items: center;
        justify-content: center;
        background: #000;
        overflow: hidden;
    }}

    img {{
        max-width: 100%;
        max-height: 100%;
        object-fit: contain;
    }}

    .controls {{
        width: 100%;
        display: flex;
        align-items: center;
        gap: 10px;
        font-size: 13px;
    }}

    button, select {{
        background: #202832;
        color: #D5DDE5;
        border: 1px solid #46515D;
        border-radius: 4px;
        padding: 5px 10px;
        cursor: pointer;
    }}

    input[type="range"] {{
        flex: 1;
        min-width: 0;
    }}

    .counter {{
        min-width: 65px;
        text-align: right;
    }}
</style>
</head>

<body>
<div class="player">

    <div class="screen">
        <img id="frame" alt="CT slice">
    </div>

    <div class="controls">

        <button id="toggle">재생</button>

        <input
            id="position"
            type="range"
            min="0"
            max="{len(frames) - 1}"
            value="{start}"
        >

        <span class="counter" id="counter">
            {start + 1} / {len(frames)}
        </span>

        <select id="speed" aria-label="재생 속도">
            <option value="5" {"selected" if initial_fps == 5 else ""}>5 fps</option>
            <option value="10" {"selected" if initial_fps == 10 else ""}>10 fps</option>
            <option value="15" {"selected" if initial_fps == 15 else ""}>15 fps</option>
            <option value="20" {"selected" if initial_fps == 20 else ""}>20 fps</option>
        </select>

    </div>
</div>

<script>
const frames = {frame_json};

const frame = document.getElementById("frame");
frame.src = frames[{start}];

const position = document.getElementById("position");
const counter = document.getElementById("counter");
const toggle = document.getElementById("toggle");
const speed = document.getElementById("speed");

let current = {start};
let timer = null;

function showFrame(index) {{
    current = index;
    frame.src = frames[current];
    position.value = current;
    counter.textContent = `${{current + 1}} / ${{frames.length}}`;
}}

function pause() {{
    if (timer !== null) {{
        clearInterval(timer);
        timer = null;
    }}

    toggle.textContent = "재생";
}}

function play() {{
    pause();

    toggle.textContent = "일시정지";

    timer = setInterval(() => {{
        showFrame((current + 1) % frames.length);
    }}, 1000 / Number(speed.value));
}}

toggle.addEventListener("click", () => {{
    if (timer === null) {{
        play();
    }} else {{
        pause();
    }}
}});

position.addEventListener("input", () => {{
    showFrame(Number(position.value));
}});

speed.addEventListener("change", () => {{
    if (timer !== null) {{
        play();
    }}
}});

document.addEventListener("keydown", (event) => {{
    if (event.key.toLowerCase() === "n") {{
        pause();
        showFrame((current + 1) % frames.length);
    }}

    if (event.key.toLowerCase() === "p") {{
        pause();
        showFrame((current - 1 + frames.length) % frames.length);
    }}
}});
</script>

</body>
</html>
"""


def show_cine(
    images: list[np.ndarray],
    fps: int = 10,
    height: int = 500,
    start: int = 0,
    max_size: int = 512,
) -> None:
    """시네 플레이어를 Streamlit 화면에 표시한다."""
    html = cine_html(
        images,
        fps=fps,
        start=start,
        max_size=max_size,
    )
    components.html(html, height=height, scrolling=False)
