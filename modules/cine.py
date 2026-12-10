import base64
from collections.abc import Callable

import cv2
import numpy as np
import streamlit as st

# 관상·시상면 시네는 위치가 많아(512개) 이 간격마다 한 장씩만 프레임으로 만든다
RESLICE_STEP = 4


def cine_start_frame(plane: str, index: int, n_frames: int) -> int:
    """지금 보고 있는 위치(0부터)에 해당하는 시네 첫 프레임. 관상·시상면은 RESLICE_STEP 간격 프레임 중 가까운 쪽."""
    if n_frames <= 0:
        raise ValueError("프레임이 한 장 이상 필요합니다.")
    frame = index if plane == "axial" else round(index / RESLICE_STEP)
    return min(max(int(frame), 0), n_frames - 1)


def cine_frame_position(plane: str, frame: int, n_positions: int) -> int:
    """시네 프레임 번호(0부터)를 판독 화면 슬라이더 위치(1부터)로. cine_start_frame의 반대."""
    position = frame if plane == "axial" else frame * RESLICE_STEP
    return min(max(int(position), 0), n_positions - 1) + 1


def cine_data(
    images: list[np.ndarray],
    fps: int = 10,
    start: int = 0,
    max_size: int = 512,
) -> dict:
    """2D 흑백 또는 RGB 컬러 영상 목록을 시네 플레이어에 넘길 데이터(JPEG 프레임·시작·속도)로 만든다."""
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

    return {
        "frames": frames,
        "start": int(start),
        "fps": fps if fps in (5, 10, 15, 20) else 10,
    }


CINE_CSS = """
.cine { display: flex; flex-direction: column; gap: 8px; padding: 8px; background: #0F141A;
        color: #AAB4BE; font-family: sans-serif; outline: none; }
.cine .screen { width: 100%; display: flex; align-items: center; justify-content: center;
                background: #000; overflow: hidden; }
.cine img { max-width: 100%; max-height: 100%; object-fit: contain; }
.cine .controls { display: flex; align-items: center; gap: 10px; font-size: 13px; }
.cine button, .cine select { background: #202832; color: #D5DDE5; border: 1px solid #46515D;
                             border-radius: 4px; padding: 5px 10px; cursor: pointer; }
.cine input[type="range"] { flex: 1; min-width: 0; }
.cine .counter { min-width: 65px; text-align: right; }
"""

# 앱 화면 안에서 도는 플레이어. 멈추거나 직접 넘긴 프레임은 'paused'로 앱에 알려 슬라이스 위치를 맞춘다
# (재생 중에는 알리지 않는다: 알릴 때마다 앱이 다시 그려지기 때문)
CINE_JS = """
export default function (component) {
    const { data, parentElement, setTriggerValue } = component;
    parentElement.querySelectorAll('.cine').forEach((old) => old.remove());

    const frames = data.frames;
    const root = document.createElement('div');
    root.className = 'cine';
    root.tabIndex = 0;
    root.innerHTML = `
        <div class="screen" style="height:${data.height}px"><img alt="CT slice"></div>
        <div class="controls">
            <button type="button">재생</button>
            <input type="range" min="0" max="${frames.length - 1}" aria-label="시네 프레임">
            <span class="counter"></span>
            <select aria-label="재생 속도">
                ${[5, 10, 15, 20].map((v) => `<option value="${v}">${v} fps</option>`).join('')}
            </select>
        </div>`;
    parentElement.appendChild(root);

    const img = root.querySelector('img');
    const range = root.querySelector('input');
    const counter = root.querySelector('.counter');
    const toggle = root.querySelector('button');
    const speed = root.querySelector('select');
    speed.value = String(data.fps);

    let current = data.start;
    let timer = null;
    let report = null;

    function show(index) {
        current = index;
        img.src = frames[current];
        range.value = current;
        counter.textContent = `${current + 1} / ${frames.length}`;
    }

    function tell() {
        // 연달아 넘길 때 한 번만 알리도록 잠깐 기다린다
        clearTimeout(report);
        report = setTimeout(() => setTriggerValue('paused', current), 300);
    }

    function pause() {
        if (timer !== null) { clearInterval(timer); timer = null; }
        toggle.textContent = '재생';
    }

    function play() {
        pause();
        clearTimeout(report);
        toggle.textContent = '일시정지';
        timer = setInterval(() => show((current + 1) % frames.length), 1000 / Number(speed.value));
    }

    toggle.addEventListener('click', () => {
        if (timer === null) { play(); } else { pause(); tell(); }
    });
    range.addEventListener('input', () => { pause(); show(Number(range.value)); });
    range.addEventListener('change', tell);
    speed.addEventListener('change', () => { if (timer !== null) play(); });
    // 단축키는 플레이어를 누른 뒤에만 받는다 (메모 입력 중 n·p가 먹지 않게)
    root.addEventListener('keydown', (event) => {
        const key = event.key.toLowerCase();
        if (key !== 'n' && key !== 'p') return;
        if (event.target.tagName === 'SELECT') return;
        pause();
        show((current + (key === 'n' ? 1 : frames.length - 1)) % frames.length);
        tell();
    });

    show(current);
    return () => { pause(); clearTimeout(report); };
}
"""

_cine_player = st.components.v2.component("chobo_cine", css=CINE_CSS, js=CINE_JS)


def show_cine(
    images: list[np.ndarray],
    fps: int = 10,
    height: int = 500,
    start: int = 0,
    max_size: int = 512,
    key: str | None = None,
    on_pause: Callable[[], None] | None = None,
) -> None:
    """시네 플레이어를 Streamlit 화면에 표시한다. 멈춘 프레임은 st.session_state[key]["paused"]로 온다."""
    data = cine_data(images, fps=fps, start=start, max_size=max_size)
    data["height"] = int(height) - 70  # 아래 조작 줄 높이만큼 뺀다
    _cine_player(data=data, key=key, on_paused_change=on_pause or (lambda: None))
