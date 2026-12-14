"""로컬 JSON 저장소 읽기·쓰기 (secrets 없는 PC, 테스트용)."""
import json
import os
import tempfile
from pathlib import Path


def load_json(path: Path) -> dict:
    path = Path(path)
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        # 빈 dict로 넘기면 다음 저장 때 기존 기록을 전부 덮어쓰므로 멈춘다
        raise ValueError(f"{path} 파일이 손상되어 읽을 수 없습니다: {e}") from e


def save_json(path: Path, data: dict) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # 임시 파일에 다 쓴 뒤 교체해서, 쓰는 도중 앱이 죽어도 원래 파일이 반쯤 잘리지 않게 한다
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, ensure_ascii=False, indent=2)
        os.replace(tmp, path)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
