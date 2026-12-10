"""처리 결과 영상 저장 (역할 C). 경로는 data_dir 기준 상대 경로로 다룬다."""
import uuid
from datetime import datetime, timezone

import numpy as np
from PIL import Image

from modules.paths import data_path
from modules.process_log import save_process_log


def make_result_path(case_id, image_id, algorithm, now=None, token=None) -> str:
    """results/케이스/영상_알고리즘_UTC시각_구분값.png 형태의 상대 경로를 만든다.

    시각은 초 단위라 같은 초에 두 번 저장하면 겹치므로, 매번 다른 구분값(token)을 붙인다.
    """
    now = now or datetime.now(timezone.utc)
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    token = token or uuid.uuid4().hex[:8]
    return f"results/{case_id}/{image_id}_{algorithm}_{stamp}_{token}.png"


def save_result_image(img: np.ndarray, result_path: str) -> None:
    """흑백 결과 영상을 data_dir 아래 result_path에 PNG로 저장한다. 이미 있는 파일은 덮어쓰지 않고 FileExistsError."""
    path = data_path(result_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # "x" 모드: 파일이 이미 있으면 실패해서, 다른 처리 이력이 가리키는 영상을 절대 덮어쓰지 않는다
    with open(path, "xb") as f:
        Image.fromarray(img).save(f, format="PNG")


def save_processed_result(
    role, uid, case, image_id, algorithm, algorithm_version, params, roi, img, metrics,
    firestore_client=None, local_db_path=None,
) -> dict:
    """결과 영상을 저장하고 처리 이력을 남긴다.

    이력 저장이 어떤 이유로든 실패하면 방금 저장한 영상 파일을 지우고 예외를 그대로 올린다.
    권한 검사(can_edit)는 save_process_log 안에서 한다.
    """
    result_path = make_result_path(case["case_id"], image_id, algorithm)
    save_result_image(img, result_path)
    try:
        return save_process_log(
            role, uid, case, image_id, algorithm, algorithm_version,
            params, roi, result_path, metrics,
            firestore_client=firestore_client, local_db_path=local_db_path,
        )
    except Exception:
        data_path(result_path).unlink(missing_ok=True)
        raise
