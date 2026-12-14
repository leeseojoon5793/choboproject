"""처리 결과 영상 저장 (역할 C). 경로는 data_dir 기준 상대 경로로 다룬다.

결과도 DICOM으로 저장한다: 필터 결과(8비트)를 케이스 창으로 HU로 되돌려 처리 결과(DERIVED) CT로 쓴다.
원본 슬라이스를 알려 주면 같은 검사(Study)·위치·간격을 이어받아 다른 DICOM 뷰어에서도 원본 옆에 놓인다.
"""
import uuid
from datetime import datetime, timezone

import numpy as np

from modules.dicom_io import dataset_from_hu, read_header, to_bytes, window_of, window_to_hu
from modules.paths import data_path
from modules.process_log import save_process_log


def make_result_path(case_id, image_id, algorithm, now=None, token=None) -> str:
    """results/케이스/영상_알고리즘_UTC시각_구분값.dcm 형태의 상대 경로를 만든다.

    시각은 초 단위라 같은 초에 두 번 저장하면 겹치므로, 매번 다른 구분값(token)을 붙인다.
    """
    now = now or datetime.now(timezone.utc)
    stamp = now.strftime("%Y%m%dT%H%M%SZ")
    token = token or uuid.uuid4().hex[:8]
    return f"results/{case_id}/{image_id}_{algorithm}_{stamp}_{token}.dcm"


def _source_fields(source_file: str | None) -> dict:
    """원본 슬라이스 헤더에서 이어받을 값 (없거나 못 읽으면 빈 dict)."""
    if not source_file:
        return {}
    try:
        ds = read_header(data_path(source_file))
    except (OSError, ValueError):
        return {}
    fields = {}
    spacing = ds.get("PixelSpacing")
    if spacing is not None and len(spacing) >= 2:
        fields["pixel_spacing_mm"] = (float(spacing[0]), float(spacing[1]))
    if ds.get("SliceThickness") not in (None, ""):
        fields["slice_thickness_mm"] = float(ds.SliceThickness)
    position = ds.get("ImagePositionPatient")
    if position is not None and len(position) >= 3:
        fields["z_mm"] = float(position[2])
    if ds.get("InstanceNumber") not in (None, ""):
        fields["instance_number"] = int(ds.InstanceNumber)
    for key, tag in (("study_uid", "StudyInstanceUID"), ("frame_uid", "FrameOfReferenceUID")):
        if ds.get(tag):
            fields[key] = str(ds.get(tag))
    for key, tag in (("manufacturer", "Manufacturer"), ("model", "ManufacturerModelName"), ("body_part", "BodyPartExamined")):
        if ds.get(tag):
            fields[key] = str(ds.get(tag))
    return fields


def save_result_image(img: np.ndarray, result_path: str, case: dict | None = None, *,
                      description: str = "", source_file: str | None = None, hu: np.ndarray | None = None) -> None:
    """흑백 결과 영상을 data_dir 아래 result_path에 DICOM으로 저장한다. 이미 있는 파일은 덮어쓰지 않고 FileExistsError.

    hu(HU에서 처리한 결과)를 주면 그 값을 그대로 저장한다. 없으면 case의 창(window_setting, 기본 폐 창)으로
    8비트 값을 HU로 되돌린다(다시 읽어 같은 창을 적용하면 원래 영상과 최대 1단계 차이).
    """
    path = data_path(result_path)
    img = np.asarray(img)
    if img.dtype != np.uint8 or img.ndim != 2:
        raise ValueError("결과 영상은 2차원 8비트(uint8) 배열이어야 합니다.")
    window = window_of(case)
    case_id = (case or {}).get("case_id") or "UNKNOWN"
    if hu is not None:
        hu = np.asarray(hu, dtype=np.float32)
        if hu.shape != img.shape:
            raise ValueError("HU 결과와 8비트 결과의 크기가 다릅니다.")
    ds = dataset_from_hu(
        hu if hu is not None else window_to_hu(img, window["center"], window["width"]),
        case_id=case_id, window=window, derived=True, series_description=description[:64],
        **_source_fields(source_file),
    )
    data = to_bytes(ds)
    path.parent.mkdir(parents=True, exist_ok=True)
    # "x" 모드: 파일이 이미 있으면 실패해서, 다른 처리 이력이 가리키는 영상을 절대 덮어쓰지 않는다
    with open(path, "xb") as f:
        f.write(data)


def save_processed_result(
    role, uid, case, image_id, algorithm, algorithm_version, params, roi, img, metrics,
    firestore_client=None, local_db_path=None, source_file=None, result_hu=None,
) -> dict:
    """결과 영상을 저장하고 처리 이력을 남긴다.

    이력 저장이 어떤 이유로든 실패하면 방금 저장한 영상 파일을 지우고 예외를 그대로 올린다.
    권한 검사(can_edit)는 save_process_log 안에서 한다.
    """
    result_path = make_result_path(case["case_id"], image_id, algorithm)
    description = f"{algorithm} {algorithm_version}" + (" HU" if result_hu is not None else "")
    save_result_image(img, result_path, case, description=description, source_file=source_file, hu=result_hu)
    try:
        return save_process_log(
            role, uid, case, image_id, algorithm, algorithm_version,
            params, roi, result_path, metrics,
            firestore_client=firestore_client, local_db_path=local_db_path,
        )
    except Exception:
        data_path(result_path).unlink(missing_ok=True)
        raise
