from datetime import datetime, timezone
from pathlib import Path
from modules.case_validator import (
    MAX_TITLE_LENGTH,
    CaseValidationError,
    read_ct_upload,
    validate_case_id,
    validate_spacing_metadata,
)
from modules.dicom_io import DEFAULT_WINDOW, anonymize, to_bytes
from google.cloud.firestore_v1.base_query import FieldFilter

from modules.json_store import load_json, save_json

DEFAULT_DATA_DIR = Path("data")
LOCAL_DB_PATH = DEFAULT_DATA_DIR / "cases_local.json"
LOCAL_IMAGES_DB_PATH = DEFAULT_DATA_DIR / "images_local.json"
DEFAULT_IMAGE_DIR = DEFAULT_DATA_DIR / "low_dose_images"


def get_base_data_dir() -> Path:
    """secrets.toml의 data_dir 설정이 있으면 반환하고, 없으면 기본 data/ 경로를 반환한다."""
    try:
        import streamlit as st
        configured = st.secrets.get("data_dir")
        if configured:
            return Path(str(configured))
    except Exception:
        pass
    return DEFAULT_DATA_DIR


def _now_utc_z() -> str:
    """팀 규칙에 맞춘 UTC ISO 8601 Z 포맷 시각 문자열을 반환한다."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _to_db_relative_path(target_path: Path, base_dir: Path) -> str:
    """실행 환경(서버/로컬)에 무관하도록 data_dir 기준 상대 경로(POSIX 형식)를 반환한다."""
    try:
        return target_path.relative_to(base_dir).as_posix()
    except ValueError:
        return target_path.as_posix()


def register_slice(
    case_id: str,
    slice_index: int,
    file_name: str,
    file_bytes: bytes,
    uploaded_by: str,
    z_position: float | None = None,
    image_dir: Path | None = None,
    firestore_client=None,
    local_images_db_path: Path | None = None,
    data_dir: Path | None = None,
) -> dict:
    """CT DICOM 한 장을 검사·익명화해 디스크에 저장하고 images 컬렉션에 data_dir 기준 상대 경로로 기록한다.
    z_position을 주지 않으면 DICOM의 위치(ImagePositionPatient z)를 쓴다.
    중복 slice_index 호출 시 에러를 발생시키고, DB 저장 실패 시 방금 저장한 파일을 롤백한다.
    """
    if not isinstance(uploaded_by, str) or not uploaded_by.strip():
        raise CaseValidationError("업로드 사용자 ID(uploaded_by)를 입력해 주세요.")
    # case_id가 그대로 폴더 이름이 되므로 직접 호출될 때도 형식을 확인한다 (../ 같은 경로 차단)
    case_id = validate_case_id(case_id)

    ct = read_ct_upload(file_name, file_bytes)
    # 환자·기관 식별 정보는 저장하지 않는다 (이름·ID는 케이스 ID로 바꿈)
    saved_bytes = to_bytes(anonymize(ct.dataset, case_id))
    if z_position is None:
        z_position = ct.z_mm

    base_dir = Path(data_dir) if data_dir is not None else get_base_data_dir()
    target_root = Path(image_dir) if image_dir is not None else (base_dir / "low_dose_images")
    images_db_path = (
        Path(local_images_db_path)
        if local_images_db_path is not None
        else (base_dir / "images_local.json")
    )

    image_id = f"{case_id}_{slice_index:03d}"
    case_folder = target_root / case_id
    saved_file_name = f"{slice_index:03d}.dcm"
    saved_path = case_folder / saved_file_name

    # 중복 slice_index 덮어쓰기 방지
    if firestore_client is not None:
        existing_snap = firestore_client.collection("images").document(image_id).get()
        if getattr(existing_snap, "exists", False):
            raise CaseValidationError(f"이미 등록된 슬라이스입니다: {image_id}")
    else:
        local_images = load_json(images_db_path)
        if image_id in local_images or saved_path.exists():
            raise CaseValidationError(f"이미 등록된 슬라이스입니다: {image_id}")

    case_folder.mkdir(parents=True, exist_ok=True)
    saved_path.write_bytes(saved_bytes)

    rel_file_path = _to_db_relative_path(saved_path, base_dir)
    now_z = _now_utc_z()
    image_doc = {
        "image_id": image_id,
        "case_id": case_id,
        "slice_index": slice_index,
        "z_position": float(z_position) if z_position is not None else None,
        "file_path": rel_file_path,
        "width": int(ct.shape[1]),
        "height": int(ct.shape[0]),
        "size_bytes": len(saved_bytes),
        "uploaded_by": uploaded_by.strip(),
        "uploaded_at": now_z,
    }

    try:
        if firestore_client is not None:
            firestore_client.collection("images").document(image_id).set(image_doc)
        else:
            local_images = load_json(images_db_path)
            local_images[image_id] = image_doc
            save_json(images_db_path, local_images)
    except Exception:
        saved_path.unlink(missing_ok=True)
        raise

    return image_doc


def register_case(
    case_id: str,
    title: str,
    created_by: str,
    file_name: str | None = None,
    file_bytes: bytes | None = None,
    assignee: str = "",
    manufacturer: str = "SIEMENS",
    model: str = "Somatom Definition Flash",
    body_part: str = "CHEST",
    slice_thickness_mm: float | None = 1.5,
    pixel_spacing_mm: list[float] | tuple[float, float] | None = None,
    slice_spacing_mm: float | int | None = None,
    total_slices: int = 1,
    window_setting: dict | None = None,
    image_dir: Path | None = None,
    firestore_client=None,
    local_db_path: Path | None = None,
    local_images_db_path: Path | None = None,
    data_dir: Path | None = None,
) -> dict:
    """cases 문서를 먼저 저장한 뒤 초기 슬라이스를 등록한다.
    슬라이스 등록 중 예외가 발생하면 방금 생성한 cases 문서를 즉시 삭제해 정합성을 유지한다.
    """
    if not isinstance(title, str) or not title.strip():
        raise CaseValidationError("케이스 제목을 입력해 주세요.")
    if len(title.strip()) > MAX_TITLE_LENGTH:
        raise CaseValidationError(f"케이스 제목은 {MAX_TITLE_LENGTH}자 이하로 입력해 주세요.")
    if not isinstance(created_by, str) or not created_by.strip():
        raise CaseValidationError("등록자 ID(created_by)를 입력해 주세요.")

    base_dir = Path(data_dir) if data_dir is not None else get_base_data_dir()
    db_path = Path(local_db_path) if local_db_path is not None else (base_dir / "cases_local.json")
    target_root = Path(image_dir) if image_dir is not None else (base_dir / "low_dose_images")

    local_cases = {} if firestore_client is not None else load_json(db_path)
    cleaned_pixel_spacing, cleaned_slice_spacing = validate_spacing_metadata(
        pixel_spacing_mm, slice_spacing_mm
    )

    cleaned_id = validate_case_id(
        case_id,
        existing_ids=None if firestore_client is not None else set(local_cases.keys()),
        firestore_client=firestore_client,
    )

    rel_low_dose_dir = _to_db_relative_path(target_root / cleaned_id, base_dir)
    now_z = _now_utc_z()

    case_data = {
        "case_id": cleaned_id,
        "title": title.strip(),
        "manufacturer": manufacturer,
        "model": model,
        "body_part": body_part,
        "slice_thickness_mm": None if slice_thickness_mm is None else float(slice_thickness_mm),
        "pixel_spacing_mm": cleaned_pixel_spacing,
        "slice_spacing_mm": cleaned_slice_spacing,
        "total_slices": int(total_slices),
        "window_setting": window_setting or {"center": -600, "width": 1500},
        "storage_paths": {
            "low_dose_dir": rel_low_dose_dir,
        },
        "status": "received",
        "created_by": created_by.strip(),
        "assignee": assignee,
        "created_at": now_z,
        "updated_at": now_z,
    }

    # 1단계: cases 문서 먼저 저장
    if firestore_client is not None:
        firestore_client.collection("cases").document(cleaned_id).set(case_data)
    else:
        local_cases[cleaned_id] = case_data
        save_json(db_path, local_cases)

    # 2단계: 초기 슬라이스 등록 (실패 시 방금 저장한 cases 문서 롤백 삭제)
    if file_name is not None and file_bytes is not None:
        try:
            register_slice(
                case_id=cleaned_id,
                slice_index=1,
                file_name=file_name,
                file_bytes=file_bytes,
                uploaded_by=created_by.strip(),
                image_dir=target_root,
                firestore_client=firestore_client,
                local_images_db_path=local_images_db_path,
                data_dir=base_dir,
            )
        except Exception:
            if firestore_client is not None:
                firestore_client.collection("cases").document(cleaned_id).delete()
            else:
                rollback_cases = load_json(db_path)
                rollback_cases.pop(cleaned_id, None)
                save_json(db_path, rollback_cases)
            raise

    return case_data


def register_case_series(
    case_id: str,
    title: str,
    created_by: str,
    files: list[tuple[str, bytes]],
    image_dir: Path | None = None,
    firestore_client=None,
    local_db_path: Path | None = None,
    local_images_db_path: Path | None = None,
    data_dir: Path | None = None,
    **case_fields,
) -> dict:
    """CT DICOM 시리즈로 케이스와 슬라이스 여러 장(1번부터)을 등록한다.

    - 슬라이스 번호는 촬영 위치(z) 순서로 매긴다 (파일 이름 순서가 아니라).
    - 장비·부위·두께·픽셀 간격·슬라이스 간격은 DICOM 헤더에서 읽는다. case_fields로 준 값이 있으면 그 값이 우선.
    - 중간에 실패하면 이번에 저장한 슬라이스 파일·기록과 케이스 문서를 모두 되돌린다.
    """
    if not files:
        raise CaseValidationError("최소 1장 이상의 영상 파일이 필요합니다.")
    # 하나라도 잘못된 파일이면 아무것도 저장하지 않는다
    files, scan = _prepare_series(files)
    for key, value in scan.items():
        case_fields.setdefault(key, value)

    base_dir = Path(data_dir) if data_dir is not None else get_base_data_dir()
    db_path = Path(local_db_path) if local_db_path is not None else (base_dir / "cases_local.json")
    images_db_path = (
        Path(local_images_db_path) if local_images_db_path is not None else (base_dir / "images_local.json")
    )
    target_root = Path(image_dir) if image_dir is not None else (base_dir / "low_dose_images")

    case_doc = register_case(
        case_id, title, created_by,
        total_slices=len(files),
        image_dir=target_root,
        firestore_client=firestore_client,
        local_db_path=db_path,
        local_images_db_path=images_db_path,
        data_dir=base_dir,
        **case_fields,
    )
    saved = []
    try:
        for idx, (name, data) in enumerate(files, start=1):
            saved.append(register_slice(
                case_doc["case_id"], idx, name, data, created_by,
                image_dir=target_root,
                firestore_client=firestore_client,
                local_images_db_path=images_db_path,
                data_dir=base_dir,
            ))
    except Exception:
        _rollback_series(case_doc["case_id"], saved, base_dir, firestore_client, db_path, images_db_path)
        raise
    return case_doc


def _prepare_series(files: list[tuple[str, bytes]]) -> tuple[list[tuple[str, bytes]], dict]:
    """검사 후 위치순으로 정렬한 파일 목록과, 헤더에서 읽은 케이스 촬영 정보."""
    cts = []
    for idx, (name, data) in enumerate(files, start=1):
        try:
            cts.append(read_ct_upload(name, data))
        except CaseValidationError as e:
            raise CaseValidationError(f"{idx}번째 파일({name}): {e}") from None

    if len({ct.series_uid for ct in cts}) > 1:
        raise CaseValidationError("서로 다른 시리즈가 섞여 있습니다. 한 시리즈의 파일만 올려 주세요.")
    if len({ct.shape for ct in cts}) > 1:
        raise CaseValidationError("시리즈에 크기가 다른 슬라이스가 섞여 있습니다.")
    if len({ct.sop_uid for ct in cts}) != len(cts):
        raise CaseValidationError("같은 슬라이스 파일이 두 번 들어 있습니다.")

    # DICOM z는 머리 쪽으로 커진다. 머리 쪽을 1번으로 둬야 관상·시상면이 위아래 바로 선다 (InstanceNumber 관례와 같음)
    order = sorted(range(len(cts)), key=lambda i: (
        cts[i].z_mm is None, -cts[i].z_mm if cts[i].z_mm is not None else 0.0,
        cts[i].instance_number if cts[i].instance_number is not None else 0, i,
    ))
    files = [files[i] for i in order]
    cts = [cts[i] for i in order]

    first = cts[0]
    scan = {
        "manufacturer": first.manufacturer or "",
        "model": first.model or "",
        "body_part": first.body_part or "",
        "window_setting": dict(DEFAULT_WINDOW),
    }
    # 헤더에 두께가 없으면 지어내지 않고 비워 둔다 (화면에는 "-")
    scan["slice_thickness_mm"] = first.slice_thickness_mm
    slice_spacing = _continuous_spacing([ct.z_mm for ct in cts])
    if first.pixel_spacing_mm is not None and slice_spacing is not None:
        scan["pixel_spacing_mm"] = list(first.pixel_spacing_mm)
        scan["slice_spacing_mm"] = slice_spacing
    return files, scan


def _continuous_spacing(zs: list) -> float | None:
    """빈틈없이 이어진 시리즈면 슬라이스 간격(mm), 아니면 None (관상·시상면을 열지 않는다).

    위치가 없거나, 같은 위치가 두 장이거나, 간격이 고르지 않으면(가장 큰 간격이 중앙값의 1.5배 초과) None.
    """
    if len(zs) < 2 or any(z is None for z in zs):
        return None
    gaps = [abs(b - a) for a, b in zip(zs, zs[1:])]
    if min(gaps) <= 0:
        raise CaseValidationError("같은 위치의 슬라이스가 두 장 이상 있습니다.")
    gaps.sort()
    median = gaps[len(gaps) // 2] if len(gaps) % 2 else (gaps[len(gaps) // 2 - 1] + gaps[len(gaps) // 2]) / 2
    if gaps[-1] > median * 1.5:
        return None
    return round(float(median), 4)


def _rollback_series(case_id, image_docs, base_dir, firestore_client, db_path, images_db_path) -> None:
    for doc in image_docs:
        (base_dir / doc["file_path"]).unlink(missing_ok=True)
    if firestore_client is not None:
        for doc in image_docs:
            firestore_client.collection("images").document(doc["image_id"]).delete()
        firestore_client.collection("cases").document(case_id).delete()
        return
    images = load_json(images_db_path)
    for doc in image_docs:
        images.pop(doc["image_id"], None)
    save_json(images_db_path, images)
    cases = load_json(db_path)
    cases.pop(case_id, None)
    save_json(db_path, cases)


def list_cases(
    firestore_client=None,
    local_db_path: Path | None = None,
    created_by: str | None = None,
) -> list[dict]:
    """Firestore 또는 로컬 JSON 저장소에서 케이스 목록을 조회한다. created_by를 주면 그 사람이 등록한 것만."""
    if firestore_client is not None:
        query = firestore_client.collection("cases")
        if created_by:
            query = query.where(filter=FieldFilter("created_by", "==", created_by))
        docs = query.stream()
        cases = []
        for doc in docs:
            data = doc.to_dict() if hasattr(doc, "to_dict") else dict(doc)
            data.setdefault("case_id", getattr(doc, "id", data.get("case_id", "")))
            cases.append(data)
        return cases

    db_path = (
        Path(local_db_path)
        if local_db_path is not None
        else (get_base_data_dir() / "cases_local.json")
    )
    local_cases = load_json(db_path)
    return list(local_cases.values())


def search_cases(
    keyword: str = "",
    status: str | None = None,
    body_part: str | None = None,
    created_by: str | None = None,
    assignee: str | None = None,
    unassigned_only: bool = False,
    firestore_client=None,
    local_db_path: Path | None = None,
) -> list[dict]:
    """키워드(case_id, title) 및 상태·부위·등록자·담당자·미배정 조건으로 케이스를 검색·필터링한다."""
    cases = list_cases(firestore_client=firestore_client, local_db_path=local_db_path, created_by=created_by)
    kw = keyword.strip().lower()

    results = []
    for case in cases:
        if kw:
            cid = str(case.get("case_id", "")).lower()
            title = str(case.get("title", "")).lower()
            if kw not in cid and kw not in title:
                continue

        if status and case.get("status") != status:
            continue

        if body_part and str(case.get("body_part", "")).upper() != body_part.strip().upper():
            continue

        if created_by and case.get("created_by") != created_by:
            continue

        if unassigned_only:
            if str(case.get("assignee") or "").strip() != "":
                continue
        elif assignee is not None and assignee != "" and case.get("assignee") != assignee:
            continue

        results.append(case)

    results.sort(key=lambda c: c.get("created_at", ""), reverse=True)
    return results
