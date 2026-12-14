# CT 물리 간격 메타데이터 및 연속 슬라이스 전처리 가이드

## 1. 케이스 간격 메타데이터 스키마 (`cases` 컬렉션)
3차원 다단면 재구성(MPR: 축상·관상·시상면) 및 3D AI 폐 분할 모델의 물리적 비율 보정을 위해 케이스 등록 시 아래 두 필드를 저장합니다.

| 필드명 | 타입 | 설명 | C002 연속 시리즈 기준값 |
| :--- | :--- | :--- | :--- |
| `pixel_spacing_mm` | `list[float]` (`[행, 열]`) | 축상면 픽셀 1칸의 실제 물리 거리(mm) | `[0.7422, 0.7422]` |
| `slice_spacing_mm` | `float` | 연속된 두 슬라이스 중심 간 실제 물리 간격(mm) | `3.0` (`1.0mm × 3장 간격`) |

## 2. DICOM 연속 슬라이스 변환 스크립트 사용법
`scripts/prepare_ct_series.py`를 통해 원본 DICOM 폴더에서 폐 구간 연속 PNG와 `metadata.json`을 생성할 수 있습니다.

- 실행 명령: `uv run python scripts/prepare_ct_series.py --dicom-dir <DICOM_경로> --out-dir <출력_경로> --start 17 --end 248 --step 3`
- 기본 창 설정(Window): `center = -600`, `width = 1500`
- 슬라이스 간격 계산 우선순위: `SpacingBetweenSlices` → 인접 두 장 `ImagePositionPatient[2]` 차이 → `SliceThickness`
