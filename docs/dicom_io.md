# DICOM 읽기·쓰기 (`modules/dicom_io.py`) 사용 안내

영상은 DICOM만 쓸 수 있어서 PNG 읽기·저장을 모두 없앤다. **앱에서 영상을 읽거나 쓸 때는 반드시 `dicom_io`를 거친다.**

```
DICOM 파일 ──read_dicom──▶ HU (float32) ──apply_window──▶ 8비트 (uint8) ──▶ 필터·ROI·측정·추천 (그대로)
                                   │
                                   └──▶ AI 폐 분할 (HU를 바로 넣음)
```

- 창 계산식은 예전 PNG 변환(`scripts/prepare_ct_series.py`)과 **같다**. 같은 DICOM이면 PNG와 똑같은 배열이 나오므로 필터·지표 실험 수치가 바뀌지 않는다 (`test_window_matches_old_png_conversion_exactly`).
- 8비트 배열은 메모리에서만 쓰고 디스크에는 DICOM만 저장한다.
- 오류는 모두 `DicomError`(`ValueError`의 하위 클래스)이고, 메시지는 화면에 그대로 보여 줘도 되게 썼다.

## 함수 한눈에

| 함수 | 하는 일 |
|---|---|
| `read_dicom(원본)` → `CtSlice` | 경로·bytes·파일 객체를 읽어 `hu`와 촬영 정보(간격, 두께, 위치, 장비, 창)를 돌려줌 |
| `check_upload(bytes)` → `CtSlice` | 업로드 검사: 빈 파일, 20MB 초과, DICOM 아님(PNG 포함), CT 아님, 컬러·여러 장, 4096px 초과, 압축 DICOM |
| `apply_window(hu, center, width)` | HU → uint8. 2차원·3차원 모두 |
| `window_of(case)` | 케이스의 `window_setting`(없으면 기본 폐 창 C -600 / W 1500) |
| `load_image(원본, case)` | 읽기 + 창 적용을 한 번에. **필터·ROI·추천에 넘기는 영상은 이것** |
| `read_series(원본 목록)` → `CtSeries` | 위치(z) 순서로 정렬한 3차원 HU 볼륨. `.spacing()`은 `reslice`가 받는 간격 dict |
| `read_header(원본)` | 영상 없이 헤더만 (빠름) |
| `anonymize(ds, case_id)` | 환자·기관 식별 정보와 개인 태그를 지운 복사본. 이름·ID는 케이스 ID로 |
| `window_to_hu(img, center, width)` | uint8 → HU. 필터 결과를 DICOM으로 저장할 때 |
| `dataset_from_hu(hu, case_id=..., ...)` | HU 배열로 CT DICOM 만들기 (`derived=True`면 처리 결과 표시) |
| `to_bytes(ds)` | 표준 DICOM 파일 bytes |

## 앱에 반영된 곳

| 화면·기능 | 코드 |
|---|---|
| 등록: .dcm 업로드·검증·익명화, 장비·두께·간격 자동 입력, 위치순 번호 | `modules/case_validator.py` (`read_ct_upload`), `modules/case_repository.py` (`register_case_series`) |
| 판독·추천 화면 읽기, 촬영 정보 표시 | `modules/image_source.py`, `views/viewer.py`, `modules/recommendation_ui.py` |
| 처리 결과 DICOM 저장 (원본 검사·위치 이어받음) | `modules/result_image.py` |
| AI: 원본 HU 바로 입력, 3차원 마스크 다시 만들기 | `algorithms/lung_seg.py`, `scripts/build_lung_mask.py` |
| 실험 스크립트 DICOM 입력, 실험용 짝 만들기 | `experiments/*.py`, `scripts/prepare_dicom_pairs.py` |

### DICOM이라서 생긴 판독 기능 (`modules/ct_quant.py`)

| 기능 | 화면 |
|---|---|
| ROI HU 통계: 평균 HU(밀도), 표준편차 HU(잡음)와 필터 전후 변화율 | 판독 상태 줄, 처리 이력 "잡음 (HU)" |
| 폐기종 지표 LAA-950: AI 폐 영역에서 -950 HU 미만 비율 (횡단면은 원본→결과, 관상·시상면은 전체 폐) | AI 폐 분할을 켜면 상태 줄 |
| 촬영 조건: kVp, mAs, CTDIvol, 재구성 커널 | 판독 상태 줄, 추천 화면 |
| 결과·원본 DICOM 내려받기 (다른 DICOM 뷰어에서 원본과 겹쳐 보기) | 처리 이력 아래 |
| 관상·시상면도 진짜 HU (어떤 창이든 값이 잘리지 않음) | 판독 |
| MIP(최대값 투영) 5~30 mm | 판독 오른쪽 "MIP" |
| HU에서 필터 적용 (선택, 기본 꺼짐): 결과도 진짜 HU라 어떤 창이든 잘리지 않고 잡음·LAA를 정확히 잼. Median은 8비트와 결과가 같음 | 판독 "필터 세부 설정" |

예전 PNG로 등록된 케이스는 화면에서 "원본 DICOM으로 다시 등록해 주세요"가 나옵니다.

## 직접 쓸 때 예시

### 초원: 등록 업로드·검증, 처리 결과 DICOM 저장

```python
from modules.dicom_io import DicomError, anonymize, check_upload, dataset_from_hu, to_bytes, window_of, window_to_hu

try:
    s = check_upload(uploaded.getvalue())          # 검사 + HU 변환
except DicomError as e:
    st.error(str(e)); st.stop()

data = to_bytes(anonymize(s.dataset, case_id))      # 저장 전에 꼭 익명화
# data를 .dcm으로 저장. 케이스·슬라이스 정보는 s.info()에서:
# manufacturer, model, body_part, slice_thickness_mm, pixel_spacing_mm, z_mm, instance_number, rows, columns

# 처리 결과 저장 (필터 결과 uint8 → HU → DICOM)
w = window_of(case)
ds = dataset_from_hu(window_to_hu(processed, w["center"], w["width"]), case_id=case_id, derived=True,
                     series_description=f"{algorithm} {params}", pixel_spacing_mm=s.pixel_spacing_mm)
result_bytes = to_bytes(ds)
```

- 여러 장 등록이면 `read_series([f.getvalue() for f in files])`로 순서·간격·크기 일치·중복 위치까지 한 번에 확인된다. 장마다 `check_upload`도 거친다.
- 결과 영상은 창 범위 안에서만 HU로 되돌아간다(창 밖은 원래 잘린 값). 다시 읽어 창을 적용하면 원래 8비트 영상과 최대 1단계 차이.

### 해인: 판독·추천 화면 읽기 교체, 장비·두께·간격 표시

```python
from modules.dicom_io import apply_window, load_image, read_dicom, read_series, window_of

@st.cache_data(show_spinner=False, max_entries=32)
def load_slice(path: str, center: float, width: float):
    return load_image(data_path(path), {"center": center, "width": width})

@st.cache_data(show_spinner=False, max_entries=4)
def load_volume(paths: tuple[str, ...]):
    series = read_series([data_path(p) for p in paths])
    return series.volume, series.spacing()         # HU 볼륨, reslice용 간격

w = window_of(case)
original = load_slice(current["file_path"], w["center"], w["width"])   # Image.open(...) 자리
volume_hu, spacing = load_volume(tuple(s["file_path"] for s in slices))
volume = apply_window(volume_hu, w["center"], w["width"])              # 관상·시상면도 지금 코드 그대로
info = read_dicom(data_path(current["file_path"])).info()              # 장비·두께·간격 표시
```

- `st.cache_data`의 키가 되도록 창 값은 숫자로 넘긴다.
- HU 볼륨은 float32라 512×512 한 장에 1MB다(200장이면 약 200MB). 캐시 `max_entries`를 작게 둔다. 60장 읽기는 약 0.2초.
- 판독 화면 W/L(#133)을 쓰면 `volume_hu`를 바로 써서 HU 표시를 PNG 되돌림 없이 할 수 있다.

### 보명: AI에 HU 바로 입력, 3D 마스크 재계산, 실험 스크립트

```python
from modules.dicom_io import DEFAULT_WINDOW, load_image, read_dicom, read_series

hu = read_dicom(path).hu                 # png_to_hu(img) 대신. 창에 잘리지 않은 진짜 HU
volume_hu = read_series(paths).volume    # 3D 마스크 계산
img = load_image(path, DEFAULT_WINDOW)   # 실험 스크립트의 Image.open(...).convert("L") 자리 → 예전 PNG와 같은 배열
```

- 실험 수치 일치 확인은 스크립트 한 번으로 된다. 모두 같으면 종료 코드 0:

  ```powershell
  uv run python -m scripts.compare_dicom_png --dicom-dir <원본 DICOM 폴더> --png-dir data/demo_pngs --pattern "C002_low_slice_*.png"
  ```

  PNG 이름 끝 번호와 DICOM의 InstanceNumber로 짝짓는다. 번호를 새로 매긴 PNG면 `--by-order`를 붙인다.
- AI 입력은 이제 창에 잘리지 않은 HU라 예전(PNG 되돌림)과 마스크가 조금 다를 수 있다. 이건 정상이고, 일치도(Dice)로 차이를 기록한다.

## 테스트·개발용 가짜 DICOM

실제 환자 자료가 아니라 도형으로 만든 흉부 모형(몸통 40 HU, 좌우 폐 -850 HU, 심장 50 HU, 척추 700 HU)이다.

```python
from modules.dicom_fake import make_series_bytes, make_slice_bytes, phantom_hu

data = make_slice_bytes(size=128, noise=40)          # 업로드 파일처럼 쓰는 bytes 한 장
files = make_series_bytes(8, size=128, shuffle=True)  # 한 시리즈 8장 (순서 섞기 가능)
data = make_slice_bytes(hu=my_array)                  # 원하는 HU 배열로
```

로컬에서 화면을 돌려 볼 파일이 필요하면:

```powershell
uv run python -m scripts.make_fake_dicom --out data/fake_dicom/FAKE001 --slices 20 --size 256
```

만든 `.dcm`을 등록 화면에서 올리면 된다. 모형이라 진단·실험 수치에는 쓰지 않는다.

## 지원하지 않는 것 (오류 메시지가 나옴)

- 압축 DICOM(JPEG 등): 압축하지 않은 DICOM으로 다시 저장해서 올린다. TCIA LDCT 자료는 압축되지 않았다.
- 한 파일에 여러 장(멀티프레임), 컬러 영상, CT가 아닌 검사
