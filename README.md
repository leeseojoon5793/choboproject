# 교육용 웹 PACS: 저선량 흉부 CT 영상 품질 향상

전북대학교 초급프로젝트(AIX-PBL) 4인 팀 프로젝트입니다.
저선량 흉부 CT 영상을 웹에서 등록·조회하고, 노이즈 제거·대비 향상 알고리즘을 적용해 처리 전후를 비교하며, 사전학습 AI 모델로 폐 영역을 분할해 결과를 화면에 표시하는 교육용 PACS 프로토타입입니다.

> 이 프로그램은 수업용 프로토타입이며 진단 목적으로 사용할 수 없습니다. 실제 환자 정보는 다루지 않고 공개 데이터셋만 사용합니다.

- 배포 주소: http://s.jedutools.io:50216

## 주요 기능

| 기능 | 설명 |
|---|---|
| 로그인·역할 | Firebase 이메일 로그인, 역할(등록 담당·검토 담당·관리 담당)별 권한 |
| 케이스 등록·검색 | 저선량 CT DICOM 시리즈 업로드(촬영 정보 자동 입력·위치순 정렬·익명화), 제목·상태·담당자 조건 검색 |
| 검토 워크리스트 | 케이스 표, 상태별 개수, 검색·상태·담당 필터, 선택한 케이스의 상세·상태 변경·메모·이력 |
| 상태 관리 | 접수 → 배정 → 검토 중 → 완료/재검토 요청, 변경 이력(`status_logs`) 기록 |
| 영상 판독 | 원본·결과 나란히 비교, 영상 모서리 정보 표시, 마우스로 ROI 지정, 처리 결과 저장과 처리 이력 |
| 영상 처리 | Median·Bilateral·Gaussian 필터, CLAHE, Canny, Otsu 이진화 |
| 화질 지표 | ROI 기반 잡음 감소율·대비 보존율(정답 영상 없이 계산), 검증용 PSNR |
| 필터 추천 (팀 특화 기능) | 정답 영상 없이 잡음 감소와 경계 보존 점수로 필터 후보 9개를 비교해 추천, 평평한 영역 ROI 자동 탐색 |
| AI 폐 분할 | 사전학습 모델(lungmask U-net R231)로 좌·우 폐를 찾아 윤곽선과 면적 표시 |

## 영상 판독 화면

![영상 판독 화면](docs/viewer.png)

상단 메뉴의 **영상 판독**을 누르거나, 케이스 목록에서 **영상 보기**, 필터 추천에서 **이 설정으로 영상 판독**을 누르면 열립니다. 목록·추천에서 들어오면 고른 케이스가 미리 선택됩니다. 왼쪽에 영상, 영상 바로 아래에 슬라이스 이동·시네·상태 줄, 오른쪽에 조작 칸이 있습니다. 영상은 등록한 DICOM에서 바로 읽습니다.

### 케이스와 단면

- **케이스**: 오른쪽 맨 위에서 고릅니다. 내 역할로 볼 수 있는 케이스만 나옵니다.
- **단면**: 횡단면·관상면·시상면 중에서 고릅니다.
  - 관상·시상면은 간격 정보(픽셀 간격, 슬라이스 간격)가 있는 연속 시리즈에서만 열립니다. 간격 정보가 없는 케이스는 횡단면만 볼 수 있습니다.
  - 관상·시상면은 횡단면 슬라이스의 HU를 쌓은 뒤 간격 비율대로 늘려 만든 화면입니다. 예를 들어 C002-SERIES(78장, 3 mm 간격)는 512×315 크기로 보입니다.
- **처음 위치**: 횡단면과 관상면은 가운데, 시상면은 폐가 보이는 너비 1/3 지점에서 시작합니다.

### 화면 배치와 영상 정보

- **화면 (1×2 / 1×1)**: **비교**는 원본과 필터 결과를 나란히 보여 주고, **원본**과 **결과**는 한 장만 크게 보여 줍니다. 비교 화면에서는 두 칸의 확대·이동이 같이 움직입니다.
- **영상 네 모서리**: PACS처럼 영상 위에 정보를 표시합니다. 환자 정보는 쓰지 않고 케이스 ID만 씁니다.

  | 위치 | 원본 칸 | 결과 칸 |
  |---|---|---|
  | 왼쪽 위 | 케이스 ID, 제목, 부위·슬라이스 두께 | 필터 이름과 설정 |
  | 오른쪽 위 | 위치(예: `Img 40/78`, `관상면 257/512`)와 `원본` (MIP면 `MIP 10 mm`) | 위치와 `처리 결과` (HU에서 처리하면 `처리 결과 (HU)`) |
  | 왼쪽 아래 | 영상 크기, AI를 켜면 AI 범례 | AI를 켜면 AI 범례 |
  | 오른쪽 아래 | 지금 화면 창(예: `W 1500 / C -600`). 저장 창과 다르면 `W 1800 / C 400 (표시)`, 흑백 반전이면 `· 반전` | ROI를 지정하면 잡음 변화(예: `잡음 195.2 → 76.1 HU`), Otsu면 임계값 |

  관상·시상면의 비교 화면은 칸 높이가 낮아서 글자가 폐를 덮지 않도록 줄여 씁니다. 원본 칸 왼쪽 위에는 케이스 ID만 쓰고, AI 범례는 영상 아래 상태 줄로 옮깁니다. 결과 칸에는 "3D AI 결과는 원본 칸에만 표시"가 나옵니다.

- **마우스 HU 표시**: 영상 위에 마우스를 올리면 그 픽셀의 위치와 HU 값이 나옵니다. Otsu 결과 칸은 HU가 아니라 0/255 값이 나옵니다.
- **확대·이동**: 영상 위에서 마우스 휠로 확대·축소하고, 더블클릭하면 처음 크기로 돌아갑니다. 영상 오른쪽 위에 마우스를 올리면 나오는 도구 막대에서 이동·확대 도구를 고를 수 있습니다.

### 촬영 정보 (DICOM 헤더)

횡단면에서는 영상 아래 상태 줄 맨 앞에 지금 슬라이스의 DICOM 헤더 정보가 나옵니다: 장비(제조사·모델), 슬라이스 두께, 픽셀 간격, 위치(mm), 관전압(kVp), mAs, CTDIvol, 재구성 커널. 헤더에 없는 값은 빠집니다.

### 밝기·대비 (W/L)

오른쪽 **밝기·대비 (W/L)**에서 화면의 창을 바꿉니다. 화면 색 범위만 바꾸고 필터·ROI 통계·화질 지표·저장 결과에는 영향이 없습니다.

| 프리셋 | 창 (C / W, HU) | 단축키 |
|---|---|---|
| 저장 창 | 케이스에 저장된 창 (기본 -600 / 1500) | 1 |
| 폐 | -600 / 1500 | 2 |
| 종격동 | 40 / 400 | 3 |
| 뼈 | 400 / 1800 | 4 |

- **창 중심 C**(-1500~1500)와 **창 너비 W**(10~4000) 슬라이더로 직접 맞출 수도 있고, **흑백 반전**을 켤 수 있습니다.
- 같은 케이스 안에서는 슬라이스·단면을 옮겨도 창이 유지되고, 케이스를 바꾸면 저장 창으로 돌아갑니다.
- 원본(횡단·관상·시상면)은 DICOM의 HU를 그대로 그려 어떤 창으로 바꿔도 제대로 보입니다. 필터 결과는 저장 창 범위로 계산해서 그 밖은 흰색·검은색으로만 보입니다(아래 "HU에서 필터 적용"을 켜면 결과도 HU로 계산).

### 슬라이스 이동과 단축키

- 영상 바로 아래의 슬라이더를 끌거나, 양옆 버튼으로 넘깁니다: `Home`(처음) · `◀ ↑`(이전) · `▶ ↓`(다음) · `End`(끝). 처음·끝에서는 해당 버튼이 꺼집니다.

| 키 | 동작 |
|---|---|
| ↑ / ↓ | 이전 / 다음 슬라이스 |
| Home / End | 처음 / 끝 슬라이스 |
| 1 ~ 4 | 창 프리셋 (저장 창·폐·종격동·뼈) |
| n / p | 시네 플레이어를 누른 뒤 다음 / 이전 프레임 |

### 시네 재생

- 슬라이더 아래 **시네 재생**을 켜면 영상 자리에서 원본을 연속으로 넘겨 보는 플레이어가 나옵니다. 필터 결과는 재생하지 않고, 지금 화면의 창·흑백 반전을 그대로 씁니다.
- 지금 보고 있는 슬라이스에서 시작합니다. 횡단면은 모든 장을, 관상·시상면은 4장 간격으로 고른 단면을 재생합니다. 재생 속도는 5~20 fps에서 고릅니다.
- 플레이어에서 멈추거나 막대로 넘기면 슬라이스 위치도 그 장으로 옮겨집니다. 멈춘 장면에서 시네를 끄면 그 슬라이스부터 이어서 봅니다.
- 재생 중에는 ROI·길이 측정을 쉽니다.

### 필터

- **필터**에서 Median·Bilateral·Gaussian, Otsu 이진화 중 하나를 고르고, **필터 세부 설정**에서 크기 같은 값을 바꿉니다. 바꾸면 결과 칸이 바로 다시 계산됩니다.
- **HU에서 필터 적용 (정밀)**: 필터 세부 설정에서 켜면, 창으로 자르기 전의 DICOM HU에 바로 필터를 적용합니다(Median·Bilateral·Gaussian만). 결과도 진짜 HU라 어떤 창으로 봐도 잘리지 않고 잡음·LAA-950을 정확히 잽니다. 기본은 꺼져 있고, 끄면 실험(PSNR 등)과 같은 8비트 처리입니다.
- Otsu 이진화 결과는 검은색·흰색 두 값뿐이라 ROI 통계와 AI 분할을 쓰지 않고, 결과 칸 오른쪽 아래에 Otsu 임계값을 표시합니다.
- **필터 추천에서 넘어오기**: 필터 추천 화면의 **이 설정으로 영상 판독**을 누르면 추천된 필터와 세부 설정이 그대로 들어간 채로 열리고, 등록 케이스로 추천했으면 같은 케이스·슬라이스가 횡단면으로 열립니다. 적용한 내용은 알림으로 잠깐 나옵니다.

### ROI와 길이 측정

오른쪽 **마우스**에서 영상 위 드래그로 할 일을 고릅니다.

- **ROI 선택**: 영상 위에서 사각형을 끌면 ROI가 지정되고, 노란 사각형으로 표시됩니다. 처음 열었을 때는 ROI가 없습니다.
  - **ROI 직접 입력 (픽셀)**에서 시작 위치와 폭·높이를 숫자로 넣을 수도 있습니다.
  - **자동 ROI (평탄 영역)**는 밝기 변화가 적은 영역을 찾아 ROI로 지정합니다. 찾지 못하면 이유가 나옵니다.
  - **ROI 지우기**로 지정을 풀 수 있습니다. 케이스나 단면을 바꾸면 ROI가 풀리고, 같은 단면에서 슬라이스만 넘기면 유지됩니다.
  - **ROI HU 통계**: ROI가 있으면 영상 아래 상태 줄에 ROI 크기·위치와 원본 → 결과의 평균 HU(밀도), 표준편차 HU(잡음)와 잡음 변화율이 나옵니다(예: `평균 -93 → -102 HU · 잡음(SD) 195.2 → 76.1 HU (-61%)`). **ROI 밝기 분포**에서 히스토그램을 볼 수 있습니다.
- **길이 측정**: 영상 위에서 시작점부터 끝점까지 끌면 두 점 사이의 길이가 선과 함께 표시되고, 상태 줄에도 나옵니다. 간격 정보가 있는 케이스는 mm, 없으면 픽셀(px)로 나옵니다. 다른 슬라이스나 단면으로 넘어가면 지워집니다.

### MIP (최대값 투영)

- 횡단면에서 오른쪽 **MIP (최대값 투영)**의 두께를 5·10·15·20·30 mm 중에서 고르면, 지금 슬라이스를 가운데로 그 두께 안의 슬라이스에서 픽셀마다 가장 큰 HU만 남긴 영상을 보여 줍니다. 결절·혈관이 이어져 보여 찾기 쉽습니다.
- 슬라이스 간격이 있는 연속 시리즈에서만 쓸 수 있고, 보기용이라 AI 분할과 결과 저장은 꺼집니다.

### AI 폐 분할

- **AI 폐 분할**을 켜면 좌·우 폐 윤곽선을 그립니다. 오른쪽 폐는 하늘색, 왼쪽 폐는 주황색이고(영상에서는 오른쪽 폐가 왼쪽에 보임), AI 범례에 각 폐의 크기가 나옵니다.
- 크기 단위: 간격 정보가 있으면 횡단면은 지금 슬라이스의 폐 면적(cm²), 관상·시상면은 3D 결과 전체의 폐 부피(L)입니다. 간격 정보가 없으면 픽셀 수(px)입니다.
- **횡단면**: 원본은 DICOM의 HU를 그대로, 필터 결과는 HU로 되돌려 모델에 넣어 두 칸에 모두 그립니다. 추론 시간은 상태 줄에 나옵니다. 같은 영상은 다시 계산하지 않습니다.
- **관상·시상면**: 시리즈 전체를 미리 분할해 저장한 3D 결과(`data/lung_masks/<케이스 ID>.npy`)를 지금 단면으로 잘라 원본 칸에만 그립니다. 저장된 결과가 없으면 체크박스가 꺼지고 안내가 나옵니다.
- **폐기종 지표 LAA-950**: AI를 켜면 상태 줄에 폐 영역 안에서 -950 HU 미만인 비율이 나옵니다. 횡단면은 원본 → 결과(예: `LAA-950 12.3% → 4.1%`), 관상·시상면은 3D 결과 전체 폐의 값(오른쪽·왼쪽 포함)입니다. 저선량 잡음 때문에 부풀려진 값을 필터가 얼마나 되돌리는지 볼 수 있습니다.
- torch를 설치하지 않은 환경(`--no-group ai`)에서는 횡단면 AI 체크박스가 꺼집니다.

### 결과 저장과 처리 이력

- **이 결과 저장**은 횡단면에서만 쓸 수 있습니다. 필터 결과를 DICOM으로 저장하고, 필터 설정·ROI·지표(ROI HU 통계, LAA-950 포함)를 처리 이력으로 남깁니다. "HU에서 필터 적용"을 켰으면 HU 결과를 그대로 저장합니다. Otsu가 아닌 필터는 ROI를 먼저 지정해야 저장 버튼이 켜집니다.
- 관상·시상면과 MIP는 저장하지 않습니다. 버튼이 꺼지고 안내가 나옵니다.
- 편집 권한이 없는 케이스는 "보기만 할 수 있습니다"라고 나오고 저장 버튼이 없습니다.
- 화면 맨 아래 **처리 이력**에 지금 보는 횡단면 슬라이스에 저장된 기록(시각, 필터, 설정, ROI, 처리 방식(HU/8비트), 결과 표준편차, 잡음 (HU), LAA-950 (%), 실행자)이 나옵니다.
- **DICOM으로 받기**: 처리 이력 아래 **결과 DICOM 받기**에서 저장한 결과를 골라 내려받을 수 있습니다. 원본과 같은 검사·위치로 저장돼 다른 DICOM 뷰어(3D Slicer 등)에서 원본과 겹쳐 볼 수 있습니다. **원본 슬라이스 DICOM 받기**로 등록할 때 환자 정보를 지운 원본도 받을 수 있습니다.

## 데이터

- 출처: The Cancer Imaging Archive(TCIA), *Low Dose CT Image and Projection Data (LDCT-and-Projection-data)*, Version 8
- DOI: https://doi.org/10.7937/9npb-2637
- 라이선스: 흉부·간(복부) 영상은 CC BY 4.0. 두부 영상은 NIH 통제 접근 대상이라 사용하지 않습니다.
- 사용 범위: 흉부 케이스 C002·C004·C012. 장비는 Siemens SOMATOM Definition Flash(C002)와 SOMATOM Definition AS+(C004·C012), 두께 1.5 mm, 커널 B50f입니다. 흉부 저선량 영상은 일반 선량의 10% 수준입니다.
- C001은 TCIA에 저선량 영상이 없어(투영 원자료만 있음) 사용하지 않습니다.
- 앱은 DICOM만 저장·사용합니다. 모든 영상 읽기·쓰기는 `modules/dicom_io.py` 하나를 거칩니다 ([사용 안내](docs/dicom_io.md)).
- 처리: DICOM → CT 값(HU) 변환(RescaleSlope·RescaleIntercept) → 메모리에서 창 설정(center -600, width 1500) → 8비트 영상. 창 계산식이 예전 PNG 변환과 같아 필터·지표 실험 수치가 그대로입니다.
- 원본 DICOM과 변환 영상은 용량 때문에 레포에 올리지 않습니다(`.gitignore`의 `raw_dicom/`, `processed_ct/`, `data/`).
- 일반 선량 영상은 실험(PSNR·Otsu·화질 지표·AI 분할 일치도)에서만 사용하고, 앱 DB에는 저장하지 않습니다.

### 인용과 사사

데이터 인용:

```
McCollough, C., Chen, B., Holmes III, D., Duan, X., Yu, Z., Yu, L., Leng, S., Fletcher, J. (2020). Low Dose CT Image and Projection Data (LDCT-and-Projection-data) (Version 8) [dataset]. The Cancer Imaging Archive. https://doi.org/10.7937/9npb-2637
```

사사: 이 프로젝트에서 사용한 데이터는 National Institute of Biomedical Imaging and Bioengineering의 연구비 EB017095, EB017185(Cynthia McCollough, PI) 지원으로 만들어졌습니다.

권장 논문 인용:

```
Moen, T. R., Chen, B., Holmes, D. R., III, Duan, X., Yu, Z., Yu, L., Leng, S., Fletcher, J. G., & McCollough, C. H. (2020). Low dose CT image and projection dataset. Medical Physics. https://doi.org/10.1002/mp.14594
```

## AI 폐 분할

| 항목 | 내용 |
|---|---|
| Task | 분할(Segmentation): 흉부 CT 횡단면에서 좌·우 폐 영역 찾기 |
| 모델 | lungmask U-net(R231), 사전학습 모델 (직접 학습하지 않음) |
| 출처 | Hofmanninger, J. 외 (2020). Automatic lung segmentation in routine imaging is primarily a data diversity problem, not a methodology problem. *European Radiology Experimental* 4, 50. https://doi.org/10.1186/s41747-020-00173-2 |
| 코드·라이선스 | https://github.com/JoHof/lungmask (Apache-2.0) |
| 입력 | 원본은 DICOM의 HU를 창에 자르지 않고 그대로 넣음. 필터 결과(8비트)는 케이스 창 기준으로 HU로 되돌려 넣음 |
| 출력 | 픽셀마다 0 배경, 1 오른쪽 폐, 2 왼쪽 폐 (영상에서는 오른쪽 폐가 왼쪽에 보임) |
| 코드 위치 | `algorithms/lung_seg.py` (`segment_lungs_hu`, `segment_lungs`, `segment_volume`, `mask_agreement`) · 3차원 마스크: `uv run python -m scripts.build_lung_mask --case C002` |

- 첫 실행 때 모델 가중치(약 119MB)를 내려받아 사용자 폴더(`.cache/torch`)에 저장합니다. 이후에는 다시 받지 않습니다.
- CPU만으로 장당 약 0.5~0.8초 걸립니다. 서버를 재시작한 뒤 처음 한 번은 모델을 불러오느라 몇 초 더 걸립니다.
- 평가: 데이터셋에 폐 정답 마스크가 없어, 같은 위치 일반 선량 영상의 모델 결과를 기준으로 저선량·필터 적용 결과와의 Dice와 불일치 픽셀 수를 비교합니다. 이 값은 정답 정확도가 아니라 **일반 선량 기준 일치도**입니다.

## 기술 스택

- Python 3.12, [uv](https://docs.astral.sh/uv/) (패키지 관리)
- Streamlit (웹 화면)
- OpenCV, NumPy (영상 처리), Plotly (영상 뷰어)
- PyTorch(CPU), lungmask (AI 폐 분할)
- Firebase Authentication, Cloud Firestore (로그인, 데이터 저장)
- pytest (테스트)
- JCloud Ubuntu 서버 + systemd (배포)

## 폴더 구조

```
app.py            메인 화면
views/            등록·판독 화면 (app.py의 st.navigation에 등록)
modules/          로그인, 권한, 케이스 저장·검색, 상태 변경, ROI
algorithms/       필터, CLAHE, Canny, Otsu, 화질 지표, 필터 추천, 자동 ROI, AI 폐 분할
experiments/      필터 비교 실험 스크립트 (일반 선량 영상 사용)
tests/            pytest 테스트
```

## 로컬 실행 (Windows PowerShell)

1. uv 설치 (처음 한 번)
   ```
   powershell -ExecutionPolicy ByPass -c "irm https://astral.sh/uv/install.ps1 | iex"
   ```
2. 레포 받기
   ```
   git clone https://github.com/leeseojoon5793/choboproject.git
   cd choboproject
   ```
3. 패키지 설치와 실행
   ```
   uv sync
   uv run streamlit run app.py
   ```
   `uv sync`는 AI 패키지(torch, lungmask)까지 설치해서 약 1GB를 받습니다. Windows와 Linux에서는 CPU 전용 torch를 받도록 `pyproject.toml`에 설정되어 있습니다.

### Firebase 없이 실행 (개발 모드)

`.streamlit/secrets.toml`이 없는 PC에서는 환경변수 `CHOBO_DEV_LOGIN=1`을 켜고 실행하면 **개발 모드(가짜 로그인)**가 됩니다. 비밀번호 없이 역할만 골라 로그인하고, 데이터는 `data/` 폴더의 JSON 파일에 저장됩니다. 로그인하면 모든 화면 위에 개발 모드 경고가 보입니다.

```
$env:CHOBO_DEV_LOGIN = "1"
uv run streamlit run app.py
```

macOS·Linux 터미널에서는 `CHOBO_DEV_LOGIN=1 uv run streamlit run app.py`로 실행합니다.

이 환경변수 없이 `secrets.toml`도 없으면 로그인 화면에 설정 안내만 나오고 로그인할 수 없습니다. 서버에 설정 파일이 빠진 채 배포돼도 비밀번호 없는 로그인이 열리지 않게 하기 위해서입니다. **서버에서는 이 환경변수를 켜지 마세요.**

### torch를 설치할 수 없는 환경 (예: macOS 13)

최신 torch는 macOS 14 이상만 지원합니다. 이 경우 AI 패키지를 빼고 설치합니다. AI 폐 분할 체크박스만 꺼지고 나머지 기능은 그대로 동작합니다.

```
uv sync --no-group ai
uv run --no-group ai streamlit run app.py
uv run --no-group ai pytest
```

## Firebase 연결

Firebase 로그인과 Firestore를 쓰려면 `.streamlit/secrets.toml`을 만듭니다.

```toml
firebase_api_key = "Firebase 웹 API 키"
service_account_path = "서비스 계정 키 JSON 파일 경로"
data_dir = "업로드 영상을 저장할 폴더 (생략하면 data/)"
```

- `secrets.toml`과 서비스 계정 키 파일은 **절대 커밋하지 않습니다.** `secrets.toml`은 `.gitignore`에 포함되어 있고, 키 파일은 레포 폴더 밖에 둡니다.
- 키와 테스트 계정 정보는 팀 내부로만 공유합니다.

### Firestore 컬렉션

| 컬렉션 | 내용 |
|---|---|
| `users` | 문서 ID = uid, 이메일, 역할 |
| `cases` | 케이스 정보, 상태, 등록자, 검토 담당, 영상 폴더 경로 |
| `images` | 슬라이스별 파일 경로(상대 경로), 슬라이스 번호 |
| `process_logs` | 알고리즘, 파라미터, ROI, 결과 경로, 지표 |
| `memos` | 검토 메모·소견·품질 점검 사유 (수정 없이 추가만) |
| `status_logs` | 상태 변경 이력 (이전 상태, 다음 상태, 변경자, 사유) |

시간은 UTC `YYYY-MM-DDTHH:MM:SSZ` 형식, 파일 경로는 `data_dir` 기준 상대 경로로 저장합니다.

## 역할과 상태 변경 권한

| 변경 | 할 수 있는 역할 |
|---|---|
| 접수 → 배정 | 관리 담당 (검토 담당 지정 필수) |
| 배정 → 검토 중 | 배정된 검토 담당 |
| 검토 중 → 완료 | 배정된 검토 담당 |
| 검토 중 → 재검토 요청 | 배정된 검토 담당 (사유 필수) |
| 재검토 요청 → 접수 | 등록한 등록 담당, 관리자 |
| 완료 → 검토 중 | 관리 담당 |

조회는 등록 담당은 본인이 등록한 케이스만, 검토 담당과 관리 담당은 전체 케이스를 볼 수 있습니다.

## 테스트

```
uv run pytest
```

AI 관련 테스트는 실제 모델 대신 가짜 모델을 끼워서 입출력 형식만 확인하므로, 모델을 내려받지 않고 실행됩니다.

## 실험

일반 선량 영상과 짝지은 저선량 DICOM으로 필터를 비교합니다. 짝 파일은 `uv run python -m scripts.prepare_dicom_pairs --low-dir <저선량> --full-dir <일반 선량> --out data/demo_dicom --case C002 --instances <번호...>`로 만듭니다. 영상은 `data/` 아래에 두고 레포에 올리지 않습니다. 레포 폴더에서 실행합니다.

| 실험 | 실행 |
|---|---|
| PSNR 비교 | `uv run python -m experiments.psnr_filters data/demo_dicom` |
| 폐기종 지표 LAA-950 (저선량 잡음이 부풀린 값을 필터가 얼마나 되돌리는지) | `uv run python -m experiments.laa_filters data/demo_dicom` |
| Otsu 이진화 비교 (Dice·다른 픽셀·덩어리 수) | `uv run python -m experiments.otsu_filters data/demo_dicom` |
| 화질 지표 (잡음 감소율·경계 보존율) | `uv run python -m experiments.quality_filters data/demo_dicom experiments/quality_rois.json` |

## 서버 배포

JCloud Ubuntu 인스턴스에서 systemd 서비스(`choboproject`)로 Streamlit을 8080 포트에 실행합니다. 서버는 **main 브랜치**를 반영합니다(v1.0.0부터. 그 전에는 develop).

develop → main 릴리스 PR이 머지되면 서버에서 아래 명령으로 반영합니다.

```
cd ~/choboproject
git pull
uv sync
sudo systemctl restart choboproject
```

서버 디스크가 8.7GB라 AI 패키지(약 1.5GB)를 설치한 뒤 남은 공간을 `df -h ~`로 확인합니다.

상태 확인과 로그:

```
sudo systemctl status choboproject --no-pager
journalctl -u choboproject -n 50 --no-pager
```

## 협업 규칙

- 브랜치: Gitflow (`main` / `develop` / `feature/*`). `main`과 `develop`에 직접 커밋하지 않습니다.
- 작업 순서: Issue 생성 → `feature/*` 브랜치 → PR(develop 대상) → 리뷰어 Approve → PR 작성자가 머지 → 브랜치 삭제
- 릴리스: Issue 생성 → develop → main PR → 리뷰어 Approve → 머지 커밋으로 머지(develop 브랜치는 지우지 않음) → main에 `vX.Y.Z` 태그 → 서버 배포
- 커밋 메시지: `feat`, `fix`, `docs`, `style`, `refactor`, `test`, `chore` + 한 줄 설명 + Issue 번호
  예) `feat: 역할별 케이스 상태 변경 화면 추가 (#30)`

## 팀원과 역할

| 역할 | 담당 | 팀원 |
|---|---|---|
| A | 인증·권한·배포, 팀장 | 이서준 |
| B | 케이스 등록·저장·검색 | 김초원 |
| C | 영상 처리 알고리즘·ROI·화질 지표·뷰어 화면 | 배해인 |
| D | 케이스 목록·알고리즘 추천 화면 | 백보명 |