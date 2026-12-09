# DrowsinessDetector — 실시간 졸음 감지 알리미

웹캠으로 **눈 감김(EAR·PERCLOS)** 과 **고개 숙임(머리 자세)** 을 함께 살펴 졸음을 감지하고,
경고음과 화면 플래시로 알려 주는 파이썬 프로그램입니다. 얼굴 영상은 메모리에서만 처리하며
저장하거나 전송하지 않습니다.

| 정상 | 졸음 — 눈 감김 | 졸음 — 고개 숙임 |
| --- | --- | --- |
| ![정상 상태](docs/screenshot_image_front.jpg) | ![눈 감김 경고](docs/screenshot_image_closed.jpg) | ![고개 숙임 경고](docs/screenshot_image_nod.jpg) |

위 이미지는 실제 웹캠으로 찍은 화면이 아니라, 문서·데모용으로 준비한 예시 인물 사진을 입력으로 실행한 결과를 캡처한 것입니다. 사진 속 인물은 실존 인물이 아니며 작성자가 아닙니다.

---

## 1. 프로젝트 개요

장시간 화상 수업, 운전, 야간 작업처럼 집중이 흐트러지기 쉬운 상황에서
**눈이 감기는 것**과 **고개가 떨어지는 것**은 졸음의 가장 이른 신호입니다.
이 프로젝트는 별도 장비 없이 노트북 웹캠만으로 두 신호를 동시에 측정해,

- 졸음이 시작되는 순간을 **0.5초 단위**로 포착하고,
- **어떤 신호(눈 감김 / 고개 숙임 / 둘 다)** 때문에 걸렸는지 보여 주고,
- 세션 동안의 측정값을 **CSV로 남겨** 나중에 돌아볼 수 있게 하는 것

을 목표로 합니다.

### 동작 흐름

```
웹캠 프레임
   │
   ├─ MediaPipe Face Mesh ──▶ 눈 랜드마크 6점 ×2 ──▶ EAR, PERCLOS
   │                     └─▶ 얼굴 랜드마크 12점 ──▶ solvePnP ──▶ pitch / yaw / roll
   │
   ▼
상태 판정 (정상 / 졸음 의심 / 졸음)  ──▶ 경고음 + 화면 플래시
   │
   ▼
CSV 기록 + 종료 요약(경고 횟수, 평균 EAR, 최대 위험도 …)
```

---

## 2. 주요 기능

| 기능 | 설명 |
| --- | --- |
| 눈 감김 감지 | 양쪽 눈의 EAR(Eye Aspect Ratio)과 PERCLOS(최근 60초 중 눈 감은 비율)를 계산 |
| 고개 숙임 감지 | 얼굴 랜드마크 12점과 3D 정준 얼굴 모델로 머리 자세를 풀어 pitch(숙임 각도)를 측정 |
| 두 신호 융합 | 눈 감김·고개 숙임을 각각 점수화하고 OR 결합해 **졸음 위험도 0~100** 표시 |
| 감지 신호 표시 | `눈 감김`, `고개 숙임`, `눈 감김+고개 숙임` 중 무엇으로 걸렸는지 화면·CSV에 기록 |
| 경고 | 경고음(운영체제별 자동 선택) + 화면 테두리/배너 플래시, 3초 쿨다운 |
| 세션 기록 | 프레임별 EAR·PERCLOS·pitch/yaw/roll·위험도·상태를 CSV로 저장, 종료 시 요약 출력 |
| 데모 모드 | 웹캠이 없어도 대본대로 눈 감김·고개 숙임을 재현해 전체 기능 확인 (`--demo`) |
| 이미지 모드 | 사진 한 장을 분석해 결과 이미지 저장 (`--image`) |
| 브라우저 데모 | 설치 없이 웹캠으로 동작하는 `webdemo/index.html` (MediaPipe Tasks JS) |
| 대체 검출기 | MediaPipe 설치가 어려운 환경을 위한 OpenCV Haar 캐스케이드 모드 (`--detector haar`) |

---

## 3. 감지 원리

### 3-1. 눈 감김 — EAR과 PERCLOS

눈꺼풀 위·아래 점 6개로 눈의 세로/가로 비율을 계산합니다.

```
EAR = ( |p2 − p6| + |p3 − p5| ) / ( 2 × |p1 − p4| )
```

눈을 뜨면 0.25~0.35, 감으면 0.10 아래로 떨어집니다. 얼굴 크기나 카메라 거리에
영향을 받지 않는 비율이라 임계값을 하나로 정해 쓸 수 있습니다.
짧은 깜빡임은 경고로 이어지지 않도록 **지속 시간**을 함께 봅니다.

**PERCLOS**는 일정 구간에서 눈을 감고 있던 시간의 비율입니다.
순간적인 눈 감김보다 **누적된 졸음 정도**를 보여 주므로, 위험도 계산과
'졸음 의심' 판단에 사용합니다. 세션 시작 직후에는 표본이 적어 비율이 과장되므로
`perclos_min_seconds`(기본 5초)가 지나기 전까지는 쓰지 않습니다.

### 3-2. 고개 숙임 — 머리 자세(pitch)

1. Face Mesh 랜드마크 중 코끝·콧대·미간·턱·눈가·입꼬리 등 **12점**을 고릅니다.
2. 같은 점들의 3D 좌표를 MediaPipe의 **정준 얼굴 모델**(canonical face model)에서 가져옵니다.
3. 2D 픽셀 좌표와 3D 기준 좌표를 `cv2.solvePnP`로 맞추어 머리 회전 행렬을 구합니다.
4. 회전 행렬에서 얼굴이 향하는 방향 벡터를 뽑아 각도를 계산합니다.

| 값 | 의미 | 범위(예) |
| --- | --- | --- |
| `pitch` | 고개를 숙인 각도 (양수 = 아래로 숙임) | 정면 0°, 깊은 숙임 35~40° |
| `yaw` | 좌우로 돌린 각도 | 좌우 ±30° 이내 |
| `roll` | 두 눈을 잇는 선의 기울기 | 갸우뚱 ±15° |

**정면 보정(캘리브레이션)**: 사람마다 얼굴형과 카메라 위치가 달라 정면일 때의 pitch가
0이 아닐 수 있습니다. 그래서 앱을 켜면 **처음 1.5초 동안의 정면 자세를 기준값으로 저장**하고,
이후에는 그 기준에서 얼마나 더 숙였는지로 판단합니다. `C` 키를 누르면 언제든 다시 보정합니다.

### 3-3. 두 신호의 융합과 위험도

신호별 점수(0~100)를 먼저 만들고, 두 신호를 확률의 OR처럼 합칩니다.

```
눈 점수   = 100 × max( 눈 감김 지속 / 1.5초 ,  PERCLOS / 35% )
고개 점수 = 100 × ( 0.4 × pitch/20°  +  0.6 × 숙임 지속/1.5초 )
위험도    = 100 × ( 1 − (1 − 눈점수/100) × (1 − 고개점수/100) )
```

한쪽만 올라가면 그만큼, 둘 다 올라가면 100에 가깝게 붙습니다.

### 3-4. 상태 판정 규칙

| 상태 | 조건 |
| --- | --- |
| 정상 | 아래 조건에 모두 해당하지 않음 |
| 졸음 의심 | 눈 감김이 0.4초 이상 / PERCLOS 20% 이상 / pitch가 임계의 70% 이상 / 숙임이 임계 시간의 70% 이상 |
| 졸음 | 눈 감김이 1.5초 이상 **또는** 고개 숙임이 1.5초 이상 지속 → 경고음 + 화면 플래시 |

> PERCLOS는 천천히 움직이는 지표라 **그것만으로 경고를 울리지 않습니다.**
> 경고는 "지금 눈이 감겨 있는가 / 지금 고개가 떨어졌는가"로 발생시키고,
> PERCLOS는 위험도와 '졸음 의심' 단계에 반영합니다.

### 3-5. 임계값 튜닝 방법

기본값은 여러 얼굴 사진과 데모 시나리오로 맞춘 값입니다. 자기 환경에 맞추려면:

1. **EAR**: `python main.py --image 내사진_뜬눈.jpg`로 뜬 눈 값을, 감은 눈 사진으로 감은 값을 확인한 뒤
   두 값의 중간을 `ear_threshold`로 정합니다. (측정 예: 뜬 눈 0.35, 감은 눈 0.08 → 권장 0.21)
2. **고개 숙임**: `--no-calibration` 없이 실행해 정면 보정을 마친 뒤, 실제로 고개를 숙여 화면의
   pitch가 몇 도까지 올라가는지 봅니다. 평소 "졸린 자세"에서 20~25°가 나오면 `head_pitch_threshold`를
   그 값의 70~80%로 낮춥니다.
3. **지속 시간**: 예민하면 `eye_drowsy_seconds`·`head_duration`을 1.0초로, 둔하면 2.0초로 조절합니다.
4. **오경보가 잦으면** `pitch_smoothing`을 0.2로 낮춰 각도를 부드럽게 만들고,
   `perclos_suspect`를 올립니다.

설정은 `config.yaml` 또는 명령행 인자로 바꿀 수 있습니다(명령행 우선).

---

## 4. 설치

**Python 3.10 이상**이 필요합니다. (개발·검증: Python 3.12.16 / Windows·macOS·Linux 공통)

```bash
# 1) 가상환경 만들기
python -m venv .venv

# 2-A) Windows (PowerShell)
.\.venv\Scripts\Activate.ps1

# 2-B) macOS / Linux
source .venv/bin/activate

# 3) 패키지 설치
pip install -r requirements.txt
```

### 사용한 패키지와 버전

`requirements.txt`와 동일한 버전입니다.

| 패키지 | 버전 | 용도 |
| --- | --- | --- |
| mediapipe | 0.10.21 | 얼굴 랜드마크 468점 검출 (기본 검출기) |
| opencv-contrib-python | 4.11.0.86 | 영상 입출력, solvePnP 머리 자세, Haar 대체 검출기, 화면 표시 |
| numpy | 1.26.4 | 수치 계산 |
| PyYAML | 6.0.4 | `config.yaml` 설정 로딩 |
| pillow | 13.0.0 | 오버레이 한글 표시 |
| pytest | 9.2.0 | 테스트 |

`pip install` 시 mediapipe가 함께 설치하는 패키지: `protobuf 4.25.9`, `absl-py 2.5.1`,
`matplotlib 3.10.8`, `flatbuffers 25.12.19`, `sounddevice 0.5.6` 등.

> MediaPipe 휠이 없는 환경(예: Python 3.13, ARM 일부)에서는 설치가 실패할 수 있습니다.
> 이때는 Python 3.10~3.12 가상환경을 쓰거나, `--detector haar`로 OpenCV만 사용하는
> 대체 모드로 실행할 수 있습니다(대체 모드는 EAR 근사값만 제공하고 머리 자세는 표시하지 않습니다).

---

## 5. 실행 방법

```bash
# 실시간 감지 (웹캠)
python main.py

# 웹캠이 없을 때: 데모 모드 (대본대로 눈 감김·고개 숙임 재현)
python main.py --demo

# 데모를 창 없이 실행하고 결과만 확인 (서버·자동 검증용)
python main.py --demo --headless --duration 20

# 정지 이미지 한 장 분석 → 결과 이미지 저장
python main.py --image docs/samples/closed.jpg --out result.png

# 옵션 보기
python main.py -h
```

`python app.py`로도 실행됩니다(같은 진입점).

### 실행 중 키

| 키 | 동작 |
| --- | --- |
| `q` / `Esc` | 종료 (종료 시 세션 요약 출력) |
| `c` | 정면 자세 다시 보정 |
| `m` | 경고음 켜기/끄기 |

### 자주 쓰는 인자

| 인자 | 설명 |
| --- | --- |
| `--demo` | 웹캠 없이 데모 실행 |
| `--image 사진` | 이미지 한 장 분석 |
| `--camera 1` | 두 번째 카메라 사용(외장 웹캠) |
| `--detector haar` | OpenCV Haar 대체 검출기 사용 |
| `--ear 0.18` | EAR 임계값 변경 |
| `--pitch 25` | 고개 숙임 각도 임계값(도) 변경 |
| `--head-duration 2.0` | 고개 숙임 지속 시간(초) 변경 |
| `--eye-duration 1.0` | 눈 감김 지속 시간(초) 변경 |
| `--mute` | 경고음 끄기 |
| `--no-calibration` | 정면 자동 보정 끄기 |
| `--log-dir logs` | CSV 저장 폴더 변경 |
| `--snapshot-dir shots` | 경고 순간 화면을 PNG로 저장 |
| `--record alert.mp4` | 실행 화면을 MP4로 저장 |
| `--headless` | 창을 띄우지 않음(데모·이미지 모드와 함께) |

예시:

```bash
# 30초 데모를 돌리면서 경고 순간 3장을 남기기
python main.py --demo --headless --duration 30 \
       --snapshot-dir shots
```

---

## 6. 설정 (`config.yaml`)

```yaml
ear_threshold: 0.21          # 눈 감김 판정 EAR
eye_suspect_seconds: 0.4     # '졸음 의심'이 되는 눈 감김 지속 시간
eye_drowsy_seconds: 1.5      # '졸음' 경고가 되는 눈 감김 지속 시간

perclos_window_seconds: 60.0 # PERCLOS 계산 구간
perclos_min_seconds: 5.0     # 이 시간이 지나기 전에는 PERCLOS를 쓰지 않음
perclos_suspect: 20.0        # %
perclos_drowsy: 35.0         # %

head_pitch_threshold: 20.0   # 고개 숙임 각도(도, 정면 보정 기준)
head_duration: 1.5           # 고개 숙임 지속 시간(초)
head_suspect_ratio: 0.7      # 임계의 70% 이상이면 '졸음 의심'
pitch_smoothing: 0.35        # 각도 지수평활 계수(작을수록 부드러움)
pitch_offset: null           # 정면 보정값. null이면 시작 시 자동 계산
auto_calibrate_seconds: 1.5  # 자동 보정 시간

alarm_enabled: true          # 경고음 사용
alarm_cooldown_seconds: 3.0  # 경고 최소 간격
flash_seconds: 0.8           # 화면 플래시 시간

camera_index: 0
frame_width: 960
frame_height: 720
mirror: true                 # 셀카처럼 좌우 반전
detector: mediapipe          # mediapipe | haar
min_detection_confidence: 0.5

log_dir: logs
log_every_n_frames: 1
```

설정 파일에 없는 항목을 넣으면 오타로 보고 한국어 오류 메시지를 냅니다.

---

## 7. 세션 기록 (CSV)

`logs/session_YYYYmmdd_HHMMSS.csv`에 프레임마다 한 줄씩 저장하고,
같은 이름의 `_summary.txt`에 사람이 읽는 요약을 남깁니다.

| 열 | 의미 |
| --- | --- |
| `timestamp` | 기록 시각 (ISO 8601) |
| `elapsed_s` | 세션 시작 후 경과 시간(초) |
| `ear` | 눈 감김 비율 |
| `eye_closed_s` | 눈을 감은 채로 지난 시간(초) |
| `perclos` | 최근 구간 눈 감김 비율(%) |
| `pitch_deg`, `yaw_deg`, `roll_deg` | 머리 자세(도) |
| `head_down_s` | 고개 숙임 지속 시간(초) |
| `risk` | 졸음 위험도(0~100) |
| `status` | `정상` / `졸음 의심` / `졸음` |
| `signals` | `눈 감김` / `고개 숙임` / `눈 감김+고개 숙임` / `-` |
| `alert_count` | 누적 경고 횟수 |
| `face_found` | 얼굴 검출 여부(1/0) |

종료 시 콘솔 요약 예시:

```
──────────────────────────────────────────────
 세션 요약
──────────────────────────────────────────────
 기록 시간      : 33.97초 (1020줄)
 경고 횟수      : 6회
 평균 EAR       : 0.2194
 최소 EAR       : 0.08
 최대 PERCLOS   : 39.2%
 최대 위험도    : 100
 졸음 시간 비율 : 35.3%
 CSV           : logs/session_20261209_214619.csv
 신호별 경고    : 눈 감김 3회 · 고개 숙임 2회 · 둘 다 1회
 정면 보정값    : +0.0도
──────────────────────────────────────────────
```

---

## 8. 파일 구조

```
DrowsinessDetector/
├── main.py                 # 실행 진입점 (카메라 / 데모 / 이미지 모드)
├── app.py                  # 편의용 진입점 (main.py 호출)
├── config.yaml             # 기본 설정
├── requirements.txt        # 패키지와 버전
├── LICENSE                 # MIT
├── README.md
├── detector/               # 핵심 모듈
│   ├── __init__.py
│   ├── config.py           # 설정 로딩·검증
│   ├── eye.py              # EAR(눈 감김) 계산
│   ├── pose.py             # 머리 자세(pitch/yaw/roll) 추정
│   ├── face.py             # MediaPipe / Haar 검출기
│   ├── monitor.py          # 상태 판정·신호 융합·위험도
│   ├── alert.py            # 경고음
│   ├── recorder.py         # CSV 기록·요약
│   ├── overlay.py          # 화면 상태판(한글)
│   ├── camera.py           # 웹캠 입력
│   └── demo.py             # 데모 시나리오 재현
├── tests/                  # pytest 테스트 54개
│   ├── test_eye.py
│   ├── test_pose.py
│   ├── test_monitor.py
│   ├── test_config.py
│   ├── test_recorder.py
│   └── test_demo.py
├── webdemo/                # 설치 없는 브라우저 데모
│   ├── index.html
│   ├── app.js
│   └── styles.css
└── docs/                   # README용 이미지·샘플
    ├── screenshot_*.jpg / *.png
    └── samples/ (front, closed, nod)
```

---

## 9. 테스트

```bash
python -m pytest -q
```

54개 테스트가 웹캠 없이 다음을 검증합니다.

- EAR 계산(뜬 눈·감은 눈·잘못된 입력)
- 머리 자세: 정준 모델을 알려진 각도로 회전·투영한 뒤 pitch/yaw/roll 복원 오차 ±2° 이내
- 상태 판정: 깜빡임 무시, 눈 감김/고개 숙임/둘 다 경고, 쿨다운, 얼굴 소실 시 초기화, 정면 보정
- 설정 검증, CSV 형식·요약, 데모 모드 전체 실행(헤드리스), 실사 사진 1장 분석

테스트는 실행에 약 4~6초가 걸리며, 마지막 항목은 matplotlib에 포함된 퍼블릭 도메인 인물 사진으로
MediaPipe 검출까지 확인합니다.

---

## 10. 웹캠 없이 확인한 범위

개발 환경에 웹캠이 없어 다음 방법으로 검증했습니다.

| 검증 항목 | 방법 | 결과 |
| --- | --- | --- |
| 눈 감김·고개 숙임 판정, 경고, CSV | `--demo` 대본(정상→깜빡임→눈 감김→고개 숙임→둘 다) | 34초 세션에서 경고 6회(눈 3·고개 2·둘 다 1), CSV 1,020줄 |
| 실제 얼굴 검출·자세 추정 | `--image`로 예시 사진 3장(뜬 눈/감은 눈/고개 숙임) | EAR 0.35 / 0.08 / 0.09, pitch −16.5° / −13.1° / +39.3° |
| 단위 동작 | `python -m pytest` | 54 passed |
| 브라우저 데모 | Chromium에서 데모 모드 및 가상 카메라 입력으로 실행 | 상태·위험도·경고 표시 확인 (아래 11절) |

실제 웹캠에서의 체감 성능(조명, 안경, 카메라 각도)은 사용 환경에서 확인이 필요합니다.
특히 **고개 숙임은 정면 보정이 기준**이므로, 앱을 켠 직후 정면을 잠깐 바라봐 주세요.

---

## 11. 브라우저 데모 (`webdemo/`)

설치 없이 브라우저에서 바로 확인할 수 있는 버전입니다. 같은 규칙(EAR·PERCLOS·pitch 융합)을
JavaScript로 옮겼고, 머리 자세는 MediaPipe Face Landmarker가 주는 **얼굴 변환 행렬**에서 구합니다.

```bash
# 이 폴더에서 정적 서버 실행 후 브라우저로 접속
python -m http.server 8000
# → http://localhost:8000/webdemo/
```

- `카메라 시작`: 웹캠 권한을 허용하면 실시간 감지
- `데모 실행`: 카메라 없이 대본 재생 (`?t=24`처럼 시작 시각을 지정할 수 있음)
- `C` 키: 정면 보정, `M` 키: 소리 켜기/끄기, `CSV 저장`: 세션 기록 내려받기

**외부 의존(인터넷 필요)**

| 자원 | 주소 |
| --- | --- |
| MediaPipe Tasks JS | `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21` |
| WASM 실행 파일 | `https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@0.10.21/wasm` |
| 얼굴 모델 | `https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task` |

![웹 데모 실행 화면](docs/screenshot_webdemo_camera.jpg)

*(브라우저 데모 화면. 실존 인물이 아닌 예시 인물 사진을 가상 카메라 입력으로 넣어 확인한 모습입니다.)*

---

## 12. 참고 자료

- Soukupová, T., & Čech, J. (2016). *Real-Time Eye Blink Detection using Facial Landmarks.*
  CVWW 2016. — EAR 공식과 눈 랜드마크 구성의 근거
  <https://cmp.felk.cvut.cz/ftp/articles/cech/Soukupova-CVWW-2016.pdf>
- Dinges, D. F., & Grace, R. (1998). *PERCLOS: A Valid Psychophysiological Measure of
  Alertness as Assessed by Psychomotor Vigilance.* NHTSA/FHWA. — PERCLOS 개념
  <https://rosap.ntl.bts.gov/view/dot/13408>
- Google AI Edge, *Face Landmarker* (MediaPipe Tasks) — 얼굴 랜드마크 468점, 얼굴 변환 행렬
  <https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker>
- Google AI Edge, *Face Landmarker — Web JavaScript 가이드* — 브라우저 데모 구현
  <https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker/web_js>
- MediaPipe, *Face Mesh 위키 (랜드마크 인덱스 맵)* — 눈꺼풀·얼굴 기준점 번호
  <https://github.com/google-ai-edge/mediapipe/wiki/Face-Mesh>
- MediaPipe, *canonical_face_model.obj* (Apache-2.0) — 머리 자세 계산에 쓰는 3D 기준 좌표
  <https://github.com/google-ai-edge/mediapipe/blob/master/mediapipe/modules/face_geometry/data/canonical_face_model.obj>
- OpenCV, *Camera Calibration and 3D Reconstruction — solvePnP* — 머리 회전 추정
  <https://docs.opencv.org/4.x/d5/d1f/calib3d_solvePnP.html>
- OpenCV, *Cascade Classifier* — Haar 대체 검출기
  <https://docs.opencv.org/4.x/db/d28/tutorial_cascade_classifier.html>

---

## 13. 라이선스

MIT License — Copyright (c) 2026 고서연. 자세한 내용은 [LICENSE](LICENSE)를 참고하세요.

---

## 14. 향후 개선

- 장시간 사용 시 개인별 자동 임계값 학습(사용자의 뜬 눈 EAR 분포를 저장해 임계값 자동 조정)
- 하품·시선 이탈 등 세 번째 신호 추가
- 다중 얼굴 모드(강의실·운전석 동승자) 지원
- 세션 CSV를 그래프로 보여 주는 HTML 리포트 생성
- MediaPipe Tasks(변환 행렬) 기반 자세 추정으로 이전해 브라우저 데모와 수치 일치
- 야간·역광 환경을 위한 프레임 밝기 자동 보정
