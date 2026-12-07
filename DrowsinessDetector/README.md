# 실시간 졸음·자세 감지 알리미

웹캠 영상에서 MediaPipe로 얼굴과 상체 랜드마크를 추적합니다. 양쪽 눈의 EAR이 낮은 상태가 지속되거나 귀–어깨 선이 크게 기울어진 상태가 지속되면 화면에 경고를 띄우고 2초 간격으로 소리를 냅니다. 영상은 실행 중 메모리에서 처리하며 저장하거나 업로드하지 않습니다.

## 화면 예시

![평상시와 두 경고가 함께 발생한 경우의 화면 예시](assets/example.png)

위 이미지는 정상 상태와 동시 경고를 설명하기 위해 제작한 예시입니다. 실제 웹캠 실행 화면을 촬영하면 이 이미지 옆에 추가할 수 있습니다.

## 설치와 실행

Windows x64와 Python 3.11을 권장합니다. PowerShell에서 이 폴더로 이동해 실행합니다.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe main.py
```

사용 버전은 MediaPipe 0.10.14, OpenCV Contrib 4.10.0.84, NumPy 1.26.4, JAX 및 JAXLib 0.4.35, Protobuf 4.25.8입니다. MediaPipe 0.10.14가 사용하는 OpenCV 패키지와 일치하도록 `opencv-contrib-python`을 사용합니다.

- 창에서 **Q** 또는 **Esc**를 누르면 종료합니다.
- 카메라가 열리지 않으면 카메라 권한을 확인하고, 외장 카메라는 `--camera 1`로 시도합니다.
- `--ear 0.20 --neck 32`처럼 기준을 바꿀 수 있습니다. 소리를 끄려면 `--mute`를 붙입니다.
- 자세를 확인할 때는 귀·어깨가 모두 보이도록 카메라를 비스듬히 배치합니다. 측정 각도는 영상 평면에 투영된 값이라 카메라 위치와 몸 방향에 따라 달라집니다.

## 감지 기준

| 항목 | 기본 조건 |
| --- | --- |
| 눈 감김 | 눈 랜드마크 6개씩으로 계산한 양쪽 EAR 평균이 0.22 미만으로 0.75초 이상 유지 |
| 목 기울기 | 가시성이 높은 쪽의 귀–어깨 선과 화면 위쪽 수직선의 각도가 28° 이상으로 1.2초 이상 유지 |

측정이 끊기면 해당 경고의 지속 시간을 초기화하고 수치를 `--`로 표시합니다. 잠깐 깜빡이는 동작은 눈 감김 경고를 발생시키지 않습니다.

## 코드 구성

- `main.py`는 카메라 입력, 랜드마크 추출 및 경고 조건을 연결합니다.
- `detector/metrics.py`는 EAR과 영상 평면에서의 목 기울기를 계산합니다.
- `detector/state.py`는 경고 조건의 지속 시간을 측정합니다.
- `detector/alert.py`는 경고 배너와 알림음을 처리합니다.

## 참고 자료

- Soukupová, T., & Čech, J. (2016). Real-Time Eye Blink Detection using Facial Landmarks. [논문](https://cmp.felk.cvut.cz/ftp/articles/cech/Soukupova-CVWW-2016.pdf)
- Google MediaPipe. [Holistic Landmarker](https://developers.google.com/edge/mediapipe/solutions/vision/holistic_landmarker)
- OpenCV. [OpenCV-Python Tutorials](https://docs.opencv.org/4.x/d6/d00/tutorial_py_root.html)
