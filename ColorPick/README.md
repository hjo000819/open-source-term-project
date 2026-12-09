# ColorPick — Image Color Palette Extractor

ColorPick은 이미지에서 색상 팔레트를 추출하는 Python 오픈소스 프로젝트. OpenCV의 K-Means와 HSV 기반 색상 그룹 분석을 사용.

## 개발자
- 202534985 조현주

## 실행 화면

### 초기 화면
![ColorPick 초기 화면](PNG/main.png)

### 색상 추출 결과
![ColorPick 분석 결과](PNG/result.png)

## 주요 기능
- JPG, PNG, WebP 이미지 업로드
- K-Means 대표 색상 2~10개 추출
- 색상 개수를 정하지 않는 HSV 기반 전체 색상 계열 분석
- HEX, RGB, 색상별 근사 비율 표시
- 색상 팔레트 PNG 및 CSV 다운로드

## 설치 및 실행 (Python 3.10~3.11 권장)
```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
streamlit run app.py
```

## 테스트
```bash
python -m unittest discover -s tests -v
```

## 알고리즘
K-Means 모드는 이미지를 최대 320px로 축소한 뒤 RGB 픽셀을 군집화하여 중심색과 비율을 계산합니다. 자동 분석 모드는 HSV의 색조(18구간), 채도(2구간), 밝기(2구간)로 픽셀을 묶고, 무채색은 별도 처리합니다. 이미지의 0.08% 미만인 색상 그룹은 제외하므로 모든 개별 RGB 색상을 열거하지는 않습니다.

## 구성
- `app.py`: Streamlit UI
- `colorpick/palette.py`: 색상 추출 및 팔레트 PNG 생성
- `tests/test_palette.py`: 단위 테스트
- `requirements.txt`: 설치 패키지와 버전

## 패키지
- Streamlit 1.41.1
- opencv-python-headless 4.10.0.84
- NumPy 1.26.4
- Pillow 11.1.0

## 참고 자료
- [OpenCV K-Means](https://docs.opencv.org/4.x/d1/d5c/tutorial_py_kmeans_opencv.html)
- [Streamlit documentation](https://docs.streamlit.io/)
- [Pillow documentation](https://pillow.readthedocs.io/)

## 라이선스
MIT (LICENSE 참고)
