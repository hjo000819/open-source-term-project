# 필터 변환기

박지훈 | 오픈소스 SW 텀프로젝트

JPG나 PNG 사진에 필터를 적용하고 새 이미지로 저장하는 프로그램입니다. 터미널에서 사진 경로, 필터 이름, 저장 경로를 지정해 실행합니다.

![단풍 사진의 원본과 흑백, 블러, 윤곽선 변환 결과](docs/filter-demo.png)

| 필터 | 결과 |
| --- | --- |
| `grayscale` | 명암만 남겨 흑백으로 바꿉니다. |
| `blur` | 가우시안 블러로 사진을 부드럽게 만듭니다. |
| `edges` | 캐니 알고리즘으로 찾아낸 윤곽선을 흰색으로 표시합니다. |

## 설치 및 실행

Python 3.12에서 실행을 확인했습니다. 저장소 최상위 폴더에서 아래 명령을 실행하면 예제 이미지가 변환됩니다.

```sh
cd FilterConverter
python -m pip install -r requirements.txt
python main.py docs/sample.png --filter grayscale --output gray.png
python main.py docs/sample.png --filter blur --output blurred.jpg
python main.py docs/sample.png --filter edges --output edges.png
```

다른 사진을 변환하려면 `docs/sample.png`를 사진 경로로 바꾸면 됩니다. 경로에 공백이 있으면 따옴표로 감싸세요. JPG, JPEG, PNG로 저장할 수 있고, 결과 파일 이름이 이미 있으면 다른 이름을 지정해야 합니다. 투명 PNG를 불러올 때는 RGB 색상만 사용합니다.

## 사용 패키지

| 패키지 | 버전 | 용도 |
| --- | --- | --- |
| `opencv-python-headless` | `4.10.0.84` | 이미지 읽기·저장, 필터 처리 |
| `numpy` | `1.26.4` | 이미지 파일 바이트를 OpenCV에 넘길 배열로 변환 |

## 참고 자료

- [OpenCV 이미지 필터링 문서](https://docs.opencv.org/4.10.0/d4/d13/tutorial_py_filtering.html)
- [OpenCV Canny 윤곽선 검출 문서](https://docs.opencv.org/4.10.0/da/d22/tutorial_py_canny.html)

데모는 예제 사진(`docs/sample.png`)을 변환한 결과입니다. 코드는 [MIT 라이선스](LICENSE)로 배포합니다.
