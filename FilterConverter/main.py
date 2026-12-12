"""Apply a filter to a JPEG or PNG image and save the result."""

import argparse
from pathlib import Path

import cv2
import numpy as np

from filters import FILTERS


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def read_image(path):
    if path.suffix.lower() not in IMAGE_EXTENSIONS:
        raise ValueError("입력 파일은 JPG 또는 PNG여야 합니다.")

    data = path.read_bytes()
    if not data:
        raise ValueError(f"빈 이미지 파일입니다. ({path})")

    image = cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"이미지를 읽을 수 없습니다. 파일을 확인하세요. ({path})")
    return image


def save_image(path, image):
    extension = path.suffix.lower()
    if extension not in IMAGE_EXTENSIONS:
        raise ValueError("저장 경로의 확장자는 .jpg, .jpeg, .png 중 하나여야 합니다.")

    success, encoded = cv2.imencode(extension, image)
    if not success:
        raise ValueError(f"이미지를 저장 형식으로 변환할 수 없습니다. ({path})")

    with path.open("xb") as output:
        output.write(encoded.tobytes())


def main():
    parser = argparse.ArgumentParser(description="사진에 필터를 적용하고 결과를 저장합니다.")
    parser.add_argument("input", type=Path, help="원본 사진 경로")
    parser.add_argument("--filter", choices=FILTERS, required=True, help="적용할 필터")
    parser.add_argument("--output", type=Path, required=True, help="결과를 저장할 경로")
    args = parser.parse_args()

    try:
        image = read_image(args.input)
        save_image(args.output, FILTERS[args.filter](image))
    except FileExistsError:
        parser.exit(1, f"오류: 같은 이름의 결과 파일이 이미 있습니다. ({args.output})\n")
    except (OSError, ValueError, cv2.error) as error:
        parser.exit(1, f"오류: {error}\n")

    print(f"저장 완료: {args.output}")


if __name__ == "__main__":
    main()
