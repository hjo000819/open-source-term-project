"""편의용 실행 진입점.

`python app.py`로도 실행할 수 있게 main.py의 main()을 그대로 불러옵니다.
(README와 기존 폴더 구성은 main.py를 기준으로 안내합니다.)
"""
from main import main

if __name__ == "__main__":
    raise SystemExit(main())
