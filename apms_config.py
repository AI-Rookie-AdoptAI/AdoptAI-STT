import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv(Path(__file__).parent / ".env")

API_KEY = os.environ.get("APMS_API_KEY")
if not API_KEY:
    raise RuntimeError(
        "APMS_API_KEY가 설정되지 않았습니다. 프로젝트 루트에 .env 파일을 만들어 주세요."
    )

BASE_URL = "https://apis.data.go.kr/1543061/abandonmentPublicService_v2"

# up_kind_cd: 417000=개, 422400=고양이
UP_KIND_DOG = "417000"
UP_KIND_CAT = "422400"
