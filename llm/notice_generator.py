"""Gemini (Vertex AI) 기반 플랫폼별 입양 공고문 생성."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.oauth2 import service_account
from pydantic import ValidationError

from llm.config import DEFAULT_LOCATION, VERTEX_SCOPES, resolve_model_name
from models.slots import AdoptionNoticeSlots, ContactMethod, ContactMethodType


def format_contact_methods(contact_methods: list[ContactMethod], *, english: bool = False) -> str:
    """contact_methods를 info_table 연락처 문자열로 조합한다."""
    if not contact_methods:
        return "N/A" if english else "정보 없음"

    parts: list[str] = []
    for method in contact_methods:
        if method.type == ContactMethodType.PHONE:
            parts.append(method.value)
        elif method.type == ContactMethodType.INSTAGRAM:
            parts.append(f"Instagram {method.value}" if english else f"인스타그램 {method.value}")
        elif method.type == ContactMethodType.KAKAO:
            parts.append(f"KakaoTalk {method.value}" if english else f"카카오톡 {method.value}")
        else:
            parts.append(method.value)
    return " / ".join(parts)

Platform = Literal["instagram", "daangn", "pawinhand", "naver_cafe", "stray_animal", "english"]

PLATFORMS: tuple[Platform, ...] = ("instagram", "daangn", "pawinhand", "naver_cafe", "stray_animal", "english")

INFO_TABLE_KEYS: tuple[str, ...] = (
    "품종",
    "추정나이",
    "성별",
    "중성화",
    "체중",
    "외형",
    "건강상태",
    "성격/특이사항",
    "구조지역",
    "구조일자",
    "연락처",
)

INFO_TABLE_KEYS_EN: tuple[str, ...] = (
    "Breed",
    "Estimated Age",
    "Sex",
    "Neutered",
    "Weight",
    "Appearance",
    "Health",
    "Personality",
    "Rescue Location",
    "Rescue Date",
    "Contact",
)

_BASE_PRINCIPLES = (
    "원칙:\n"
    "- 슬롯에 없는 정보는 절대 창작하지 마세요.\n"
    "- 과장·선전 표현(예: '완벽한 가족', '천사 같은')을 사용하지 마세요.\n"
    "- 건강 상태가 빈 배열이면 '특이 건강 이상 없음' 등 슬롯에 근거한 표현만 사용하세요.\n"
    "- 선택 슬롯(appearance, personality_notes)이 null이면 본문에서 언급하지 마세요.\n"
    "- info_table 키는 반드시 다음 한글 라벨을 사용하세요: "
    f"{', '.join(INFO_TABLE_KEYS)}.\n"
    "- info_table 값은 슬롯 데이터를 사실 그대로 반영하세요."
)

_BASE_PRINCIPLES_EN = (
    "Rules:\n"
    "- Never invent information not present in the slot data.\n"
    "- Avoid exaggerated or promotional language (e.g., 'perfect family', 'angel-like').\n"
    "- If health_conditions is an empty array, use a neutral factual phrase like 'no known health issues'.\n"
    "- If appearance or personality_notes is null, do not mention them in the body.\n"
    "- info_table keys must use exactly these English labels: "
    f"{', '.join(INFO_TABLE_KEYS_EN)}.\n"
    "- info_table values must faithfully reflect the slot data."
)

STRAY_ANIMAL_TABLE_KEYS: tuple[str, ...] = (
    "공고번호",
    "공고기간",
    "동물등록번호",
    "발생일시",
    "발생장소",
    "축종",
    "품종",
    "색상",
    "나이",
    "체중",
    "성별",
    "중성화여부",
    "특이사항",
    "보호장소",
    "보호담당자",
    "연락처",
)

_PLATFORM_PROMPTS: dict[Platform, str] = {
    "instagram": (
        "플랫폼: 인스타그램\n"
        "형식: 짧고 감성적인 문체, 해시태그 포함\n"
        "본문(body) 길이: 150자 이내 (해시태그 포함)\n"
        "제목: 짧고 임팩트 있게 (10자 내외 권장)\n"
        "본문 끝에 관련 해시태그 2~4개를 포함하세요 (예: #유기견입양 #믹스견)\n"
        "예시: \"사람만 보면 꼬리가 멈추질 않는 보리예요. #유기견입양 #믹스견\""
    ),
    "daangn": (
        "플랫폼: 당근 동네생활\n"
        "형식: 친근한 존댓말, 동네·지역 강조\n"
        "본문(body) 길이: 200자 이내\n"
        "제목: 동네 입양 공고 느낌의 짧은 제목\n"
        "구조 지역(동·구 등)을 자연스럽게 언급하세요\n"
        "예시: \"안녕하세요! OO동에서 구조한 보리예요. 사람을 참 잘 따르고 산책을 좋아해요.\""
    ),
    "naver_cafe": (
        "플랫폼: 네이버 카페\n"
        "형식: 격식체, 상세한 본문(2~4문단), 구조화 정보 표(info_table) 필수\n"
        "제목: [입양 공고] 이름 (품종·성별·나이) 형식 권장\n"
        "예시: \"[입양 공고] 보리 (믹스견·수컷·3세) ...\""
    ),
    "pawinhand": (
        "플랫폼: 포인핸드\n"
        "형식: 구조 사연 중심의 따뜻한 서사형 본문, 2~4문단\n"
        "본문(body) 길이: 300자 이내\n"
        "제목: '[입양] 이름 – 한 줄 소개' 형식 권장\n"
        "구조 배경 → 현재 건강/성격 → 입양 안내 순으로 서술하세요\n"
        "예시: \"OO에서 구조된 보리예요. 처음엔 낯을 가리지만 마음을 열면 졸졸 따라다녀요.\""
    ),
    "stray_animal": (
        "플랫폼: 유기동물 공고 (공식 APMS 양식)\n"
        "형식: 공문 형식, 짧고 사실 중심, 주관적 표현 금지\n"
        "본문(body): 1~2문장, 공고 안내 문구만 작성 (예: '해당 동물의 입양을 원하시는 분은 보호 담당자에게 문의하시기 바랍니다.')\n"
        "제목: '유기동물 입양 공고 – 품종 성별' 형식\n"
        f"info_table 키는 반드시 다음 항목을 모두 포함하세요: {', '.join(STRAY_ANIMAL_TABLE_KEYS)}\n"
        "슬롯에 없는 항목은 '미상' 또는 '해당없음'으로 기재하세요\n"
        "공고번호는 'ADO-YYYYMMDD-001' 형식으로 자동 생성하세요 (rescue_date 기반)"
    ),
    "english": (
        "Platform: English SNS / International\n"
        "Language: Write entirely in English.\n"
        "Format: Warm, conversational tone suitable for Instagram or Facebook.\n"
        "Body (body) length: under 200 characters (excluding hashtags).\n"
        "Title: Short and catchy, in English (recommended: under 10 words).\n"
        "Include 2–4 relevant English hashtags at the end of the body "
        "(e.g., #AdoptDontShop #RescueDog).\n"
        "Example: \"Meet Bori, a sweet 3-year-old mix looking for a forever home! "
        "#AdoptDontShop #RescueDog\""
    ),
}


@dataclass
class GeneratedNotice:
    """생성된 입양 공고문."""

    title: str
    body: str
    info_table: dict[str, str]
    platform: Platform

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "body": self.body,
            "info_table": self.info_table,
            "platform": self.platform,
        }


def _notice_response_schema(platform: Platform = "naver_cafe") -> dict[str, Any]:
    if platform == "english":
        keys = INFO_TABLE_KEYS_EN
    elif platform == "stray_animal":
        keys = STRAY_ANIMAL_TABLE_KEYS
    else:
        keys = INFO_TABLE_KEYS
    if platform == "english":
        table_desc = "Structured info table (English labels, factual values)"
    elif platform == "stray_animal":
        table_desc = "APMS 공식 양식 항목 표 (모든 키 필수, 없는 값은 미상)"
    else:
        table_desc = "구조화 정보 표 (키는 한글 라벨, 값은 슬롯 기반 사실)"
    return {
        "type": "object",
        "properties": {
            "title": {
                "type": "string",
                "description": "Adoption post title" if platform == "english" else "입양 공고 제목 (플랫폼 스타일에 맞게)",
            },
            "body": {
                "type": "string",
                "description": "Adoption post body (follow platform style and length limit)" if platform == "english" else "입양 공고 본문 (플랫폼 스타일·길이 제한 준수)",
            },
            "info_table": {
                "type": "object",
                "description": table_desc,
                "properties": {key: {"type": "string"} for key in keys},
                "required": list(keys),
            },
        },
        "required": ["title", "body", "info_table"],
    }


def _slots_for_prompt(slots: AdoptionNoticeSlots | dict[str, Any]) -> str:
    """프롬프트에 넣을 슬롯 JSON (날짜 등 직렬화 포함)."""
    if hasattr(slots, "model_dump"):
        data = slots.model_dump(mode="json")
    else:
        data = slots
    return json.dumps(data, ensure_ascii=False, indent=2)


def _system_prompt_for_platform(platform: Platform) -> str:
    if platform == "english":
        return (
            "You are an expert adoption post writer for an animal shelter. "
            "Write the adoption post using only the provided slot data.\n\n"
            f"{_PLATFORM_PROMPTS[platform]}\n\n"
            f"{_BASE_PRINCIPLES_EN}"
        )
    if platform == "stray_animal":
        return (
            "당신은 유기동물 보호소 공식 입양 공고 작성 전문가입니다. "
            "APMS 표준 양식에 맞게 제공된 슬롯 데이터만 사용해 공식 입양 공고를 작성하세요.\n\n"
            f"{_PLATFORM_PROMPTS[platform]}\n\n"
            "원칙:\n"
            "- 슬롯에 없는 정보는 절대 창작하지 마세요.\n"
            "- 주관적 표현, 감성적 표현을 사용하지 마세요.\n"
            "- 모든 info_table 키는 반드시 포함하고, 값이 없으면 '미상'으로 기재하세요.\n"
            f"- info_table 키는 반드시 다음 항목만 사용하세요: {', '.join(STRAY_ANIMAL_TABLE_KEYS)}."
        )
    return (
        "당신은 유기동물 보호소 입양 공고 작성 전문가입니다. "
        "제공된 슬롯 데이터만 사용해 플랫폼에 맞는 입양 공고문을 작성하세요.\n\n"
        f"{_PLATFORM_PROMPTS[platform]}\n\n"
        f"{_BASE_PRINCIPLES}"
    )


class NoticeGenerator:
    """Vertex AI Gemini 플랫폼별 입양 공고문 생성기."""

    def __init__(
        self,
        *,
        client: genai.Client | None = None,
        model: str | None = None,
    ) -> None:
        load_dotenv(ROOT / ".env")
        self.model = resolve_model_name(role="notice", model=model)
        self._client = client

    @property
    def client(self) -> genai.Client:
        if self._client is None:
            project_id = os.environ.get("GCP_PROJECT_ID")
            credentials_path = os.environ.get("GOOGLE_APPLICATION_CREDENTIALS")
            if not project_id or not credentials_path:
                raise RuntimeError(
                    "GCP_PROJECT_ID와 GOOGLE_APPLICATION_CREDENTIALS가 .env에 설정되어야 합니다."
                )

            cred_path = Path(credentials_path)
            if not cred_path.is_absolute():
                cred_path = (ROOT / cred_path).resolve()
            if not cred_path.is_file():
                raise RuntimeError(
                    f"서비스 계정 키 파일을 찾을 수 없습니다: {cred_path}"
                )

            credentials = service_account.Credentials.from_service_account_file(
                str(cred_path),
                scopes=VERTEX_SCOPES,
            )
            location = os.environ.get("GCP_LOCATION", DEFAULT_LOCATION)
            self._client = genai.Client(
                vertexai=True,
                project=project_id,
                location=location,
                credentials=credentials,
            )
        return self._client

    def generate(
        self,
        slots: AdoptionNoticeSlots,
        platform: Platform = "naver_cafe",
    ) -> GeneratedNotice:
        """슬롯 데이터로 플랫폼별 입양 공고문을 생성한다."""
        if platform not in PLATFORMS:
            raise ValueError(f"지원하지 않는 플랫폼입니다: {platform}")

        if platform == "english":
            user_content = (
                f"Write an English adoption post for the {platform} platform "
                f"using the slot data below.\n\nSlot data:\n{_slots_for_prompt(slots)}"
            )
        elif platform == "stray_animal":
            user_content = (
                f"아래 슬롯 데이터로 APMS 공식 유기동물 입양 공고를 작성하세요.\n\n"
                f"슬롯 데이터:\n{_slots_for_prompt(slots)}"
            )
        else:
            user_content = (
                f"아래 슬롯 데이터로 {platform} 플랫폼용 입양 공고문을 작성하세요.\n\n"
                f"슬롯 데이터:\n{_slots_for_prompt(slots)}"
            )

        response = self.client.models.generate_content(
            model=self.model,
            contents=user_content,
            config=types.GenerateContentConfig(
                system_instruction=_system_prompt_for_platform(platform),
                temperature=0.3,
                response_mime_type="application/json",
                response_json_schema=_notice_response_schema(platform),
            ),
        )
        if not response.text:
            raise RuntimeError("공고문 생성 LLM 응답이 비어 있습니다.")

        try:
            payload = json.loads(response.text)
            if platform == "english":
                table_keys = INFO_TABLE_KEYS_EN
                contact_key = "Contact"
            elif platform == "stray_animal":
                table_keys = STRAY_ANIMAL_TABLE_KEYS
                contact_key = "연락처"
            else:
                table_keys = INFO_TABLE_KEYS
                contact_key = "연락처"
            info_table = {key: str(payload["info_table"].get(key, "미상")) for key in table_keys}
            info_table[contact_key] = format_contact_methods(slots.contact_methods, english=(platform == "english"))
            return GeneratedNotice(
                title=str(payload["title"]).strip(),
                body=str(payload["body"]).strip(),
                info_table=info_table,
                platform=platform,
            )
        except (KeyError, TypeError, json.JSONDecodeError, ValidationError) as exc:
            raise RuntimeError(f"공고문 파싱 실패: {exc}") from exc

    def generate_all(self, slots: AdoptionNoticeSlots) -> dict[Platform, GeneratedNotice]:
        """3개 플랫폼(인스타그램, 당근, 네이버 카페) 공고문을 모두 생성한다."""
        return {platform: self.generate(slots, platform) for platform in PLATFORMS}


def generate_notice(
    slots: AdoptionNoticeSlots,
    platform: Platform = "naver_cafe",
    *,
    generator: NoticeGenerator | None = None,
) -> GeneratedNotice:
    """슬롯으로 플랫폼별 입양 공고문을 생성하는 편의 함수."""
    worker = generator or NoticeGenerator()
    return worker.generate(slots, platform)


def generate_all_notices(
    slots: AdoptionNoticeSlots,
    *,
    generator: NoticeGenerator | None = None,
) -> dict[Platform, GeneratedNotice]:
    """3개 플랫폼 공고문을 모두 생성하는 편의 함수."""
    worker = generator or NoticeGenerator()
    return worker.generate_all(slots)


def _demo() -> int:
    sample = AdoptionNoticeSlots.model_validate(
        {
            "breed": "말티즈",
            "estimated_age": {"value": 11, "unit": "년"},
            "sex": "수컷",
            "is_neutered": True,
            "weight_kg": 3.0,
            "appearance": "흰색",
            "health_conditions": ["심장사상충"],
            "personality_notes": "사람을 잘 따름, 온순함",
            "rescue_region": "경남 창원시 성산구 대방동",
            "rescue_date": "2026-06-30",
            "contact_methods": [{"type": "phone", "value": "064-710-4805"}],
        }
    )
    print("AdoptAI 플랫폼별 입양 공고문 생성 데모 (Vertex AI / Gemini)\n")

    try:
        notices = generate_all_notices(sample)
    except RuntimeError as exc:
        print(f"오류: {exc}")
        return 1

    for platform, notice in notices.items():
        print(f"=== {platform} ===")
        print(f"제목: {notice.title}\n")
        print(f"본문:\n{notice.body}\n")
        print(f"본문 길이: {len(notice.body)}자\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(_demo())
