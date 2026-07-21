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


def format_contact_methods(contact_methods: list[ContactMethod]) -> str:
    """contact_methods를 info_table 연락처 문자열로 조합한다."""
    if not contact_methods:
        return "정보 없음"

    parts: list[str] = []
    for method in contact_methods:
        if method.type == ContactMethodType.PHONE:
            parts.append(method.value)
        elif method.type == ContactMethodType.INSTAGRAM:
            parts.append(f"인스타그램 {method.value}")
        elif method.type == ContactMethodType.KAKAO:
            parts.append(f"카카오톡 {method.value}")
        else:
            parts.append(method.value)
    return " / ".join(parts)

Platform = Literal["instagram", "daangn", "naver_cafe"]

PLATFORMS: tuple[Platform, ...] = ("instagram", "daangn", "naver_cafe")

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


def _notice_response_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "title": {
                "type": "string",
                "description": "입양 공고 제목 (플랫폼 스타일에 맞게)",
            },
            "body": {
                "type": "string",
                "description": "입양 공고 본문 (플랫폼 스타일·길이 제한 준수)",
            },
            "info_table": {
                "type": "object",
                "description": "구조화 정보 표 (키는 한글 라벨, 값은 슬롯 기반 사실)",
                "properties": {key: {"type": "string"} for key in INFO_TABLE_KEYS},
                "required": list(INFO_TABLE_KEYS),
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
                response_json_schema=_notice_response_schema(),
            ),
        )
        if not response.text:
            raise RuntimeError("공고문 생성 LLM 응답이 비어 있습니다.")

        try:
            payload = json.loads(response.text)
            info_table = {key: str(payload["info_table"][key]) for key in INFO_TABLE_KEYS}
            info_table["연락처"] = format_contact_methods(slots.contact_methods)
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
