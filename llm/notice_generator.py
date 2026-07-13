"""Gemini 2.5 Flash (Vertex AI) 기반 입양 공고문 생성."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.oauth2 import service_account
from pydantic import ValidationError

from llm.slot_extractor import DEFAULT_LOCATION, DEFAULT_MODEL, VERTEX_SCOPES
from models.slots import AdoptionNoticeSlots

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


@dataclass
class GeneratedNotice:
    """생성된 입양 공고문."""

    title: str
    body: str
    info_table: dict[str, str]

    def to_dict(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "body": self.body,
            "info_table": self.info_table,
        }


def _notice_response_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "title": {
                "type": "string",
                "description": "입양 공고 제목 (간결하고 사실 기반)",
            },
            "body": {
                "type": "string",
                "description": "입양 공고 본문 (2~4문단, 사실만 기술)",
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


def _slots_for_prompt(slots: AdoptionNoticeSlots) -> str:
    """프롬프트에 넣을 슬롯 JSON (날짜 등 직렬화 포함)."""
    return json.dumps(slots.model_dump(mode="json"), ensure_ascii=False, indent=2)


class NoticeGenerator:
    """Vertex AI Gemini 2.5 Flash 입양 공고문 생성기."""

    def __init__(
        self,
        *,
        client: genai.Client | None = None,
        model: str | None = None,
    ) -> None:
        load_dotenv(ROOT / ".env")
        self.model = model or os.environ.get("VERTEX_MODEL", DEFAULT_MODEL)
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

    def generate(self, slots: AdoptionNoticeSlots) -> GeneratedNotice:
        """슬롯 데이터로 입양 공고문을 생성한다."""
        system_prompt = (
            "당신은 유기동물 보호소 입양 공고 작성 전문가입니다. "
            "제공된 슬롯 데이터만 사용해 입양 공고문을 작성하세요.\n\n"
            "원칙:\n"
            "- 슬롯에 없는 정보는 절대 창작하지 마세요.\n"
            "- 과장·선전 표현(예: '완벽한 가족', '천사 같은')을 사용하지 마세요.\n"
            "- 건강 상태가 빈 배열이면 '특이 건강 이상 없음' 등 슬롯에 근거한 표현만 사용하세요.\n"
            "- 선택 슬롯(appearance, personality_notes)이 null이면 본문에서 언급하지 마세요.\n"
            "- 공고 형식: 제목 + 본문(2~4문단) + 구조화 정보 표(info_table).\n"
            "- info_table 키는 반드시 다음 한글 라벨을 사용하세요: "
            f"{', '.join(INFO_TABLE_KEYS)}.\n"
            "- info_table 값은 슬롯 데이터를 사실 그대로 반영하세요."
        )

        user_content = (
            "아래 슬롯 데이터로 입양 공고문을 작성하세요.\n\n"
            f"슬롯 데이터:\n{_slots_for_prompt(slots)}"
        )

        response = self.client.models.generate_content(
            model=self.model,
            contents=user_content,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0.3,
                response_mime_type="application/json",
                response_json_schema=_notice_response_schema(),
            ),
        )
        if not response.text:
            raise RuntimeError("공고문 생성 LLM 응답이 비어 있습니다.")

        try:
            payload = json.loads(response.text)
            return GeneratedNotice(
                title=str(payload["title"]).strip(),
                body=str(payload["body"]).strip(),
                info_table={key: str(payload["info_table"][key]) for key in INFO_TABLE_KEYS},
            )
        except (KeyError, TypeError, json.JSONDecodeError, ValidationError) as exc:
            raise RuntimeError(f"공고문 파싱 실패: {exc}") from exc


def generate_notice(
    slots: AdoptionNoticeSlots,
    *,
    generator: NoticeGenerator | None = None,
) -> GeneratedNotice:
    """슬롯으로 입양 공고문을 생성하는 편의 함수."""
    worker = generator or NoticeGenerator()
    return worker.generate(slots)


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
            "shelter_contact": "064-710-4805",
        }
    )
    print("AdoptAI 입양 공고문 생성 데모 (Vertex AI / Gemini 2.5 Flash)\n")

    try:
        notice = generate_notice(sample)
    except RuntimeError as exc:
        print(f"오류: {exc}")
        return 1

    print(f"제목: {notice.title}\n")
    print(f"본문:\n{notice.body}\n")
    print("구조화 정보 표:")
    for key, value in notice.info_table.items():
        print(f"  {key}: {value}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_demo())
