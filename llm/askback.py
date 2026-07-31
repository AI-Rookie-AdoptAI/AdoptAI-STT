"""Uncertainty 기반 재질의(Ask-back) 트리거."""

from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.oauth2 import service_account
from pydantic import ValidationError

from llm.config import DEFAULT_LOCATION, VERTEX_SCOPES, resolve_model_name
from llm.slot_extractor import detect_missing_slots
from models.slots import AdoptionNoticeSlots, ContactMethod, EstimatedAge, Sex
from time_utils import korea_today

DEFAULT_MAX_ROUNDS = 12

# 가장 중요한 누락 슬롯부터 재질의한다.
SLOT_PRIORITY: tuple[str, ...] = (
    "breed",
    "sex",
    "estimated_age",
    "weight_kg",
    "is_neutered",
    "rescue_region",
    "rescue_date",
    "contact_methods",
    "appearance",
    "health_conditions",
    "personality_notes",
)

# 핸즈프리 TTS용 — 짧고 자연스러운 한 문장 (슬롯 목록 나열 금지)
SLOT_QUESTION_TEMPLATES: dict[str, str] = {
    "breed": "품종을 알려주세요.",
    "estimated_age": "추정 나이를 알려주세요.",
    "sex": "성별을 알려주세요.",
    "is_neutered": "중성화 여부를 알려주세요.",
    "weight_kg": "체중을 알려주세요.",
    "rescue_region": "구조 지역을 알려주세요.",
    "rescue_date": "구조 일자를 알려주세요.",
    "contact_methods": "입양 문의 방법을 알려주세요.",
    "appearance": "아이의 모색이나 외형 특징을 알려주세요. 잘 모르시면 그렇게 말씀해 주세요.",
    "health_conditions": "건강 상태나 치료 중인 질환이 있을까요? 특이사항이 없으면 없다고 말씀해 주세요.",
    "personality_notes": "아이의 성격이나 입양 시 참고할 점을 알려주세요. 잘 모르시면 그렇게 말씀해 주세요.",
}

INITIAL_GUIDE_TEXT = (
    "품종, 나이, 성별, 체중, 구조 지역, 보호소 연락처를 "
    "말씀해주시면 바로 공고를 작성해드릴게요!"
)

_SLOT_UPDATE_SCHEMAS: dict[str, dict[str, Any]] = {
    "breed": {
        "type": "object",
        "properties": {"breed": {"type": "string"}},
        "required": ["breed"],
    },
    "estimated_age": {
        "type": "object",
        "properties": {
            "estimated_age": {
                "type": "object",
                "properties": {
                    "value": {"type": "number"},
                    "unit": {"type": "string", "enum": ["년", "개월", "일"]},
                },
                "required": ["value", "unit"],
            }
        },
        "required": ["estimated_age"],
    },
    "sex": {
        "type": "object",
        "properties": {"sex": {"type": "string", "enum": ["수컷", "암컷", "미상"]}},
        "required": ["sex"],
    },
    "is_neutered": {
        "type": "object",
        "properties": {"is_neutered": {"type": "boolean"}},
        "required": ["is_neutered"],
    },
    "weight_kg": {
        "type": "object",
        "properties": {"weight_kg": {"type": "number"}},
        "required": ["weight_kg"],
    },
    "rescue_region": {
        "type": "object",
        "properties": {"rescue_region": {"type": "string"}},
        "required": ["rescue_region"],
    },
    "rescue_date": {
        "type": "object",
        "properties": {"rescue_date": {"type": "string"}},
        "required": ["rescue_date"],
    },
    "contact_methods": {
        "type": "object",
        "properties": {
            "contact_methods": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "type": {
                            "type": "string",
                            "enum": ["phone", "instagram", "kakao", "other"],
                        },
                        "value": {"type": "string"},
                    },
                    "required": ["type", "value"],
                },
            }
        },
        "required": ["contact_methods"],
    },
    "appearance": {
        "type": "object",
        "properties": {"appearance": {"type": "string"}},
        "required": ["appearance"],
    },
    "health_conditions": {
        "type": "object",
        "properties": {
            "health_conditions": {
                "type": "array",
                "items": {"type": "string"},
            }
        },
        "required": ["health_conditions"],
    },
    "personality_notes": {
        "type": "object",
        "properties": {"personality_notes": {"type": "string"}},
        "required": ["personality_notes"],
    },
}


@dataclass(frozen=True)
class AskBackRound:
    """재질의 1회차 기록."""

    slot_name: str
    question: str
    answer: str


@dataclass
class AskBackResult:
    """재질의 루프 결과."""

    slots: AdoptionNoticeSlots
    source_text: str
    missing_slots: list[str]
    rounds: list[AskBackRound] = field(default_factory=list)
    completed: bool = False
    stopped_reason: str = "no_missing"


def _normalize_empty_required_string(value: Any) -> str:
    """필수 문자열 슬롯의 빈 값은 Pydantic 통과용 placeholder로 치환한다."""
    text = str(value or "").strip()
    return text or "미상"


def pick_next_slot(missing_slots: list[str]) -> str | None:
    """누락 슬롯 중 우선순위가 가장 높은 항목을 반환한다."""
    if not missing_slots:
        return None
    missing_set = set(missing_slots)
    for slot_name in SLOT_PRIORITY:
        if slot_name in missing_set:
            return slot_name
    return missing_slots[0]


def generate_question(slot_name: str) -> str:
    """슬롯별 재질의 문장을 생성한다."""
    if slot_name not in SLOT_QUESTION_TEMPLATES:
        raise ValueError(f"알 수 없는 슬롯: {slot_name}")
    return SLOT_QUESTION_TEMPLATES[slot_name]


def generate_questions(missing_slots: list[str]) -> list[tuple[str, str]]:
    """누락 슬롯 목록을 우선순위 순 재질의 (슬롯명, 질문) 목록으로 변환한다."""
    ordered = [name for name in SLOT_PRIORITY if name in missing_slots]
    extras = [name for name in missing_slots if name not in SLOT_PRIORITY]
    return [(name, generate_question(name)) for name in ordered + extras]


def get_initial_guide() -> str:
    """슬롯 추출 전에 실무자에게 보여줄 초기 안내 문구를 반환한다."""
    return INITIAL_GUIDE_TEXT


class AskBackEngine:
    """재질의 질문 생성 및 슬롯 갱신."""

    def __init__(
        self,
        *,
        client: genai.Client | None = None,
        model: str | None = None,
    ) -> None:
        load_dotenv(ROOT / ".env")
        self.model = resolve_model_name(role="askback", model=model)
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

    def _parse_slot_answer(
        self,
        slot_name: str,
        answer: str,
        *,
        reference_date: date,
    ) -> dict[str, Any]:
        """재질의 답변을 단일 슬롯 값으로 파싱한다."""
        schema = _SLOT_UPDATE_SCHEMAS[slot_name]
        system_prompt = (
            "당신은 유기동물 입양 공고 정보 추출 전문가입니다. "
            f"실무자의 재질의 답변에서 '{slot_name}' 슬롯 값만 추출하세요.\n\n"
            f"기준일: {reference_date.isoformat()} (상대 날짜 '어제' 등은 이 날짜 기준)\n"
            "- 답변에 없는 정보는 추측하지 마세요.\n"
            "- JSON 스키마 형식에 맞게 반환하세요.\n"
            "- weight_kg: 반드시 킬로그램(kg) 숫자로 반환. "
            "  g/그램 단위로 말한 경우 1000으로 나눠 kg으로 변환하세요. "
            "  예) '100g' → 0.1, '500g' → 0.5, '500그램' → 0.5, '1500g' → 1.5, '2킬로 500' → 2.5\n"
            "- estimated_age: value는 숫자, unit은 '년'/'개월'/'일' 중 하나. "
            "  한글 숫자도 변환하세요: 한=1, 두=2, 세=3, 네=4, 다섯=5, 여섯=6. "
            "  복합 표현은 개월로 환산하세요: '1년 2개월' → {value:14, unit:'개월'}. "
            "  예) '두살' → {value:2, unit:'년'}, '3개월' → {value:3, unit:'개월'}, "
            "  '1살 3개월' → {value:15, unit:'개월'}"
            "\n- appearance/personality_notes: '모름', '잘 모르겠어요', '미상'처럼 "
            "알 수 없다는 답변은 반드시 '미상'으로 반환하세요."
            "\n- health_conditions: '특이사항 없음', '건강 문제 없음' 등 이상이 없다는 "
            "답변은 ['특이사항 없음']으로 반환하세요. '모름', '잘 모르겠어요', '미상'은 "
            "빈 배열([])로 반환하고, 확인된 질환·검진 결과는 문자열 목록으로 반환하세요."
        )
        response = self.client.models.generate_content(
            model=self.model,
            contents=answer.strip(),
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0,
                response_mime_type="application/json",
                response_json_schema=schema,
            ),
        )
        if not response.text:
            raise RuntimeError(f"'{slot_name}' 슬롯 파싱 응답이 비어 있습니다.")
        return json.loads(response.text)

    def update_slots(
        self,
        slots: AdoptionNoticeSlots,
        slot_name: str,
        answer: str,
        source_text: str,
        *,
        reference_date: date | None = None,
    ) -> tuple[AdoptionNoticeSlots, str]:
        """
        재질의 답변을 반영해 슬롯과 누적 소스 텍스트를 갱신한다.

        Returns:
            (갱신된 슬롯, 답변이 추가된 소스 텍스트)
        """
        ref_date = reference_date or korea_today()
        parsed = self._parse_slot_answer(slot_name, answer, reference_date=ref_date)

        data = slots.model_dump(mode="json")
        if slot_name == "estimated_age":
            data["estimated_age"] = EstimatedAge.model_validate(
                parsed["estimated_age"]
            ).model_dump(mode="json")
        elif slot_name == "sex":
            data["sex"] = Sex(parsed["sex"]).value
        elif slot_name == "rescue_date":
            data["rescue_date"] = parsed["rescue_date"]
        elif slot_name == "contact_methods":
            data["contact_methods"] = [
                ContactMethod.model_validate(item).model_dump(mode="json")
                for item in parsed["contact_methods"]
            ]
        else:
            data[slot_name] = parsed[slot_name]

        if slot_name in {"breed", "rescue_region"}:
            data[slot_name] = _normalize_empty_required_string(data.get(slot_name))

        updated = AdoptionNoticeSlots.model_validate(data)
        extended_source = f"{source_text.strip()} {answer.strip()}".strip()
        return updated, extended_source

    def run_askback_loop(
        self,
        slots: AdoptionNoticeSlots,
        source_text: str,
        missing_slots: list[str],
        *,
        get_answer: Callable[[str, str], str],
        max_rounds: int = DEFAULT_MAX_ROUNDS,
        reference_date: date | None = None,
    ) -> AskBackResult:
        """
        누락 슬롯이 없어지거나 max_rounds에 도달할 때까지 재질의 루프를 실행한다.
        """
        ref_date = reference_date or korea_today()
        current_slots = slots
        current_source = source_text
        current_missing = list(missing_slots)
        rounds: list[AskBackRound] = []
        answered_slots: set[str] = set()

        for _ in range(max_rounds):
            next_slot = pick_next_slot(current_missing)
            if next_slot is None:
                return AskBackResult(
                    slots=current_slots,
                    source_text=current_source,
                    missing_slots=[],
                    rounds=rounds,
                    completed=True,
                    stopped_reason="all_filled",
                )

            question = generate_question(next_slot)
            answer = get_answer(next_slot, question).strip()
            if not answer:
                break

            try:
                current_slots, current_source = self.update_slots(
                    current_slots,
                    next_slot,
                    answer,
                    current_source,
                    reference_date=ref_date,
                )
            except (RuntimeError, ValidationError, json.JSONDecodeError, KeyError):
                break

            rounds.append(AskBackRound(slot_name=next_slot, question=question, answer=answer))
            answered_slots.add(next_slot)
            current_missing = detect_missing_slots(
                current_slots,
                current_source,
                reference_date=ref_date,
                answered_slots=answered_slots,
            )

            if not current_missing:
                return AskBackResult(
                    slots=current_slots,
                    source_text=current_source,
                    missing_slots=[],
                    rounds=rounds,
                    completed=True,
                    stopped_reason="all_filled",
                )

        return AskBackResult(
            slots=current_slots,
            source_text=current_source,
            missing_slots=current_missing,
            rounds=rounds,
            completed=not current_missing,
            stopped_reason="max_rounds" if rounds else "no_missing",
        )
