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
from models.slots import AdoptionNoticeSlots, ContactMethod, EstimatedAge, HeartwormResult, Sex
from time_utils import korea_today

DEFAULT_MAX_ROUNDS = 12

# 가장 중요한 누락 슬롯부터 재질의한다.
SLOT_PRIORITY: tuple[str, ...] = (
    "species",
    "breed",
    "sex",
    "estimated_age",
    "weight_kg",
    "is_neutered",
    "is_vaccinated",
    "heartworm_result",
    "microchip_registered",
    "rescue_region",
    "rescue_date",
    "contact_methods",
    "appearance",
    "health_conditions",
    "personality_notes",
)

# 핸즈프리 TTS용 — 짧고 자연스러운 한 문장 (슬롯 목록 나열 금지)
SLOT_QUESTION_TEMPLATES: dict[str, str] = {
    "species": "강아지인지, 고양이인지, 아니면 다른 동물인지 알려주세요.",
    "breed": "품종을 알려주세요.",
    "estimated_age": "추정 나이를 알려주세요.",
    "sex": "성별을 알려주세요.",
    "is_neutered": "중성화 여부를 알려주세요.",
    "is_vaccinated": "예방접종(종합백신 등)을 완료했나요?",
    "heartworm_result": "심장사상충 검사 결과를 알려주세요. 검사하지 않았으면 그렇게 말씀해 주세요.",
    "microchip_registered": "마이크로칩 등록이 되어 있나요? 모르시면 그렇게 말씀해 주세요.",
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
    "species": {
        "type": "object",
        "properties": {"species": {"type": "string", "enum": ["dog", "cat", "other"]}},
        "required": ["species"],
    },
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
    "is_vaccinated": {
        "type": "object",
        "properties": {"is_vaccinated": {"type": "string", "enum": ["완료", "미완료", "모름"]}},
        "required": ["is_vaccinated"],
    },
    "heartworm_result": {
        "type": "object",
        "properties": {"heartworm_result": {"type": "string", "enum": ["음성", "양성", "미검사", "미상"]}},
        "required": ["heartworm_result"],
    },
    "microchip_registered": {
        "type": "object",
        "properties": {"microchip_registered": {"type": "string", "enum": ["등록됨", "미등록", "모름"]}},
        "required": ["microchip_registered"],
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
        """재질의 답변을 단일 슬롯 값으로 파싱한다.

        반환값에 'is_relevant' (bool) 키가 포함된다.
        False이면 답변이 질문과 무관한 것이므로 호출자가 재질의해야 한다.
        """
        slot_schema = _SLOT_UPDATE_SCHEMAS[slot_name]
        # is_relevant + hint + 슬롯 값을 한 번에 뽑는 래핑 스키마
        schema: dict[str, Any] = {
            "type": "object",
            "properties": {
                "is_relevant": {
                    "type": "boolean",
                    "description": (
                        "답변이 질문과 관련된 내용인지 여부. "
                        "질문한 슬롯과 전혀 다른 정보(예: 외형을 물었는데 성격을 답하는 경우)면 false."
                    ),
                },
                "hint": {
                    "type": "string",
                    "description": "is_relevant가 false일 때만 사용자에게 보여줄 짧은 재질의 안내 (1문장, 한국어).",
                },
                **slot_schema["properties"],
            },
            "required": ["is_relevant", "hint", *slot_schema.get("required", [])],
        }
        question_text = SLOT_QUESTION_TEMPLATES.get(slot_name, slot_name)
        system_prompt = (
            "당신은 유기동물 입양 공고 정보 추출 전문가입니다.\n\n"
            f"현재 질문: \"{question_text}\"\n"
            f"추출 대상 슬롯: '{slot_name}'\n\n"
            "먼저 답변이 질문과 관련 있는지 판단하세요:\n"
            "- 질문한 슬롯 주제(예: 외형·모색)와 전혀 다른 내용(예: 성격·나이·품종 등)이면 is_relevant=false.\n"
            "- 모른다는 표현이나 빈 답변은 is_relevant=true로 처리하세요 (모른다는 것 자체가 답입니다).\n"
            "- is_relevant=false이면 hint에 무엇을 다시 알려달라는지 한 문장으로 적으세요. "
            "  슬롯 값 필드는 기본값(빈 문자열 또는 빈 배열)으로 채우세요.\n\n"
            f"기준일: {reference_date.isoformat()} (상대 날짜 '어제' 등은 이 날짜 기준)\n"
            "- 답변에 없는 정보는 추측하지 마세요.\n"
            "- weight_kg: 반드시 킬로그램(kg) 숫자로 반환. "
            "  g/그램 단위로 말한 경우 1000으로 나눠 kg으로 변환하세요. "
            "  예) '100g' → 0.1, '500g' → 0.5, '500그램' → 0.5, '1500g' → 1.5, '2킬로 500' → 2.5\n"
            "- estimated_age: value는 숫자, unit은 '년'/'개월'/'일' 중 하나. "
            "  한글 숫자도 변환하세요: 한=1, 두=2, 세=3, 네=4, 다섯=5, 여섯=6. "
            "  복합 표현은 개월로 환산하세요: '1년 2개월' → {value:14, unit:'개월'}.\n"
            "- appearance/personality_notes: '모름', '잘 모르겠어요', '미상'처럼 "
            "알 수 없다는 답변은 반드시 '미상'으로 반환하세요.\n"
            "- health_conditions: '특이사항 없음', '건강 문제 없음' 등 이상이 없다는 "
            "답변은 ['특이사항 없음']으로 반환하세요. '모름', '잘 모르겠어요', '미상'은 "
            "빈 배열([])로 반환하고, 확인된 질환·검진 결과는 문자열 목록으로 반환하세요.\n"
            "- is_vaccinated: '완료/했어요/맞았어요' → '완료', '미완료/안 했어요' → '미완료', "
            "'모름/잘 모르겠어요' → '모름'.\n"
            "- microchip_registered: '등록됨/됐어요' → '등록됨', '미등록/안 됐어요' → '미등록', "
            "'모름/잘 모르겠어요' → '모름'."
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
    ) -> tuple[AdoptionNoticeSlots, str, bool, str | None]:
        """
        재질의 답변을 반영해 슬롯과 누적 소스 텍스트를 갱신한다.

        Returns:
            (갱신된 슬롯, 소스 텍스트, is_relevant, rejection_hint)
            is_relevant=False이면 슬롯은 원본 그대로 반환되고 hint에 재질의 안내가 담긴다.
        """
        ref_date = reference_date or korea_today()
        parsed = self._parse_slot_answer(slot_name, answer, reference_date=ref_date)

        if not parsed.get("is_relevant", True):
            hint = parsed.get("hint") or f"{SLOT_QUESTION_TEMPLATES.get(slot_name, slot_name)}"
            return slots, source_text, False, hint

        data = slots.model_dump(mode="json")
        if slot_name == "estimated_age":
            data["estimated_age"] = EstimatedAge.model_validate(
                parsed["estimated_age"]
            ).model_dump(mode="json")
        elif slot_name == "sex":
            data["sex"] = Sex(parsed["sex"]).value
        elif slot_name == "is_vaccinated":
            v = parsed["is_vaccinated"]
            data["is_vaccinated"] = True if v == "완료" else (False if v == "미완료" else None)
        elif slot_name == "heartworm_result":
            data["heartworm_result"] = HeartwormResult(parsed["heartworm_result"]).value
        elif slot_name == "microchip_registered":
            v = parsed["microchip_registered"]
            data["microchip_registered"] = True if v == "등록됨" else (False if v == "미등록" else None)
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
        return updated, extended_source, True, None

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
                current_slots, current_source, is_relevant, _ = self.update_slots(
                    current_slots,
                    next_slot,
                    answer,
                    current_source,
                    reference_date=ref_date,
                )
            except (RuntimeError, ValidationError, json.JSONDecodeError, KeyError):
                break

            if not is_relevant:
                # 답변이 무관하면 같은 슬롯을 다시 질의 (루프 카운트는 소모)
                continue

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
