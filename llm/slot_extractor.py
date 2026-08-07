"""Gemini 2.5 Flash (Vertex AI) 기반 입양 공고 슬롯 추출."""

from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass
from datetime import date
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

from llm.config import (
    DEFAULT_LOCATION,
    DEFAULT_MODEL,
    VERTEX_SCOPES,
    resolve_model_name,
)
from models.slots import AdoptionNoticeSlots, HeartwormResult, Sex, SLOT_FIELD_META
from time_utils import korea_today

DEFAULT_VOCAB_PATH = ROOT / "domain_vocab.json"

_AMBIGUOUS_REGION_PATTERN = re.compile(
    r"OO|XX|\?\?\?|미상|불명|미확인|알\s*수\s*없",
    re.IGNORECASE,
)
_NEUTER_MENTION_PATTERN = re.compile(r"중성화")
_VACCINE_MENTION_PATTERN = re.compile(r"예방\s*접종|접종\s*완료|백신|혼합\s*백신|종합\s*백신|DHPPi|DHPP")
_HEARTWORM_MENTION_PATTERN = re.compile(r"심장\s*사상충|사상충|heartworm", re.IGNORECASE)
_MICROCHIP_MENTION_PATTERN = re.compile(r"마이크로\s*칩|마칩|microchip", re.IGNORECASE)
_TEMPORAL_MENTION_PATTERN = re.compile(
    r"어제|그제|오늘|엊그제|"
    r"\d{4}[-년./]\d{1,2}|"
    r"\d{1,2}\s*월\s*\d{1,2}\s*일|"
    r"\d+\s*일\s*전|"
    r"구조(?:됐|했|함|일)",
)
_WEIGHT_MENTION_PATTERN = re.compile(
    r"\d+(?:\.\d+)?\s*(?:kg|킬로그램|킬로|키로그램|키로|kilogram|g|그램|gram)",
    re.IGNORECASE,
)
_AGE_MENTION_PATTERN = re.compile(
    r"(?:\d+|한|두|세|네|다섯|여섯|일곱|여덟|아홉|열)"
    r"\s*(?:살|세|년|개월|월령|주령|일)"
    r"(?:\s*\d*\s*(?:개월|일))?",  # "1년 2개월" 복합 형식 허용
)


@dataclass(frozen=True)
class SlotExtractionResult:
    """슬롯 추출 결과."""

    raw_text: str
    corrected_text: str
    slots: AdoptionNoticeSlots
    missing_slots: list[str]


def load_domain_vocab(vocab_path: Path | None = None) -> dict[str, Any]:
    """domain_vocab.json을 로드한다."""
    path = vocab_path or DEFAULT_VOCAB_PATH
    with path.open(encoding="utf-8") as f:
        return json.load(f)


def _vocab_terms_for_prompt(vocab: dict[str, Any]) -> str:
    """프롬프트에 넣을 도메인 용어 목록을 생성한다."""
    sections: list[str] = []
    labels = {
        "breeds": "품종",
        "medical_terms": "의료/건강 용어",
        "shelter_terms": "보호소/행정 용어",
        "abbreviations": "약어",
        "locations": "지역",
    }
    for key, label in labels.items():
        terms = vocab.get(key, [])
        if terms:
            sections.append(f"### {label}\n{', '.join(terms)}")
    return "\n\n".join(sections)


def detect_missing_slots(
    slots: AdoptionNoticeSlots,
    source_text: str,
    *,
    reference_date: date | None = None,
    answered_slots: set[str] | None = None,
) -> list[str]:
    """
    공고 완성에 필요한 슬롯 중 비어 있거나 모호한 항목을 감지한다.

    answered_slots: 이미 재질의를 통해 명시적으로 답변받은 슬롯 이름 세트.
                    이 슬롯들은 재질의 시 '모름' 또는 '특이사항 없음'을 선택할 수
                    있으므로 filled로 본다.
    reference_date는 '어제' 등 상대 날짜 해석 기준일(기본: 오늘).
    """
    _ = reference_date  # rescue_date는 LLM이 reference_date 기준으로 해석
    answered = answered_slots or set()
    missing: list[str] = []

    breed = slots.breed.strip()
    if not breed or breed in {"미상", "불명", "미확인", "알 수 없음"}:
        missing.append("breed")

    if "estimated_age" not in answered and slots.estimated_age.value <= 0:
        missing.append("estimated_age")
    elif "estimated_age" not in answered and not _AGE_MENTION_PATTERN.search(source_text):
        missing.append("estimated_age")

    if slots.sex == Sex.UNKNOWN:
        missing.append("sex")

    # 중성화: 재질의로 답변받았거나 source_text에 "중성화" 언급이 있으면 filled
    if "is_neutered" not in answered and not _NEUTER_MENTION_PATTERN.search(source_text):
        missing.append("is_neutered")

    # 예방접종: 재질의로 답변받았거나 명시적 언급이 있으면 filled
    if "is_vaccinated" not in answered and slots.is_vaccinated is None and not _VACCINE_MENTION_PATTERN.search(source_text):
        missing.append("is_vaccinated")

    # 심장사상충: 선택 슬롯 — 답변받지 않았고 언급도 없으면 missing
    if "heartworm_result" not in answered and slots.heartworm_result is None and not _HEARTWORM_MENTION_PATTERN.search(source_text):
        missing.append("heartworm_result")

    # 마이크로칩: 선택 슬롯
    if "microchip_registered" not in answered and slots.microchip_registered is None and not _MICROCHIP_MENTION_PATTERN.search(source_text):
        missing.append("microchip_registered")

    # species: 언급 없으면 missing (breed에서 추론 가능하므로 낮은 우선순위)
    if "species" not in answered and slots.species is None:
        missing.append("species")

    if "weight_kg" not in answered and slots.weight_kg <= 0:
        missing.append("weight_kg")
    elif "weight_kg" not in answered and not _WEIGHT_MENTION_PATTERN.search(source_text):
        missing.append("weight_kg")

    region = slots.rescue_region.strip()
    if not region or _AMBIGUOUS_REGION_PATTERN.search(region):
        missing.append("rescue_region")

    if "rescue_date" not in answered and not _TEMPORAL_MENTION_PATTERN.search(source_text):
        missing.append("rescue_date")

    if not slots.contact_methods:
        missing.append("contact_methods")

    # 외형·건강·성격은 모델상 선택 필드지만, 공고를 내기 전에는 담당자가
    # 직접 확인한다. 답변에서 '모름'을 선택한 경우에는 answered_slots가
    # 재질의를 막아 "미상"/빈 배열을 의도적으로 보존한다.
    appearance = (slots.appearance or "").strip()
    if "appearance" not in answered and (
        not appearance or appearance in {"미상", "불명", "미확인", "알 수 없음"}
    ):
        missing.append("appearance")

    if "health_conditions" not in answered and not slots.health_conditions:
        missing.append("health_conditions")

    personality = (slots.personality_notes or "").strip()
    if "personality_notes" not in answered and (
        not personality or personality in {"미상", "불명", "미확인", "알 수 없음"}
    ):
        missing.append("personality_notes")

    return missing


def _slot_response_schema() -> dict[str, Any]:
    """Gemini structured output용 JSON Schema (corrected_text 포함)."""
    slots_schema = AdoptionNoticeSlots.model_json_schema()
    # LLM 추출 단계에서는 미기재 값을 빈 문자열로 허용한다.
    for field_name in ("breed", "rescue_region"):
        prop = slots_schema["properties"][field_name]
        prop.pop("minLength", None)
        prop.pop("pattern", None)
    slots_schema["properties"]["breed"]["description"] = (
        "품종. 텍스트에 없으면 빈 문자열('')을 반환한다."
    )
    slots_schema["properties"]["rescue_region"]["description"] = (
        "구조 지역. 텍스트에 없으면 빈 문자열('')을 반환한다."
    )
    slots_schema["properties"]["contact_methods"]["description"] = (
        "입양 문의 방법 목록. 전화번호·인스타그램·카카오톡 등이 언급되면 "
        "{type: phone|instagram|kakao|other, value: 문자열} 형태로 담는다. "
        "미언급 시 빈 배열([])을 반환한다."
    )

    # slots 필드를 wrapping해서 corrected_text와 함께 반환
    combined: dict[str, Any] = {
        "type": "object",
        "properties": {
            "corrected_text": {
                "type": "string",
                "description": "도메인 용어가 보정된 STT 텍스트. 보정할 내용이 없으면 원문 그대로.",
            },
            **slots_schema["properties"],
        },
        "required": ["corrected_text"] + list(slots_schema.get("required", [])),
    }
    if "$defs" in slots_schema:
        combined["$defs"] = slots_schema["$defs"]
    return combined


def _normalize_llm_payload(payload: dict[str, Any], reference_date: date) -> dict[str, Any]:
    """
    LLM JSON을 AdoptionNoticeSlots 검증 가능한 형태로 정규화한다.

    필수 필드가 비어 있어도 Pydantic 검증이 깨지지 않도록 placeholder를 채운다.
    이후 detect_missing_slots가 해당 필드를 missing_slots에 넣는다.
    """
    normalized = dict(payload)

    name = str(normalized.get("name") or "").strip()
    normalized["name"] = name or None

    species = str(normalized.get("species") or "").strip().lower()
    normalized["species"] = species if species in {"dog", "cat", "other"} else None

    breed = str(normalized.get("breed") or "").strip()
    normalized["breed"] = breed if breed else "미상"

    region = str(normalized.get("rescue_region") or "").strip()
    normalized["rescue_region"] = region if region else "미상"

    age = normalized.get("estimated_age")
    if not isinstance(age, dict) or age.get("value") is None:
        normalized["estimated_age"] = {"value": 0, "unit": "년"}
    else:
        unit = str(age.get("unit") or "년").strip() or "년"
        try:
            value = float(age.get("value", 0))
        except (TypeError, ValueError):
            value = 0.0
        normalized["estimated_age"] = {"value": max(value, 0.0), "unit": unit}

    sex = str(normalized.get("sex") or "").strip()
    if sex not in {"수컷", "암컷", "미상"}:
        normalized["sex"] = "미상"

    if normalized.get("is_neutered") is None:
        normalized["is_neutered"] = False

    try:
        weight = float(normalized.get("weight_kg", 0) or 0)
    except (TypeError, ValueError):
        weight = 0.0
    normalized["weight_kg"] = max(weight, 0.0)

    rescue_date = normalized.get("rescue_date")
    if not rescue_date:
        normalized["rescue_date"] = reference_date.isoformat()

    if normalized.get("health_conditions") is None:
        normalized["health_conditions"] = []

    methods = normalized.get("contact_methods")
    if not isinstance(methods, list):
        normalized["contact_methods"] = []
    else:
        cleaned: list[dict[str, str]] = []
        for item in methods:
            if not isinstance(item, dict):
                continue
            value = str(item.get("value") or "").strip()
            if not value:
                continue
            method_type = str(item.get("type") or "other").strip()
            if method_type not in {"phone", "instagram", "kakao", "other"}:
                method_type = "other"
            cleaned.append({"type": method_type, "value": value})
        normalized["contact_methods"] = cleaned

    return normalized


def _correction_response_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "corrected_text": {
                "type": "string",
                "description": "도메인 용어가 보정된 STT 텍스트",
            }
        },
        "required": ["corrected_text"],
    }


class SlotExtractor:
    """Vertex AI Gemini 슬롯 추출기."""

    def __init__(
        self,
        *,
        client: genai.Client | None = None,
        model: str | None = None,
        vocab_path: Path | None = None,
    ) -> None:
        load_dotenv(ROOT / ".env")
        self.model = resolve_model_name(role="slot", model=model)
        self.vocab = load_domain_vocab(vocab_path)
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

    def _generate_json(
        self,
        *,
        system_instruction: str,
        user_content: str,
        response_schema: dict[str, Any],
        model: str | None = None,
    ) -> str | None:
        """구조화된 JSON 응답을 생성하고 원문 텍스트를 반환한다."""
        response = self.client.models.generate_content(
            model=model or self.model,
            contents=user_content,
            config=types.GenerateContentConfig(
                system_instruction=system_instruction,
                temperature=0,
                response_mime_type="application/json",
                response_json_schema=response_schema,
            ),
        )
        return response.text

    def correct_stt_text(self, text: str) -> str:
        """STT 텍스트의 도메인 용어 오인식을 문맥 기반으로 보정한다 (단독 호출용)."""
        text = text.strip()
        if not text:
            return text

        vocab_section = _vocab_terms_for_prompt(self.vocab)
        system_prompt = (
            "당신은 유기동물 보호소 STT 후처리 전문가입니다. "
            "음성 인식 결과에서 품종, 질환, 보호소 용어 등 도메인 용어의 오인식을 "
            "문맥과 아래 용어집을 참고해 표준 표기로 보정하세요.\n\n"
            "규칙:\n"
            "- 의미를 바꾸지 말고, 오인식된 단어만 교정합니다.\n"
            "- 용어집에 있는 표준 표기를 우선 사용합니다.\n"
            "- 예: '심장사상이 음성' → '심장사상충 음성', '슬개골 탈구 이기' → '슬개골 탈구 2기'\n"
            "- 숫자, 지명, 전화번호 등은 원문을 최대한 유지합니다.\n"
            "- 보정할 내용이 없으면 원문을 그대로 반환합니다.\n\n"
            f"{vocab_section}"
        )

        content = self._generate_json(
            system_instruction=system_prompt,
            user_content=text,
            response_schema=_correction_response_schema(),
        )
        if not content:
            return text
        payload = json.loads(content)
        corrected = str(payload.get("corrected_text", text)).strip()
        return corrected or text

    def extract_slots(
        self,
        text: str,
        *,
        reference_date: date | None = None,
        skip_correction: bool = False,
    ) -> SlotExtractionResult:
        """transcribe된 텍스트에서 보정+슬롯 추출을 단일 LLM 호출로 수행한다."""
        raw_text = text.strip()
        if not raw_text:
            raise ValueError("전사 텍스트가 비어 있어 슬롯을 추출할 수 없습니다.")
        ref_date = reference_date or korea_today()

        field_descriptions = "\n".join(
            f"- {meta.name} ({'필수' if meta.required else '선택'}): {meta.description}"
            for meta in SLOT_FIELD_META
        )
        vocab_section = _vocab_terms_for_prompt(self.vocab)

        system_prompt = (
            "당신은 유기동물 보호소 STT 후처리 및 입양 공고 정보 추출 전문가입니다.\n\n"
            "주어진 음성 전사 텍스트에서 두 가지를 동시에 수행하세요:\n"
            "1. 도메인 용어 오인식 보정 (corrected_text 필드)\n"
            "2. 입양 공고 슬롯 추출 (나머지 필드)\n\n"
            "【보정 규칙】\n"
            "- 의미를 바꾸지 말고, 오인식된 단어만 교정합니다.\n"
            "- 용어집에 있는 표준 표기를 우선 사용합니다.\n"
            "- 예: '심장사상이 음성' → '심장사상충 음성', '슬개골 탈구 이기' → '슬개골 탈구 2기'\n"
            "- 보정할 내용이 없으면 원문을 그대로 corrected_text에 반환합니다.\n\n"
            f"{vocab_section}\n\n"
            f"【슬롯 추출 규칙】\n"
            f"기준일: {ref_date.isoformat()} (상대 날짜 '어제', '그제' 등은 이 날짜 기준)\n"
            "- 텍스트에 명시되지 않은 값은 추측하지 마세요.\n"
            "- 이름이 언급되지 않으면 name은 null입니다.\n"
            "- species는 동물 종류나 품종으로 명확히 구분할 수 있을 때만 "
            "개는 dog, 고양이는 cat, 그 외는 other로 반환하세요.\n"
            "- 품종 미언급 시 breed는 빈 문자열('')입니다.\n"
            "- 성별 미언급 시 sex는 '미상'입니다.\n"
            "- 중성화 미언급 시 is_neutered는 false로 둡니다.\n"
            "- 체중 미언급 시 weight_kg는 0입니다. g/그램 단위는 kg으로 변환하세요 (100g→0.1).\n"
            "- estimated_age의 한글 숫자를 아라비아 숫자로 변환하세요: 한=1, 두=2, 세=3, 네=4, 다섯=5. "
            "  복합 표현은 개월로 환산하세요: '1년 2개월' → {value:14, unit:'개월'}. "
            "  예) '두살' → {value:2, unit:'년'}, '1살 3개월' → {value:15, unit:'개월'}.\n"
            "- 구조 지역 미언급 시 rescue_region은 빈 문자열('')입니다.\n"
            "- 구조 일자 미언급 시 rescue_date는 기준일을 사용합니다.\n"
            "- 전화번호, 인스타그램 아이디, 카카오톡 아이디 등 입양 문의 방법이 언급되면 "
            "contact_methods 리스트에 {type, value} 형태로 담으세요.\n"
            "  - type: phone(전화), instagram(인스타), kakao(카카오톡), other(기타)\n"
            "- 문의 방법 미언급 시 contact_methods는 빈 배열([])입니다.\n"
            "- health_conditions는 확인된 질환만 포함하고, 없으면 빈 배열입니다.\n\n"
            f"슬롯 필드:\n{field_descriptions}"
        )

        # Flash 모델로 단일 호출 (보정+추출 통합)
        flash_model = resolve_model_name(role="askback")  # gemini-2.5-flash
        content = self._generate_json(
            system_instruction=system_prompt,
            user_content=raw_text,
            response_schema=_slot_response_schema(),
            model=flash_model,
        )
        if not content:
            raise RuntimeError("슬롯 추출 LLM 응답이 비어 있습니다.")

        try:
            payload = json.loads(content)
            corrected_text = str(payload.pop("corrected_text", raw_text) or raw_text).strip() or raw_text
            slots = AdoptionNoticeSlots.model_validate(
                _normalize_llm_payload(payload, ref_date)
            )
        except (ValidationError, json.JSONDecodeError) as exc:
            raise RuntimeError(f"슬롯 파싱/검증 실패: {exc}") from exc

        missing_slots = detect_missing_slots(
            slots,
            corrected_text,
            reference_date=ref_date,
        )
        return SlotExtractionResult(
            raw_text=raw_text,
            corrected_text=corrected_text,
            slots=slots,
            missing_slots=missing_slots,
        )


def extract_slots(
    text: str,
    *,
    reference_date: date | None = None,
    extractor: SlotExtractor | None = None,
) -> SlotExtractionResult:
    """transcribe 텍스트에서 슬롯을 추출하는 편의 함수."""
    worker = extractor or SlotExtractor()
    return worker.extract_slots(text, reference_date=reference_date)


def _demo() -> int:
    sample = (
        "믹스견 추정 3살 수컷, 5kg, 슬개골 탈구 2기, 사람 잘 따름. "
        "어제 OO동 구조"
    )
    print("AdoptAI 슬롯 추출 데모 (Vertex AI / Gemini 2.5 Flash)")
    print(f"입력: {sample}\n")

    try:
        result = extract_slots(sample, reference_date=date(2026, 7, 7))
    except RuntimeError as exc:
        print(f"오류: {exc}")
        return 1

    print(f"보정 텍스트: {result.corrected_text}")
    print(f"슬롯: {result.slots.model_dump_json(indent=2)}")
    print(f"누락/모호 슬롯: {result.missing_slots}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_demo())
