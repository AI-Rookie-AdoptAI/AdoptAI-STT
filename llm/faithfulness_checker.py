"""NLI 기반 입양 공고문 Faithfulness 검증."""

from __future__ import annotations

import json
import os
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv
from google import genai
from google.genai import types
from google.oauth2 import service_account

from llm.notice_generator import GeneratedNotice
from llm.slot_extractor import DEFAULT_LOCATION, DEFAULT_MODEL, VERTEX_SCOPES
from models.slots import AdoptionNoticeSlots

NLI_LABEL_ENTAILMENT = "entailment"
NLI_LABEL_NEUTRAL = "neutral"
NLI_LABEL_CONTRADICTION = "contradiction"

_SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[.!?。])\s+|\n+")


@dataclass
class FlaggedSentence:
    """Faithfulness 검증에서 플래그된 문장."""

    sentence: str
    label: str
    reason: str

    def to_dict(self) -> dict[str, str]:
        return {
            "sentence": self.sentence,
            "label": self.label,
            "reason": self.reason,
        }


@dataclass
class FaithfulnessResult:
    """Faithfulness 검증 결과."""

    passed: bool
    flagged_sentences: list[FlaggedSentence] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "flagged_sentences": [item.to_dict() for item in self.flagged_sentences],
        }


def split_sentences(text: str) -> list[str]:
    """텍스트를 검증 대상 문장 목록으로 분할한다."""
    text = text.strip()
    if not text:
        return []
    parts = _SENTENCE_SPLIT_PATTERN.split(text)
    return [part.strip() for part in parts if part.strip()]


def extract_notice_sentences(notice: GeneratedNotice) -> list[str]:
    """공고문 제목·본문에서 검증 대상 문장을 추출한다."""
    sentences: list[str] = []
    if notice.title.strip():
        sentences.append(notice.title.strip())
    sentences.extend(split_sentences(notice.body))
    return sentences


def _nli_response_schema() -> dict[str, Any]:
    return {
        "type": "object",
        "properties": {
            "results": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "sentence": {"type": "string"},
                        "label": {
                            "type": "string",
                            "enum": [
                                NLI_LABEL_ENTAILMENT,
                                NLI_LABEL_NEUTRAL,
                                NLI_LABEL_CONTRADICTION,
                            ],
                        },
                        "introduces_unsupported_fact": {
                            "type": "boolean",
                            "description": (
                                "슬롯에 없는 새로운 사실·수치·특성을 추가하면 true. "
                                "슬롯 내용의 재서술·관용 표현이면 false."
                            ),
                        },
                        "reason": {"type": "string"},
                    },
                    "required": [
                        "sentence",
                        "label",
                        "introduces_unsupported_fact",
                        "reason",
                    ],
                },
            }
        },
        "required": ["results"],
    }


def should_flag_sentence(label: str, *, introduces_unsupported_fact: bool) -> bool:
    """
    Faithfulness 플래그 여부.

    - contradiction: 항상 플래그
    - neutral: 슬롯에 없는 새 사실을 추가한 경우만 플래그
    - entailment: 통과
    """
    if label == NLI_LABEL_CONTRADICTION:
        return True
    if label == NLI_LABEL_NEUTRAL and introduces_unsupported_fact:
        return True
    return False


def _slots_premise(slots: AdoptionNoticeSlots) -> str:
    return json.dumps(slots.model_dump(mode="json"), ensure_ascii=False, indent=2)


class FaithfulnessChecker:
    """Gemini NLI 기반 Faithfulness 검증기."""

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

    def check(
        self,
        notice: GeneratedNotice,
        slots: AdoptionNoticeSlots,
        *,
        sentences: list[str] | None = None,
    ) -> FaithfulnessResult:
        """
        공고문 각 문장이 슬롯 데이터에 충실한지 NLI로 검증한다.

        플래그 기준:
        - contradiction: 항상 플래그
        - neutral: 슬롯에 없는 새 사실 추가 시에만 플래그
        - 슬롯 기반 재서술·보호소 관용 표현은 통과
        """
        target_sentences = sentences if sentences is not None else extract_notice_sentences(notice)
        if not target_sentences:
            return FaithfulnessResult(passed=True)

        system_prompt = (
            "당신은 유기동물 입양 공고문의 Faithfulness(충실성) 검증을 위한 "
            "자연어 추론(NLI) 전문가입니다. "
            "premise는 슬롯 JSON이고, hypothesis는 공고문 문장입니다.\n\n"
            "라벨 정의:\n"
            "- entailment: 슬롯 사실과 일치하거나 자연스럽게 재서술한 경우, "
            "또는 새 사실을 넣지 않은 보호소 공고의 일반/관용 표현\n"
            "- neutral: 슬롯과 모순되지는 않지만, 슬롯만으로는 확정할 수 없는 내용. "
            "슬롯 사실을 언급한 자연스러운 서술이면 여기에 두되 "
            "introduces_unsupported_fact=false 로 표시하세요.\n"
            "- contradiction: 슬롯 값과 반대되거나 명백히 틀린 내용 "
            "(예: 성별·중성화·질병·지역 불일치)\n\n"
            "introduces_unsupported_fact 규칙 (중요):\n"
            "- true: 슬롯에 전혀 없는 새 사실/수치/특성/사건을 추가 "
            "(예: 슬롯에 없는 '활발하고 장난기 많음', 없는 질병명, 없는 예방접종 완료)\n"
            "- false: 슬롯에 있는 값을 직접·간접 언급한 문장, 또는 관용적 안내 문구\n\n"
            "통과해야 하는 예시 (introduces_unsupported_fact=false):\n"
            "- health_conditions에 '슬개골 탈구'가 있을 때 "
            "'구조 당시 확인된 건강 상태는 슬개골 탈구 2기입니다'\n"
            "- '입양 문의는 아래 연락처로 부탁드립니다', '따뜻한 가족을 기다립니다' 등 "
            "보호소 공고 관용 표현\n"
            "- 품종·나이·체중·중성화·구조 지역 등 슬롯 값의 자연스러운 재서술\n\n"
            "플래그해야 하는 예시 (introduces_unsupported_fact=true 또는 contradiction):\n"
            "- 슬롯 personality_notes와 다른 성격 창작\n"
            "- 슬롯에 없는 예방접종·추가 질환·성격·사연 창작\n"
            "- 슬롯과 반대되는 성별·중성화·품종 등\n\n"
            "입력 문장 순서와 동일한 순서로 results를 반환하세요."
        )

        numbered = "\n".join(
            f"{idx}. {sentence}" for idx, sentence in enumerate(target_sentences, start=1)
        )
        user_content = (
            f"Premise (슬롯 데이터):\n{_slots_premise(slots)}\n\n"
            f"Hypotheses (공고문 문장):\n{numbered}"
        )

        response = self.client.models.generate_content(
            model=self.model,
            contents=user_content,
            config=types.GenerateContentConfig(
                system_instruction=system_prompt,
                temperature=0,
                response_mime_type="application/json",
                response_json_schema=_nli_response_schema(),
            ),
        )
        if not response.text:
            raise RuntimeError("Faithfulness NLI 응답이 비어 있습니다.")

        payload = json.loads(response.text)
        results = payload.get("results", [])
        flagged: list[FlaggedSentence] = []

        for idx, sentence in enumerate(target_sentences):
            if idx < len(results):
                item = results[idx]
                label = str(item.get("label", NLI_LABEL_NEUTRAL))
                reason = str(item.get("reason", ""))
                introduces_unsupported = bool(
                    item.get("introduces_unsupported_fact", label != NLI_LABEL_ENTAILMENT)
                )
            else:
                label = NLI_LABEL_NEUTRAL
                reason = "NLI 결과 누락"
                introduces_unsupported = True

            if should_flag_sentence(
                label, introduces_unsupported_fact=introduces_unsupported
            ):
                flagged.append(
                    FlaggedSentence(sentence=sentence, label=label, reason=reason)
                )

        return FaithfulnessResult(passed=len(flagged) == 0, flagged_sentences=flagged)


def check_faithfulness(
    notice: GeneratedNotice,
    slots: AdoptionNoticeSlots,
    *,
    checker: FaithfulnessChecker | None = None,
) -> FaithfulnessResult:
    """공고문 Faithfulness를 검증하는 편의 함수."""
    worker = checker or FaithfulnessChecker()
    return worker.check(notice, slots)
