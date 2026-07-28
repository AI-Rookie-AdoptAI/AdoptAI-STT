"""llm/slot_extractor.py 단위 테스트."""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm.slot_extractor import (
    SlotExtractor,
    detect_missing_slots,
    load_domain_vocab,
)
from models.slots import AdoptionNoticeSlots

REFERENCE_DATE = date(2026, 7, 7)


def _make_slots(**overrides) -> AdoptionNoticeSlots:
    base = {
        "breed": "믹스견",
        "estimated_age": {"value": 3, "unit": "년"},
        "sex": "수컷",
        "is_neutered": False,
        "weight_kg": 5.0,
        "appearance": "갈색 단모",
        "health_conditions": ["특이사항 없음"],
        "personality_notes": "사람을 잘 따름",
        "rescue_region": "OO동",
        "rescue_date": "2026-07-06",
        "contact_methods": [],
    }
    base.update(overrides)
    return AdoptionNoticeSlots.model_validate(base)


def _mock_client(responses: list[dict]) -> MagicMock:
    """models.generate_content 응답을 순서대로 반환하는 mock Vertex AI client."""
    client = MagicMock()
    client.models.generate_content.side_effect = [
        MagicMock(text=json.dumps(payload, ensure_ascii=False)) for payload in responses
    ]
    return client


SAMPLE_1 = (
    "믹스견 추정 3살 수컷, 5kg, 슬개골 탈구 2기, 사람 잘 따름. "
    "어제 OO동 구조"
)
SAMPLE_1_CORRECTED = (
    "믹스견 추정 3살 수컷, 5kg, 슬개골 탈구 2기, 사람 잘 따름. "
    "어제 OO동 구조"
)
SAMPLE_1_SLOTS = {
    "breed": "믹스견",
    "estimated_age": {"value": 3, "unit": "년"},
    "sex": "수컷",
    "is_neutered": False,
    "weight_kg": 5.0,
    "appearance": None,
    "health_conditions": ["슬개골 탈구"],
    "personality_notes": "사람 잘 따름",
    "rescue_region": "OO동",
    "rescue_date": "2026-07-06",
    "contact_methods": [],
}

SAMPLE_2 = (
    "한국 고양이 암컷, 중성화 완료, 심장사상이 음성, 2.8킬로. "
    "2026년 6월 30일 제주시 일도이동에서 구조. 연락처 064-710-4805"
)
SAMPLE_2_CORRECTED = (
    "한국 고양이 암컷, 중성화 완료, 심장사상충 음성, 2.8킬로. "
    "2026년 6월 30일 제주시 일도이동에서 구조. 연락처 064-710-4805"
)
SAMPLE_2_SLOTS = {
    "breed": "한국 고양이",
    "estimated_age": {"value": 0, "unit": "년"},
    "sex": "암컷",
    "is_neutered": True,
    "weight_kg": 2.8,
    "appearance": None,
    "health_conditions": ["심장사상충 음성"],
    "personality_notes": None,
    "rescue_region": "제주시 일도이동",
    "rescue_date": "2026-06-30",
    "contact_methods": [{"type": "phone", "value": "064-710-4805"}],
}

SAMPLE_3 = (
    "말티즈 수컷, 체중 미상, 중성화 미완료. "
    "경남 창원시 성산구 대방동에서 포획"
)
SAMPLE_3_CORRECTED = SAMPLE_3
SAMPLE_3_SLOTS = {
    "breed": "말티즈",
    "estimated_age": {"value": 0, "unit": "년"},
    "sex": "수컷",
    "is_neutered": False,
    "weight_kg": 0,
    "appearance": None,
    "health_conditions": [],
    "personality_notes": None,
    "rescue_region": "경남 창원시 성산구 대방동",
    "rescue_date": "2026-07-07",
    "contact_methods": [],
}


@pytest.fixture
def vocab() -> dict:
    return load_domain_vocab()


class TestDetectMissingSlots:
    def test_sample1_also_confirms_missing_appearance(self) -> None:
        slots = _make_slots()
        missing = detect_missing_slots(
            slots,
            SAMPLE_1_CORRECTED,
            reference_date=REFERENCE_DATE,
        )
        assert "is_neutered" in missing
        assert "rescue_region" in missing
        assert "contact_methods" in missing
        assert "appearance" in missing
        assert "breed" not in missing
        assert "weight_kg" not in missing

    def test_sample2_also_confirms_missing_optional_details(self) -> None:
        slots = AdoptionNoticeSlots.model_validate(SAMPLE_2_SLOTS)
        missing = detect_missing_slots(
            slots,
            SAMPLE_2_CORRECTED,
            reference_date=REFERENCE_DATE,
        )
        assert "estimated_age" in missing
        assert "contact_methods" not in missing
        assert "is_neutered" not in missing
        assert "appearance" in missing
        assert "personality_notes" in missing

    def test_sample3_missing_weight_age_date_contact(self) -> None:
        slots = _make_slots(
            breed="말티즈",
            estimated_age={"value": 0, "unit": "년"},
            weight_kg=0,
            rescue_region="경남 창원시 성산구 대방동",
            rescue_date="2026-07-07",
        )
        missing = detect_missing_slots(
            slots,
            SAMPLE_3_CORRECTED,
            reference_date=REFERENCE_DATE,
        )
        assert "estimated_age" in missing
        assert "weight_kg" in missing
        assert "rescue_date" in missing
        assert "contact_methods" in missing
        assert "rescue_region" not in missing
        assert {"appearance", "health_conditions", "personality_notes"} <= set(missing)

    def test_optional_details_can_be_explicitly_confirmed_as_unknown(self) -> None:
        slots = _make_slots(
            appearance="미상",
            health_conditions=[],
            personality_notes="미상",
        )
        missing = detect_missing_slots(
            slots,
            "믹스견 3살 수컷 5kg 어제 OO동 구조. 연락처 064-710-4805",
            reference_date=REFERENCE_DATE,
            answered_slots={"appearance", "health_conditions", "personality_notes"},
        )
        assert not {"appearance", "health_conditions", "personality_notes"} & set(missing)

    def test_contact_methods_present_excluded_from_missing(self) -> None:
        slots = _make_slots(
            contact_methods=[{"type": "phone", "value": "064-710-4805"}],
        )
        missing = detect_missing_slots(
            slots,
            "믹스견 3살 수컷 5kg 어제 OO동 구조. 연락처 064-710-4805",
            reference_date=REFERENCE_DATE,
        )
        assert "contact_methods" not in missing


class TestSlotExtractor:
    @pytest.mark.parametrize(
        ("raw", "corrected", "slots_payload", "expected_missing"),
        [
            (
                SAMPLE_1,
                SAMPLE_1_CORRECTED,
                SAMPLE_1_SLOTS,
                {"is_neutered", "rescue_region", "contact_methods", "appearance"},
            ),
            (
                SAMPLE_2,
                SAMPLE_2_CORRECTED,
                SAMPLE_2_SLOTS,
                {"estimated_age", "appearance", "personality_notes"},
            ),
            (
                SAMPLE_3,
                SAMPLE_3_CORRECTED,
                SAMPLE_3_SLOTS,
                {
                    "estimated_age",
                    "weight_kg",
                    "rescue_date",
                    "contact_methods",
                    "appearance",
                    "health_conditions",
                    "personality_notes",
                },
            ),
        ],
        ids=["mix_breed_dog", "korean_cat", "maltese_partial"],
    )
    def test_extract_slots_with_mock_llm(
        self,
        raw: str,
        corrected: str,
        slots_payload: dict,
        expected_missing: set[str],
    ) -> None:
        client = _mock_client(
            [
                {"corrected_text": corrected},
                slots_payload,
            ]
        )
        extractor = SlotExtractor(client=client, model="gemini-2.5-flash")
        result = extractor.extract_slots(raw, reference_date=REFERENCE_DATE)

        assert result.raw_text == raw
        assert result.corrected_text == corrected
        assert result.slots.breed == slots_payload["breed"]
        assert result.slots.sex.value == slots_payload["sex"]
        assert result.slots.weight_kg == slots_payload["weight_kg"]
        assert result.slots.health_conditions == slots_payload["health_conditions"]
        assert set(result.missing_slots) == expected_missing
        assert client.models.generate_content.call_count == 2

    def test_domain_correction_fixes_heartworm_term(self) -> None:
        client = _mock_client([{"corrected_text": "심장사상충 음성"}])
        extractor = SlotExtractor(client=client)
        corrected = extractor.correct_stt_text("심장사상이 음성")
        assert corrected == "심장사상충 음성"

    def test_correct_stt_text_returns_original_on_empty_response(self) -> None:
        client = MagicMock()
        client.models.generate_content.return_value = MagicMock(text=None)

        extractor = SlotExtractor(client=client)
        assert extractor.correct_stt_text("테스트") == "테스트"

    def test_empty_required_slots_become_missing_not_validation_error(self) -> None:
        """breed/rescue_region이 비어 있어도 검증 실패 없이 missing_slots에 들어간다."""
        sparse_slots = {
            "breed": "",
            "estimated_age": {"value": 4, "unit": "개월"},
            "sex": "미상",
            "is_neutered": False,
            "weight_kg": 0,
            "appearance": None,
            "health_conditions": ["슬개골 탈구"],
            "personality_notes": None,
            "rescue_region": "",
            "rescue_date": "2026-07-20",
            "contact_methods": [],
        }
        client = _mock_client(
            [
                {
                    "corrected_text": (
                        "심장사상충 음성이고요, 슬개골 탈구 있어요. "
                        "추정 나이는 개월령으로 4개월령 정도 됩니다."
                    )
                },
                sparse_slots,
            ]
        )
        extractor = SlotExtractor(client=client, model="gemini-2.5-flash")
        result = extractor.extract_slots(
            "심장사상이 음성이고요, 쓸개골 탈구 있어요. 추정 나이는 개월령으로 사계원령 정도 됩니다.",
            reference_date=date(2026, 7, 20),
        )

        assert result.slots.breed == "미상"
        assert result.slots.rescue_region == "미상"
        assert "breed" in result.missing_slots
        assert "rescue_region" in result.missing_slots
        assert "contact_methods" in result.missing_slots

    def test_extract_contact_methods_from_utterance(self) -> None:
        utterance = (
            "믹스견 3살 수컷 5kg, 중성화 안 했어요. 어제 OO동 구조. "
            "문의는 02-1234-5678이나 카카오 adopt_ai로 주세요"
        )
        slots_payload = {
            **SAMPLE_1_SLOTS,
            "is_neutered": False,
            "contact_methods": [
                {"type": "phone", "value": "02-1234-5678"},
                {"type": "kakao", "value": "adopt_ai"},
            ],
        }
        client = _mock_client(
            [
                {"corrected_text": utterance},
                slots_payload,
            ]
        )
        extractor = SlotExtractor(client=client, model="gemini-2.5-flash")
        result = extractor.extract_slots(utterance, reference_date=REFERENCE_DATE)

        assert len(result.slots.contact_methods) == 2
        assert result.slots.contact_methods[0].type.value == "phone"
        assert result.slots.contact_methods[0].value == "02-1234-5678"
        assert result.slots.contact_methods[1].type.value == "kakao"
        assert result.slots.contact_methods[1].value == "adopt_ai"
        assert "contact_methods" not in result.missing_slots


class TestDomainVocab:
    def test_vocab_contains_medical_terms(self, vocab: dict) -> None:
        assert "심장사상충 음성" in vocab["medical_terms"]
        assert "슬개골 탈구" in vocab["medical_terms"]
        assert "믹스견" in vocab["breeds"]
