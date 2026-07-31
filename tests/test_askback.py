"""llm/askback.py 단위 테스트."""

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

from llm.askback import (
    AskBackEngine,
    DEFAULT_MAX_ROUNDS,
    SLOT_PRIORITY,
    SLOT_QUESTION_TEMPLATES,
    get_initial_guide,
    generate_question,
    generate_questions,
    pick_next_slot,
)
from llm.pipeline import run_pipeline
from llm.slot_extractor import SlotExtractor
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


def _mock_vertex_client(responses: list[dict]) -> MagicMock:
    client = MagicMock()
    client.models.generate_content.side_effect = [
        MagicMock(text=json.dumps(payload, ensure_ascii=False)) for payload in responses
    ]
    return client


class TestQuestionGeneration:
    def test_initial_guide_mentions_required_fields(self) -> None:
        guide = get_initial_guide()
        assert guide == (
            "품종, 나이, 성별, 체중, 구조 지역, 보호소 연락처를 "
            "말씀해주시면 바로 공고를 작성해드릴게요!"
        )
        for keyword in ("품종", "나이", "성별", "체중", "구조 지역", "보호소 연락처"):
            assert keyword in guide

    @pytest.mark.parametrize(
        ("slot_name", "expected_fragment"),
        [
            ("breed", "품종"),
            ("is_neutered", "중성화"),
            ("weight_kg", "체중"),
            ("rescue_region", "구조"),
            ("contact_methods", "문의"),
        ],
    )
    def test_generate_question_per_slot(self, slot_name: str, expected_fragment: str) -> None:
        question = generate_question(slot_name)
        assert expected_fragment in question
        assert slot_name in SLOT_QUESTION_TEMPLATES

    def test_pick_next_slot_follows_priority(self) -> None:
        missing = ["contact_methods", "breed", "weight_kg", "is_neutered"]
        assert pick_next_slot(missing) == "breed"

        remaining = ["contact_methods", "weight_kg", "is_neutered"]
        assert pick_next_slot(remaining) == "weight_kg"

    def test_generate_questions_ordered_by_priority(self) -> None:
        missing = ["contact_methods", "breed", "is_neutered"]
        ordered = generate_questions(missing)
        assert [name for name, _ in ordered] == ["breed", "is_neutered", "contact_methods"]
        assert ordered[0][1] == SLOT_QUESTION_TEMPLATES["breed"]

    def test_pick_next_slot_returns_none_when_empty(self) -> None:
        assert pick_next_slot([]) is None

    def test_all_required_slots_have_templates(self) -> None:
        for slot_name in AdoptionNoticeSlots.required_field_names():
            assert slot_name in SLOT_QUESTION_TEMPLATES
            assert slot_name in SLOT_PRIORITY


class TestAskBackLoop:
    def test_max_rounds_stops_with_remaining_missing(self) -> None:
        slots = _make_slots()
        source = "믹스견 3살 수컷 5kg 어제 OO동 구조"
        missing = ["is_neutered", "rescue_region", "contact_methods"]
        answers = iter(
            [
                "중성화 안 했어요",
                "서울 강남구 역삼동",
                "064-111-2222",
                "추가 답변",
                "또 다른 답변",
            ]
        )

        parse_responses = [
            {"is_neutered": False},
            {"rescue_region": "서울 강남구 역삼동"},
            {"contact_methods": [{"type": "phone", "value": "064-111-2222"}]},
            {"is_neutered": False},
            {"rescue_region": "서울 강남구 역삼동"},
        ]
        client = _mock_vertex_client(parse_responses)
        engine = AskBackEngine(client=client)

        def get_answer(_slot: str, _question: str) -> str:
            return next(answers)

        result = engine.run_askback_loop(
            slots,
            source,
            missing,
            get_answer=get_answer,
            max_rounds=2,
            reference_date=REFERENCE_DATE,
        )

        assert len(result.rounds) == 2
        assert result.stopped_reason == "max_rounds"
        assert not result.completed
        assert result.missing_slots  # 아직 남아 있음

    def test_completes_when_all_slots_filled(self) -> None:
        slots = _make_slots(is_neutered=False)
        source = "믹스견 3살 수컷 5kg 어제 OO동 구조"
        missing = ["is_neutered", "rescue_region", "contact_methods"]

        client = _mock_vertex_client(
            [
                {"is_neutered": False},
                {"rescue_region": "서울 강남구 역삼동"},
                {"contact_methods": [{"type": "phone", "value": "064-710-4805"}]},
            ]
        )
        engine = AskBackEngine(client=client)
        answers = {
            "is_neutered": "중성화 안 했어요",
            "rescue_region": "서울 강남구 역삼동",
            "contact_methods": "064-710-4805",
        }

        result = engine.run_askback_loop(
            slots,
            source,
            missing,
            get_answer=lambda slot, _q: answers[slot],
            max_rounds=DEFAULT_MAX_ROUNDS,
            reference_date=REFERENCE_DATE,
        )

        assert result.completed
        assert result.stopped_reason == "all_filled"
        assert result.missing_slots == []
        assert result.slots.rescue_region == "서울 강남구 역삼동"
        assert result.slots.contact_methods[0].value == "064-710-4805"

    def test_update_slots_merges_answer(self) -> None:
        slots = _make_slots()
        client = _mock_vertex_client(
            [{"contact_methods": [{"type": "phone", "value": "064-710-4805"}]}]
        )
        engine = AskBackEngine(client=client)

        updated, source = engine.update_slots(
            slots,
            "contact_methods",
            "064-710-4805",
            "믹스견 3살",
            reference_date=REFERENCE_DATE,
        )

        assert updated.contact_methods[0].value == "064-710-4805"
        assert "064-710-4805" in source

    def test_update_slots_preserves_explicit_no_health_issues(self) -> None:
        slots = _make_slots()
        client = _mock_vertex_client([{"health_conditions": ["특이사항 없음"]}])
        engine = AskBackEngine(client=client)

        updated, _ = engine.update_slots(
            slots,
            "health_conditions",
            "특이사항 없어요",
            "믹스견 3살",
            reference_date=REFERENCE_DATE,
        )

        assert updated.health_conditions == ["특이사항 없음"]

    def test_update_slots_normalizes_blank_required_strings(self) -> None:
        slots = _make_slots()
        client = _mock_vertex_client([{"breed": ""}, {"rescue_region": ""}])
        engine = AskBackEngine(client=client)

        updated_breed, _ = engine.update_slots(
            slots,
            "breed",
            "",
            "빈 응답",
            reference_date=REFERENCE_DATE,
        )
        updated_region, _ = engine.update_slots(
            slots,
            "rescue_region",
            "   ",
            "빈 응답",
            reference_date=REFERENCE_DATE,
        )

        assert updated_breed.breed == "미상"
        assert updated_region.rescue_region == "미상"


class TestPipeline:
    def test_pipeline_runs_askback_when_missing(self) -> None:
        extraction_slots = {
            "breed": "믹스견",
            "estimated_age": {"value": 3, "unit": "년"},
            "sex": "수컷",
            "is_neutered": False,
            "weight_kg": 5.0,
            "appearance": "갈색 단모",
            "health_conditions": ["슬개골 탈구"],
            "personality_notes": "사람 잘 따름",
            "rescue_region": "OO동",
            "rescue_date": "2026-07-06",
            "contact_methods": [],
        }
        extract_client = _mock_vertex_client(
            [
                {
                    "corrected_text": "믹스견 3살 수컷 5kg 어제 OO동 구조",
                    **extraction_slots,
                },
            ]
        )
        askback_client = _mock_vertex_client(
            [
                {"is_neutered": False},
                {"rescue_region": "서울 강남구 역삼동"},
                {"contact_methods": [{"type": "phone", "value": "064-710-4805"}]},
            ]
        )
        extractor = SlotExtractor(client=extract_client)
        askback = AskBackEngine(client=askback_client)
        answers = {
            "is_neutered": "중성화 안 했어요",
            "rescue_region": "서울 강남구 역삼동",
            "contact_methods": "064-710-4805",
        }

        result = run_pipeline(
            "믹스견 3살 수컷 5kg 어제 OO동 구조",
            reference_date=REFERENCE_DATE,
            max_rounds=5,
            get_answer=lambda slot, _q: answers.get(slot, ""),
            extractor=extractor,
            askback=askback,
        )

        assert result.askback is not None
        assert len(result.askback_rounds) >= 1
        assert result.slots.breed == "믹스견"

    def test_pipeline_skips_askback_without_callback(self) -> None:
        extract_client = _mock_vertex_client(
            [
                {
                    "corrected_text": "믹스견",
                    "breed": "믹스견",
                    "estimated_age": {"value": 3, "unit": "년"},
                    "sex": "수컷",
                    "is_neutered": False,
                    "weight_kg": 5.0,
                    "rescue_region": "OO동",
                    "rescue_date": "2026-07-06",
                    "contact_methods": [],
                },
            ]
        )
        extractor = SlotExtractor(client=extract_client)

        result = run_pipeline(
            "믹스견",
            reference_date=REFERENCE_DATE,
            extractor=extractor,
        )

        assert result.askback is None
        assert result.askback_rounds == []
