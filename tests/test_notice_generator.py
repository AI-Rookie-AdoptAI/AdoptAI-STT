"""llm/notice_generator.py, llm/faithfulness_checker.py 단위 테스트."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from unittest.mock import MagicMock

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm.faithfulness_checker import (
    NLI_LABEL_CONTRADICTION,
    NLI_LABEL_ENTAILMENT,
    NLI_LABEL_NEUTRAL,
    FaithfulnessChecker,
    check_faithfulness,
    extract_notice_sentences,
    should_flag_sentence,
)
from llm.notice_generator import (
    GeneratedNotice,
    NoticeGenerator,
    format_contact_methods,
    generate_notice,
)
from models.slots import AdoptionNoticeSlots, ContactMethod

SAMPLE_NOTICE_PAYLOAD = {
    "title": "말티즈 수컷 입양 공고",
    "body": (
        "경남 창원시 성산구 대방동에서 구조된 말티즈 수컷입니다. "
        "추정 나이 11년, 체중 3kg이며 중성화를 완료했습니다. "
        "심장사상충 치료 이력이 있으며, 사람을 잘 따르는 온순한 성격입니다."
    ),
    "info_table": {
        "품종": "말티즈",
        "추정나이": "11년",
        "성별": "수컷",
        "중성화": "완료",
        "체중": "3.0kg",
        "외형": "흰색",
        "건강상태": "심장사상충",
        "성격/특이사항": "사람을 잘 따름, 온순함",
        "구조지역": "경남 창원시 성산구 대방동",
        "구조일자": "2026-06-30",
        "연락처": "064-710-4805",
    },
}


def _make_slots(**overrides) -> AdoptionNoticeSlots:
    base = {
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
    base.update(overrides)
    return AdoptionNoticeSlots.model_validate(base)


def _mock_vertex_client(responses: list[dict]) -> MagicMock:
    client = MagicMock()
    client.models.generate_content.side_effect = [
        MagicMock(text=json.dumps(payload, ensure_ascii=False)) for payload in responses
    ]
    return client


def _make_notice(platform: str = "naver_cafe") -> GeneratedNotice:
    return GeneratedNotice(
        title=SAMPLE_NOTICE_PAYLOAD["title"],
        body=SAMPLE_NOTICE_PAYLOAD["body"],
        info_table=dict(SAMPLE_NOTICE_PAYLOAD["info_table"]),
        platform=platform,
    )


class TestNoticeGenerator:
    def test_generate_notice_from_slots(self) -> None:
        slots = _make_slots()
        client = _mock_vertex_client([SAMPLE_NOTICE_PAYLOAD])
        generator = NoticeGenerator(client=client)

        notice = generate_notice(slots, "naver_cafe", generator=generator)

        assert notice.title == SAMPLE_NOTICE_PAYLOAD["title"]
        assert notice.platform == "naver_cafe"
        assert "말티즈" in notice.body
        assert notice.info_table["품종"] == "말티즈"
        assert notice.info_table["연락처"] == format_contact_methods(slots.contact_methods)
        client.models.generate_content.assert_called_once()

    def test_format_contact_methods_combines_multiple_channels(self) -> None:
        methods = [
            ContactMethod(type="phone", value="02-1234-5678"),
            ContactMethod(type="kakao", value="adopt_ai"),
        ]
        assert format_contact_methods(methods) == "02-1234-5678 / 카카오톡 adopt_ai"

    def test_format_contact_methods_empty_returns_placeholder(self) -> None:
        assert format_contact_methods([]) == "정보 없음"

    def test_generate_info_table_contact_overrides_llm_output(self) -> None:
        slots = _make_slots(
            contact_methods=[
                {"type": "phone", "value": "02-1234-5678"},
                {"type": "kakao", "value": "adopt_ai"},
            ]
        )
        payload = dict(SAMPLE_NOTICE_PAYLOAD)
        payload["info_table"] = dict(payload["info_table"])
        payload["info_table"]["연락처"] = "LLM이 만든 잘못된 연락처"
        client = _mock_vertex_client([payload])
        generator = NoticeGenerator(client=client)

        notice = generate_notice(slots, "naver_cafe", generator=generator)

        assert notice.info_table["연락처"] == "02-1234-5678 / 카카오톡 adopt_ai"

    def test_generate_all_platforms(self) -> None:
        slots = _make_slots()
        client = _mock_vertex_client(
            [SAMPLE_NOTICE_PAYLOAD, SAMPLE_NOTICE_PAYLOAD, SAMPLE_NOTICE_PAYLOAD]
        )
        generator = NoticeGenerator(client=client)

        notices = generator.generate_all(slots)

        assert set(notices.keys()) == {"instagram", "daangn", "naver_cafe"}
        assert all(n.platform == p for p, n in notices.items())
        assert client.models.generate_content.call_count == 3

    def test_extract_notice_sentences_includes_title_and_body(self) -> None:
        notice = _make_notice()
        sentences = extract_notice_sentences(notice)
        assert sentences[0] == notice.title
        assert len(sentences) >= 2


class TestFaithfulnessChecker:
    def test_should_flag_sentence_policy(self) -> None:
        assert should_flag_sentence(NLI_LABEL_CONTRADICTION, introduces_unsupported_fact=False)
        assert should_flag_sentence(NLI_LABEL_CONTRADICTION, introduces_unsupported_fact=True)
        assert should_flag_sentence(NLI_LABEL_NEUTRAL, introduces_unsupported_fact=True)
        assert not should_flag_sentence(NLI_LABEL_NEUTRAL, introduces_unsupported_fact=False)
        assert not should_flag_sentence(NLI_LABEL_ENTAILMENT, introduces_unsupported_fact=False)

    def test_faithfulness_passes_when_all_entailed(self) -> None:
        slots = _make_slots()
        notice = _make_notice()
        sentences = extract_notice_sentences(notice)
        nli_payload = {
            "results": [
                {
                    "sentence": sentence,
                    "label": NLI_LABEL_ENTAILMENT,
                    "introduces_unsupported_fact": False,
                    "reason": "슬롯 데이터와 일치",
                }
                for sentence in sentences
            ]
        }
        client = _mock_vertex_client([nli_payload])
        checker = FaithfulnessChecker(client=client)

        result = check_faithfulness(notice, slots, checker=checker)

        assert result.passed is True
        assert result.flagged_sentences == []

    def test_slot_based_neutral_paraphrase_passes(self) -> None:
        """슬롯 건강 정보를 재서술한 neutral 문장은 플래그하지 않는다."""
        slots = _make_slots(health_conditions=["슬개골 탈구"])
        sentence = "구조 당시 확인된 건강 상태는 슬개골 탈구 2기입니다"
        notice = GeneratedNotice(
            title="믹스견 입양 공고",
            body=sentence,
            info_table=_make_notice().info_table,
            platform="naver_cafe",
        )
        nli_payload = {
            "results": [
                {
                    "sentence": notice.title,
                    "label": NLI_LABEL_ENTAILMENT,
                    "introduces_unsupported_fact": False,
                    "reason": "제목은 허용",
                },
                {
                    "sentence": sentence,
                    "label": NLI_LABEL_NEUTRAL,
                    "introduces_unsupported_fact": False,
                    "reason": "슬롯 health_conditions의 재서술",
                },
            ]
        }
        client = _mock_vertex_client([nli_payload])
        checker = FaithfulnessChecker(client=client)

        result = check_faithfulness(notice, slots, checker=checker)

        assert result.passed is True
        assert result.flagged_sentences == []

    def test_faithfulness_fails_when_hallucination_detected(self) -> None:
        slots = _make_slots()
        notice = GeneratedNotice(
            title="말티즈 수컷 입양 공고",
            body="활발하고 장난기 많은 말티즈입니다.",
            info_table=_make_notice().info_table,
            platform="naver_cafe",
        )
        sentences = extract_notice_sentences(notice)
        nli_payload = {
            "results": [
                {
                    "sentence": sentences[0],
                    "label": NLI_LABEL_ENTAILMENT,
                    "introduces_unsupported_fact": False,
                    "reason": "제목은 슬롯과 일치",
                },
                {
                    "sentence": sentences[1],
                    "label": NLI_LABEL_NEUTRAL,
                    "introduces_unsupported_fact": True,
                    "reason": "슬롯에 없는 성격 묘사(활발하고 장난기 많음)가 추가됨",
                },
            ]
        }
        client = _mock_vertex_client([nli_payload])
        checker = FaithfulnessChecker(client=client)

        result = check_faithfulness(notice, slots, checker=checker)

        assert result.passed is False
        assert len(result.flagged_sentences) == 1
        assert result.flagged_sentences[0].label == NLI_LABEL_NEUTRAL
        assert "장난기" in result.flagged_sentences[0].reason or "활발" in result.flagged_sentences[0].reason

    def test_contradiction_is_flagged(self) -> None:
        slots = _make_slots()
        notice = _make_notice()
        client = _mock_vertex_client(
            [
                {
                    "results": [
                        {
                            "sentence": notice.title,
                            "label": NLI_LABEL_CONTRADICTION,
                            "introduces_unsupported_fact": False,
                            "reason": "품종 불일치",
                        }
                    ]
                }
            ]
        )
        checker = FaithfulnessChecker(client=client)

        result = checker.check(notice, slots, sentences=[notice.title])

        assert result.passed is False
        assert result.flagged_sentences[0].label == NLI_LABEL_CONTRADICTION
