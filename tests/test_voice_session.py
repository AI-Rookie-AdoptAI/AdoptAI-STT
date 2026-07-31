"""핸즈프리 음성 세션·TTS/STT 가드 단위 테스트."""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm.voice_session import FRONTEND_PROVIDED_FIELDS, run_voice_session
from stt.listen import TtsActiveError, listen
from tts.speak import INTRO_LINES, is_tts_active


REFERENCE_DATE = date(2026, 7, 14)


def _mock_vertex(responses: list[dict]) -> MagicMock:
    client = MagicMock()
    client.models.generate_content.side_effect = [
        MagicMock(text=json.dumps(payload, ensure_ascii=False)) for payload in responses
    ]
    return client


class TestIntroAndFrontendFields:
    def test_intro_does_not_list_slots(self) -> None:
        joined = " ".join(INTRO_LINES)
        assert "자유롭게" in joined
        # 슬롯 이름을 하나씩 읽어주지 않는다
        for banned in ("품종", "나이", "체중", "중성화", "shelter_name"):
            assert banned not in joined

    def test_frontend_fields_excluded_from_stt_askback(self) -> None:
        assert "shelter_name" in FRONTEND_PROVIDED_FIELDS
        assert "protection_start_date" in FRONTEND_PROVIDED_FIELDS
        assert "vaccination_status" in FRONTEND_PROVIDED_FIELDS
        assert "checkup_status" in FRONTEND_PROVIDED_FIELDS


class TestTtsSttGuard:
    def test_listen_refuses_while_tts_active(self) -> None:
        with patch("stt.listen.is_tts_active", return_value=True):
            with pytest.raises(TtsActiveError):
                listen()

    def test_is_tts_active_default_false(self) -> None:
        assert is_tts_active() is False


class TestVoiceSessionFlow:
    def test_freeform_then_ask_only_missing(self) -> None:
        """자유 발화 후 누락 슬롯만 TTS→STT로 채운다."""
        freeform = (
            "초코, 3살 푸들, 사람을 좋아해요. 중성화 되어 있고 4kg, "
            "어제 대현동에서 구조했습니다."
        )
        # extract: correction + slots (missing sex, contact_methods)
        extract_slots = {
            "breed": "푸들",
            "estimated_age": {"value": 3, "unit": "년"},
            "sex": "미상",
            "is_neutered": True,
            "weight_kg": 4.0,
            "appearance": "갈색 단모",
            "health_conditions": ["특이사항 없음"],
            "personality_notes": "사람을 좋아해요",
            "rescue_region": "대현동",
            "rescue_date": "2026-07-13",
            "contact_methods": [],
        }
        client = _mock_vertex(
            [
                {"corrected_text": freeform, **extract_slots},
                {"sex": "수컷"},
                {"contact_methods": [{"type": "phone", "value": "064-710-4805"}]},
                # notice
                {
                    "title": "푸들 초코 입양 공고",
                    "body": "푸들입니다.",
                    "info_table": {
                        "품종": "푸들",
                        "추정나이": "3년",
                        "성별": "수컷",
                        "중성화": "완료",
                        "체중": "4kg",
                        "외형": "-",
                        "건강상태": "-",
                        "성격/특이사항": "사람을 좋아해요",
                        "구조지역": "대현동",
                        "구조일자": "2026-07-13",
                        "연락처": "064-710-4805",
                    },
                },
                # faithfulness
                {
                    "results": [
                        {
                            "sentence": "푸들 초코 입양 공고",
                            "label": "entailment",
                            "introduces_unsupported_fact": False,
                            "reason": "ok",
                        },
                        {
                            "sentence": "푸들입니다.",
                            "label": "entailment",
                            "introduces_unsupported_fact": False,
                            "reason": "ok",
                        },
                    ]
                },
            ]
        )

        spoken: list[str] = []
        stt_turns = iter(
            [
                freeform,
                "네 맞아요",
                "수컷이에요",
                "문의는 064-710-4805 입니다",
            ]
        )

        from llm.askback import AskBackEngine
        from llm.faithfulness_checker import FaithfulnessChecker
        from llm.notice_generator import NoticeGenerator
        from llm.slot_extractor import SlotExtractor

        extractor = SlotExtractor(client=client)
        askback = AskBackEngine(client=client)
        generator = NoticeGenerator(client=client)
        checker = FaithfulnessChecker(client=client)

        result = run_voice_session(
            reference_date=REFERENCE_DATE,
            speak_fn=lambda t: spoken.append(t),
            listen_fn=lambda: next(stt_turns),
            extractor=extractor,
            askback=askback,
            generator=generator,
            checker=checker,
            max_rounds=5,
        )

        # 안내 TTS가 먼저
        assert spoken[:4] == list(INTRO_LINES)
        # 요약 확인 TTS가 재질문보다 먼저
        assert result.confirmation is not None
        assert spoken[4] == result.confirmation
        assert result.confirmation_answer == "네 맞아요"
        # 재질문은 누락 슬롯만 (성별, 문의 등)
        ask_texts = spoken[5:]
        assert any("성별" in t for t in ask_texts)
        assert result.freeform_text == freeform
        assert result.completed
        assert result.missing_slots == []
        assert result.slots.sex.value == "수컷"
        assert result.slots.contact_methods[0].value == "064-710-4805"
        assert result.notice is not None
        # 이미 채운 중성화·체중 등은 다시 묻지 않음
        assert not any("중성화" in t for t in ask_texts)
        assert not any("체중" in t for t in ask_texts)
