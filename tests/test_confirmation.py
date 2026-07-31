"""요약 확인 TTS·긍정/부정 판별 단위 테스트."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm.confirmation import (
    CONFIRM_PENDING,
    build_slot_confirmation,
    is_affirmative,
    is_correction,
)
from models.slots import AdoptionNoticeSlots


SAMPLE = {
    "breed": "푸들",
    "estimated_age": {"value": 3, "unit": "년"},
    "sex": "수컷",
    "is_neutered": True,
    "weight_kg": 4.0,
    "rescue_region": "대현동",
    "rescue_date": "2026-07-13",
    "contact_methods": [{"type": "phone", "value": "064-710-4805"}],
}


class TestConfirmation:
    def test_build_confirmation_summary(self) -> None:
        slots = AdoptionNoticeSlots.model_validate(SAMPLE)
        text = build_slot_confirmation(slots)
        assert text is not None
        assert "푸들" in text
        assert "수컷" in text
        assert "3살" in text
        assert "4kg" in text
        assert "대현동" in text
        assert text.endswith("맞나요?")

    def test_skip_unknown_sex(self) -> None:
        slots = AdoptionNoticeSlots.model_validate({**SAMPLE, "sex": "미상"})
        text = build_slot_confirmation(slots)
        assert text is not None
        assert "미상" not in text

    def test_affirmative(self) -> None:
        assert is_affirmative("네 맞아요")
        assert is_affirmative("예")
        assert is_affirmative("맞습니다")
        assert not is_affirmative("아니요 암컷이에요")
        assert not is_affirmative("")

    def test_correction(self) -> None:
        assert is_correction("아니요 암컷이에요")
        assert is_correction("성별이 틀렸어요 암컷입니다")
        assert not is_correction("네 맞아요")

    def test_confirm_pending_constant(self) -> None:
        assert CONFIRM_PENDING == "_confirm"
