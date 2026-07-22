"""api/session_store.py 단위 테스트."""

from __future__ import annotations

import sys
import time
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.session_store import SessionStore
from models.slots import AdoptionNoticeSlots


def _make_slots() -> AdoptionNoticeSlots:
    return AdoptionNoticeSlots.model_validate(
        {
            "breed": "믹스견",
            "estimated_age": {"value": 3, "unit": "년"},
            "sex": "수컷",
            "is_neutered": False,
            "weight_kg": 5.0,
            "rescue_region": "대현동",
            "rescue_date": "2026-07-13",
            "contact_methods": [{"type": "phone", "value": "064-710-4805"}],
        }
    )


class TestSessionStore:
    def test_create_and_get(self) -> None:
        from datetime import date

        store = SessionStore(ttl_seconds=60)
        session = store.create(
            raw_text="test",
            corrected_text="test",
            slots=_make_slots(),
            missing_slots=["is_neutered"],
            pending_slot="is_neutered",
            reference_date=date(2026, 7, 14),
        )

        fetched = store.get(session.session_id)
        assert fetched is not None
        assert fetched.session_id == session.session_id
        assert fetched.pending_slot == "is_neutered"
        assert fetched.ttl_remaining_seconds > 0

    def test_expired_session_returns_none(self) -> None:
        from datetime import date

        store = SessionStore(ttl_seconds=1)
        session = store.create(
            raw_text="test",
            corrected_text="test",
            slots=_make_slots(),
            missing_slots=[],
            pending_slot=None,
            reference_date=date(2026, 7, 14),
        )
        session.expires_at = time.time() - 1
        store._sessions[session.session_id] = session

        assert store.get(session.session_id) is None

    def test_not_ready_for_notice_while_required_slots_are_missing(self) -> None:
        from datetime import date

        store = SessionStore(ttl_seconds=60)
        session = store.create(
            raw_text="test",
            corrected_text="test",
            slots=_make_slots(),
            missing_slots=["contact_methods"],
            pending_slot=None,
            reference_date=date(2026, 7, 14),
        )
        assert session.ready_for_notice is False

        session.missing_slots = []
        assert session.ready_for_notice is True
