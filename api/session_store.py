"""파이프라인 세션 저장소 (인메모리 + TTL)."""

from __future__ import annotations

import os
import time
import uuid
from dataclasses import dataclass, field
from datetime import date

from models.slots import AdoptionNoticeSlots

DEFAULT_SESSION_TTL_SECONDS = int(os.environ.get("SESSION_TTL_SECONDS", "3600"))


@dataclass
class PipelineSession:
    """재질의 파이프라인 세션."""

    session_id: str
    raw_text: str
    corrected_text: str
    slots: AdoptionNoticeSlots
    source_text: str
    missing_slots: list[str]
    pending_slot: str | None
    reference_date: date
    rounds: int = 0
    created_at: float = field(default_factory=time.time)
    expires_at: float = 0.0

    def __post_init__(self) -> None:
        if self.expires_at == 0.0:
            self.expires_at = self.created_at + DEFAULT_SESSION_TTL_SECONDS

    @property
    def is_expired(self) -> bool:
        return time.time() >= self.expires_at

    @property
    def ttl_remaining_seconds(self) -> int:
        return max(0, int(self.expires_at - time.time()))

    @property
    def ready_for_notice(self) -> bool:
        """재질의가 끝났거나 누락 슬롯이 없는 상태."""
        return self.pending_slot is None


class SessionStore:
    """TTL 기반 인메모리 세션 저장소."""

    def __init__(self, *, ttl_seconds: int = DEFAULT_SESSION_TTL_SECONDS) -> None:
        self._ttl_seconds = ttl_seconds
        self._sessions: dict[str, PipelineSession] = {}

    def create(
        self,
        *,
        raw_text: str,
        corrected_text: str,
        slots: AdoptionNoticeSlots,
        missing_slots: list[str],
        pending_slot: str | None,
        reference_date: date,
    ) -> PipelineSession:
        self._cleanup_expired()
        now = time.time()
        session = PipelineSession(
            session_id=str(uuid.uuid4()),
            raw_text=raw_text,
            corrected_text=corrected_text,
            slots=slots,
            source_text=corrected_text,
            missing_slots=list(missing_slots),
            pending_slot=pending_slot,
            reference_date=reference_date,
            created_at=now,
            expires_at=now + self._ttl_seconds,
        )
        self._sessions[session.session_id] = session
        return session

    def get(self, session_id: str) -> PipelineSession | None:
        self._cleanup_expired()
        session = self._sessions.get(session_id)
        if session is None or session.is_expired:
            self._sessions.pop(session_id, None)
            return None
        return session

    def save(self, session: PipelineSession) -> None:
        session.expires_at = time.time() + self._ttl_seconds
        self._sessions[session.session_id] = session

    def delete(self, session_id: str) -> None:
        self._sessions.pop(session_id, None)

    def count(self) -> int:
        self._cleanup_expired()
        return len(self._sessions)

    def _cleanup_expired(self) -> None:
        expired = [sid for sid, s in self._sessions.items() if s.is_expired]
        for sid in expired:
            del self._sessions[sid]


# 앱 전역 단일 저장소 (프로세스 내 공유)
pipeline_sessions = SessionStore()
