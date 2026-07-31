"""파이프라인 세션 저장소 (인메모리 + TTL)."""

from __future__ import annotations

import os
import json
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
    answered_slots: set[str] = field(default_factory=set)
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
        """필수 슬롯이 채워지고 확인·재질문 대기 상태가 아닐 때만 공고 생성 가능."""
        return not self.missing_slots and self.pending_slot is None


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


class RedisSessionStore:
    """Redis-backed session store shared by multiple STT workers."""

    def __init__(self, redis_url: str, *, ttl_seconds: int = DEFAULT_SESSION_TTL_SECONDS) -> None:
        try:
            import redis
        except ImportError as exc:
            raise RuntimeError("REDIS_URL 사용 시 redis 패키지가 필요합니다.") from exc
        self._client = redis.Redis.from_url(redis_url, decode_responses=True)
        self._ttl_seconds = ttl_seconds
        self._prefix = os.environ.get("STT_REDIS_KEY_PREFIX", "adoptai:stt:session:")

    def _key(self, session_id: str) -> str:
        return f"{self._prefix}{session_id}"

    @staticmethod
    def _serialize(session: PipelineSession) -> str:
        return json.dumps(
            {
                "session_id": session.session_id,
                "raw_text": session.raw_text,
                "corrected_text": session.corrected_text,
                "slots": session.slots.model_dump(mode="json"),
                "source_text": session.source_text,
                "missing_slots": session.missing_slots,
                "pending_slot": session.pending_slot,
                "reference_date": session.reference_date.isoformat(),
                "rounds": session.rounds,
                "answered_slots": list(session.answered_slots),
                "created_at": session.created_at,
                "expires_at": session.expires_at,
            },
            ensure_ascii=False,
        )

    @staticmethod
    def _deserialize(payload: str) -> PipelineSession:
        data = json.loads(payload)
        data["slots"] = AdoptionNoticeSlots.model_validate(data["slots"])
        data["reference_date"] = date.fromisoformat(data["reference_date"])
        data["answered_slots"] = set(data.get("answered_slots", []))
        return PipelineSession(**data)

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
        self.save(session)
        return session

    def get(self, session_id: str) -> PipelineSession | None:
        payload = self._client.get(self._key(session_id))
        return self._deserialize(payload) if payload else None

    def save(self, session: PipelineSession) -> None:
        session.expires_at = time.time() + self._ttl_seconds
        self._client.setex(self._key(session.session_id), self._ttl_seconds, self._serialize(session))

    def delete(self, session_id: str) -> None:
        self._client.delete(self._key(session_id))

    def count(self) -> int:
        return sum(1 for _ in self._client.scan_iter(match=f"{self._prefix}*"))


# REDIS_URL이 있으면 다중 워커/재시작에 안전한 Redis를 사용한다.
_redis_url = os.environ.get("REDIS_URL", "").strip()
pipeline_sessions = RedisSessionStore(_redis_url) if _redis_url else SessionStore()
