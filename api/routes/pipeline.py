"""재질의 파이프라인 API."""

from __future__ import annotations

import json
import uuid
from dataclasses import dataclass
from datetime import date

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, ValidationError

from llm.askback import (
    DEFAULT_MAX_ROUNDS,
    AskBackEngine,
    generate_question,
    pick_next_slot,
)
from llm.slot_extractor import SlotExtractor, detect_missing_slots
from models.slots import AdoptionNoticeSlots

router = APIRouter(prefix="/pipeline", tags=["pipeline"])

_extractor: SlotExtractor | None = None
_askback: AskBackEngine | None = None


def _get_extractor() -> SlotExtractor:
    global _extractor
    if _extractor is None:
        _extractor = SlotExtractor()
    return _extractor


def _get_askback() -> AskBackEngine:
    global _askback
    if _askback is None:
        worker = _get_extractor()
        _askback = AskBackEngine(client=worker._client, model=worker.model)
    return _askback


@dataclass
class _PipelineSession:
    slots: AdoptionNoticeSlots
    source_text: str
    corrected_text: str
    missing_slots: list[str]
    pending_slot: str | None
    reference_date: date
    rounds: int = 0


_sessions: dict[str, _PipelineSession] = {}


class PipelineStartRequest(BaseModel):
    stt_text: str = Field(min_length=1, description="STT 변환된 텍스트")


class PipelineAnswerRequest(BaseModel):
    session_id: str
    answer: str = Field(min_length=1, description="재질의에 대한 답변")


class PipelineResponse(BaseModel):
    session_id: str
    completed: bool
    question: str | None
    slots: AdoptionNoticeSlots


def _next_question(missing_slots: list[str]) -> tuple[str | None, str | None]:
    pending = pick_next_slot(missing_slots)
    if pending is None:
        return None, None
    return pending, generate_question(pending)


@router.post("/start", response_model=PipelineResponse)
def start_pipeline(body: PipelineStartRequest) -> PipelineResponse:
    """STT 텍스트에서 슬롯을 추출하고, 누락 슬롯이 있으면 첫 재질의를 반환한다."""
    extractor = _get_extractor()
    ref_date = date.today()

    try:
        extraction = extractor.extract_slots(body.stt_text, reference_date=ref_date)
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    session_id = str(uuid.uuid4())
    missing = list(extraction.missing_slots)
    pending_slot, question = _next_question(missing) if missing else (None, None)
    completed = not missing

    _sessions[session_id] = _PipelineSession(
        slots=extraction.slots,
        source_text=extraction.corrected_text,
        corrected_text=extraction.corrected_text,
        missing_slots=missing,
        pending_slot=pending_slot,
        reference_date=ref_date,
    )

    return PipelineResponse(
        session_id=session_id,
        completed=completed,
        question=question,
        slots=extraction.slots,
    )


@router.post("/answer", response_model=PipelineResponse)
def answer_pipeline(body: PipelineAnswerRequest) -> PipelineResponse:
    """재질의 답변을 슬롯에 반영하고, 다음 질문 또는 완료 상태를 반환한다."""
    session = _sessions.get(body.session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="세션을 찾을 수 없습니다.")

    if session.pending_slot is None:
        return PipelineResponse(
            session_id=body.session_id,
            completed=True,
            question=None,
            slots=session.slots,
        )

    askback = _get_askback()
    try:
        updated_slots, updated_source = askback.update_slots(
            session.slots,
            session.pending_slot,
            body.answer,
            session.source_text,
            reference_date=session.reference_date,
        )
    except (RuntimeError, ValidationError, json.JSONDecodeError, KeyError) as exc:
        raise HTTPException(
            status_code=422,
            detail=f"답변을 처리할 수 없습니다: {exc}",
        ) from exc

    session.rounds += 1
    session.slots = updated_slots
    session.source_text = updated_source
    missing = detect_missing_slots(
        updated_slots,
        updated_source,
        reference_date=session.reference_date,
    )
    session.missing_slots = missing

    if not missing:
        session.pending_slot = None
        return PipelineResponse(
            session_id=body.session_id,
            completed=True,
            question=None,
            slots=updated_slots,
        )

    if session.rounds >= DEFAULT_MAX_ROUNDS:
        session.pending_slot = None
        return PipelineResponse(
            session_id=body.session_id,
            completed=False,
            question=None,
            slots=updated_slots,
        )

    pending_slot, question = _next_question(missing)
    session.pending_slot = pending_slot
    return PipelineResponse(
        session_id=body.session_id,
        completed=False,
        question=question,
        slots=updated_slots,
    )
