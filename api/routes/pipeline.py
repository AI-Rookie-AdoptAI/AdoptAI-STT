"""재질의 파이프라인 API."""

from __future__ import annotations

import json
import logging
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field, ValidationError

from api.routes.notice import build_notice_response
from api.schemas import (
    PipelineCompleteResponse,
    PipelineResponse,
    PipelineStatusResponse,
)
from api.session_store import PipelineSession, pipeline_sessions
from llm.askback import (
    AskBackEngine,
    generate_question,
    pick_next_slot,
)
from llm.confirmation import (
    CONFIRM_PENDING,
    build_slot_confirmation,
    is_affirmative,
)
from llm.slot_extractor import SlotExtractor, detect_missing_slots
from time_utils import korea_today

router = APIRouter(prefix="/pipeline", tags=["pipeline"])
logger = logging.getLogger(__name__)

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


class PipelineStartRequest(BaseModel):
    stt_text: str = Field(min_length=1, description="STT 변환된 텍스트")
    prefill_slots: dict | None = Field(default=None, description="이미 수집된 슬롯 (수정 요청 시 전달)")


class PipelineAnswerRequest(BaseModel):
    session_id: str
    answer: str = Field(min_length=1, description="재질의에 대한 답변")


class PipelineCompleteRequest(BaseModel):
    session_id: str


def _next_question(missing_slots: list[str]) -> tuple[str | None, str | None]:
    pending = pick_next_slot(missing_slots)
    if pending is None:
        return None, None
    return pending, generate_question(pending)


def _question_for_session(session: PipelineSession) -> str | None:
    if session.pending_slot is None:
        return None
    if session.pending_slot == CONFIRM_PENDING:
        return build_slot_confirmation(session.slots)
    return generate_question(session.pending_slot)


def _to_pipeline_response(
    session: PipelineSession,
    *,
    answer_rejected: bool = False,
    rejection_hint: str | None = None,
) -> PipelineResponse:
    question = _question_for_session(session)
    confirmation = (
        question if session.pending_slot == CONFIRM_PENDING else build_slot_confirmation(session.slots)
    )

    return PipelineResponse(
        session_id=session.session_id,
        completed=not session.missing_slots and session.pending_slot is None,
        question=question,
        slots=session.slots,
        corrected_text=session.corrected_text,
        missing_slots=session.missing_slots,
        pending_slot=session.pending_slot,
        confirmation=confirmation,
        ready_for_notice=session.ready_for_notice,
        ttl_remaining_seconds=session.ttl_remaining_seconds,
        answer_rejected=answer_rejected,
        rejection_hint=rejection_hint,
        answered_slots=list(session.answered_slots),
    )


def _advance_after_confirm(session: PipelineSession) -> None:
    """확인 단계가 끝나면 다음 누락 슬롯(또는 완료)으로 진행한다."""
    if not session.missing_slots:
        session.pending_slot = None
        return
    pending_slot, _ = _next_question(session.missing_slots)
    session.pending_slot = pending_slot


def start_pipeline_from_text(stt_text: str, prefill_slots: dict | None = None) -> PipelineResponse:
    """STT 텍스트로 파이프라인을 시작하고 세션을 생성한다."""
    extractor = _get_extractor()
    ref_date = korea_today()

    extraction = extractor.extract_slots(stt_text, reference_date=ref_date)

    # prefill 슬롯이 있으면 새로 추출한 값 위에 기존 값을 merge하되,
    # 새 텍스트에서 추출된 값이 있으면 우선한다.
    merged_slots = extraction.slots
    answered: set[str] = set()
    if prefill_slots:
        try:
            from models.slots import AdoptionNoticeSlots
            # _answered 키는 슬롯 필드가 아니므로 분리
            explicit_answered = set(prefill_slots.pop("_answered", []) or [])
            merged_dict = {**prefill_slots}
            new_dict = extraction.slots.model_dump()
            for k, v in new_dict.items():
                if v not in (None, "미상", "unknown", [], "", 0, 0.0):
                    if isinstance(v, dict) and v.get("value", 1) == 0:
                        continue
                    merged_dict[k] = v
            merged_slots = AdoptionNoticeSlots.model_validate(merged_dict)
            # prefill에 값이 있는 슬롯 + 명시적으로 저장된 answered 슬롯 모두 인정
            answered = explicit_answered | {k for k, v in prefill_slots.items() if v not in (None, "미상", "unknown", [])}
        except Exception:
            pass

    missing = detect_missing_slots(merged_slots, extraction.corrected_text, reference_date=ref_date, answered_slots=answered)
    confirmation = build_slot_confirmation(merged_slots)
    if confirmation:
        pending_slot = CONFIRM_PENDING
    else:
        pending_slot, _ = _next_question(missing) if missing else (None, None)

    session = pipeline_sessions.create(
        raw_text=extraction.raw_text,
        corrected_text=extraction.corrected_text,
        slots=merged_slots,
        missing_slots=missing,
        pending_slot=pending_slot,
        reference_date=ref_date,
    )
    session.answered_slots = answered
    pipeline_sessions.save(session)
    return _to_pipeline_response(session)


@router.post("/start", response_model=PipelineResponse)
def start_pipeline(body: PipelineStartRequest) -> PipelineResponse:
    """STT 텍스트에서 슬롯을 추출하고, 누락 슬롯이 있으면 첫 재질의를 반환한다."""
    try:
        return start_pipeline_from_text(body.stt_text, prefill_slots=body.prefill_slots)
    except RuntimeError as exc:
        logger.exception("Pipeline start failed")
        raise HTTPException(status_code=500, detail="슬롯 추출에 실패했습니다.") from exc


@router.post("/answer", response_model=PipelineResponse)
def answer_pipeline(body: PipelineAnswerRequest) -> PipelineResponse:
    """재질의 답변을 슬롯에 반영하고, 다음 질문 또는 완료 상태를 반환한다."""
    session = pipeline_sessions.get(body.session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="세션을 찾을 수 없거나 만료되었습니다.")

    if session.pending_slot is None:
        if session.missing_slots:
            session.pending_slot, _ = _next_question(session.missing_slots)
            pipeline_sessions.save(session)
        return _to_pipeline_response(session)

    # 1) 자유 발화 요약 확인 단계
    if session.pending_slot == CONFIRM_PENDING:
        session.rounds += 1
        if is_affirmative(body.answer):
            _advance_after_confirm(session)
        else:
            # 부정·수정 발화 → 원문+수정으로 슬롯 재추출 후 누락 슬롯 재질문
            extractor = _get_extractor()
            merged = f"{session.source_text}\n{body.answer.strip()}"
            try:
                extraction = extractor.extract_slots(
                    merged,
                    reference_date=session.reference_date,
                )
            except RuntimeError as exc:
                raise HTTPException(
                    status_code=422,
                    detail=f"확인 수정을 처리할 수 없습니다: {exc}",
                ) from exc
            session.slots = extraction.slots
            session.source_text = extraction.corrected_text
            session.corrected_text = extraction.corrected_text
            session.raw_text = extraction.raw_text
            session.missing_slots = list(extraction.missing_slots)
            _advance_after_confirm(session)

        pipeline_sessions.save(session)
        return _to_pipeline_response(session)

    askback = _get_askback()
    try:
        updated_slots, updated_source, is_relevant, rejection_hint = askback.update_slots(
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

    if not is_relevant:
        # 슬롯 업데이트 없이 같은 질문 유지, 재질의 안내 포함
        pipeline_sessions.save(session)
        return _to_pipeline_response(session, answer_rejected=True, rejection_hint=rejection_hint)

    session.rounds += 1
    session.slots = updated_slots
    session.source_text = updated_source
    session.answered_slots = session.answered_slots | {session.pending_slot}
    missing = detect_missing_slots(
        updated_slots,
        updated_source,
        reference_date=session.reference_date,
        answered_slots=session.answered_slots,
    )
    session.missing_slots = missing

    if not missing:
        session.pending_slot = None
    else:
        pending_slot, _ = _next_question(missing)
        session.pending_slot = pending_slot

    pipeline_sessions.save(session)
    return _to_pipeline_response(session)


@router.get("/status/{session_id}", response_model=PipelineStatusResponse)
def get_pipeline_status(session_id: str) -> PipelineStatusResponse:
    """세션 상태를 조회한다."""
    session = pipeline_sessions.get(session_id)
    if session is None:
        return PipelineStatusResponse(
            session_id=session_id,
            exists=False,
            completed=False,
            ready_for_notice=False,
        )

    return PipelineStatusResponse(
        session_id=session_id,
        exists=True,
        completed=not session.missing_slots and session.pending_slot is None,
        ready_for_notice=session.ready_for_notice,
        missing_slots=session.missing_slots,
        pending_slot=session.pending_slot,
        rounds=session.rounds,
        ttl_remaining_seconds=session.ttl_remaining_seconds,
    )


@router.post("/complete", response_model=PipelineCompleteResponse)
def complete_pipeline(body: PipelineCompleteRequest) -> PipelineCompleteResponse:
    """
    세션의 현재 슬롯으로 공고문을 생성하고 Faithfulness를 검증한다.

    재질의가 진행 중(pending_slot 존재)이면 409를 반환한다.
    """
    session = pipeline_sessions.get(body.session_id)
    if session is None:
        raise HTTPException(status_code=404, detail="세션을 찾을 수 없거나 만료되었습니다.")

    if session.pending_slot is not None or session.missing_slots:
        raise HTTPException(
            status_code=409,
            detail=(
                f"필수 정보가 아직 부족합니다 (missing: {', '.join(session.missing_slots)}). "
                "POST /pipeline/answer로 답변을 완료한 뒤 호출하세요."
            ),
        )

    try:
        notice = build_notice_response(session.slots)
    except RuntimeError as exc:
        logger.exception("Notice generation failed")
        raise HTTPException(status_code=500, detail="공고 생성에 실패했습니다.") from exc

    return PipelineCompleteResponse(
        session_id=body.session_id,
        slots=session.slots,
        notice=notice,
    )
