"""API 공통 응답 스키마."""

from __future__ import annotations

from pydantic import BaseModel, Field

from models.slots import AdoptionNoticeSlots


class FlaggedSentenceResponse(BaseModel):
    sentence: str
    label: str
    reason: str


class FaithfulnessResponse(BaseModel):
    passed: bool
    flagged_sentences: list[FlaggedSentenceResponse] = Field(default_factory=list)


class NoticeResponse(BaseModel):
    title: str
    body: str
    info_table: dict[str, str]
    platform: str
    faithfulness: FaithfulnessResponse


class NoticeAllResponse(BaseModel):
    notices: dict[str, NoticeResponse]


class PipelineResponse(BaseModel):
    session_id: str
    completed: bool
    question: str | None
    slots: AdoptionNoticeSlots
    corrected_text: str
    missing_slots: list[str] = Field(default_factory=list)
    pending_slot: str | None = None
    confirmation: str | None = Field(
        default=None,
        description="자유 발화 요약 확인 TTS 문구. pending_slot=_confirm 일 때 question과 동일",
    )
    ready_for_notice: bool = False
    ttl_remaining_seconds: int = 0
    answer_rejected: bool = False
    rejection_hint: str | None = None
    answered_slots: list[str] = Field(default_factory=list)


class PipelineStatusResponse(BaseModel):
    session_id: str
    exists: bool
    completed: bool
    ready_for_notice: bool
    missing_slots: list[str] = Field(default_factory=list)
    pending_slot: str | None = None
    rounds: int = 0
    ttl_remaining_seconds: int = 0


class PipelineCompleteResponse(BaseModel):
    session_id: str
    slots: AdoptionNoticeSlots
    notice: NoticeResponse


class SttTranscribeResponse(BaseModel):
    stt_text: str
    use_prompt: bool


class SttTranscribeAndStartResponse(SttTranscribeResponse):
    session_id: str
    completed: bool
    question: str | None
    slots: AdoptionNoticeSlots
    corrected_text: str
    missing_slots: list[str] = Field(default_factory=list)
    pending_slot: str | None = None
    confirmation: str | None = None
    ready_for_notice: bool = False
    ttl_remaining_seconds: int = 0
    answer_rejected: bool = False
    rejection_hint: str | None = None
