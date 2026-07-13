"""입양 공고문 생성 API."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from llm.faithfulness_checker import FaithfulnessChecker, check_faithfulness
from llm.notice_generator import NoticeGenerator, generate_notice
from llm.slot_extractor import SlotExtractor
from models.slots import AdoptionNoticeSlots

router = APIRouter(prefix="/notice", tags=["notice"])

_extractor: SlotExtractor | None = None
_generator: NoticeGenerator | None = None
_checker: FaithfulnessChecker | None = None


def _get_extractor() -> SlotExtractor:
    global _extractor
    if _extractor is None:
        _extractor = SlotExtractor()
    return _extractor


def _get_generator() -> NoticeGenerator:
    global _generator
    if _generator is None:
        worker = _get_extractor()
        _generator = NoticeGenerator(client=worker._client, model=worker.model)
    return _generator


def _get_checker() -> FaithfulnessChecker:
    global _checker
    if _checker is None:
        worker = _get_extractor()
        _checker = FaithfulnessChecker(client=worker._client, model=worker.model)
    return _checker


class FlaggedSentenceResponse(BaseModel):
    sentence: str
    label: str
    reason: str


class FaithfulnessResponse(BaseModel):
    passed: bool
    flagged_sentences: list[FlaggedSentenceResponse] = Field(default_factory=list)


class NoticeGenerateResponse(BaseModel):
    title: str
    body: str
    info_table: dict[str, str]
    faithfulness: FaithfulnessResponse


@router.post("/generate", response_model=NoticeGenerateResponse)
def generate_adoption_notice(slots: AdoptionNoticeSlots) -> NoticeGenerateResponse:
    """완성된 슬롯으로 입양 공고문을 생성하고 Faithfulness를 검증한다."""
    generator = _get_generator()
    checker = _get_checker()

    try:
        notice = generate_notice(slots, generator=generator)
        faithfulness = check_faithfulness(notice, slots, checker=checker)
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return NoticeGenerateResponse(
        title=notice.title,
        body=notice.body,
        info_table=notice.info_table,
        faithfulness=FaithfulnessResponse(
            passed=faithfulness.passed,
            flagged_sentences=[
                FlaggedSentenceResponse(**item.to_dict())
                for item in faithfulness.flagged_sentences
            ],
        ),
    )
