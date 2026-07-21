"""입양 공고문 생성 API."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query

from api.schemas import FaithfulnessResponse, FlaggedSentenceResponse, NoticeAllResponse, NoticeResponse
from llm.faithfulness_checker import FaithfulnessChecker, check_faithfulness
from llm.notice_generator import (
    GeneratedNotice,
    NoticeGenerator,
    Platform,
    generate_all_notices,
    generate_notice,
)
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


def _to_notice_response(
    notice: GeneratedNotice,
    slots: AdoptionNoticeSlots,
    checker: FaithfulnessChecker,
) -> NoticeResponse:
    faithfulness = check_faithfulness(notice, slots, checker=checker)
    return NoticeResponse(
        title=notice.title,
        body=notice.body,
        info_table=notice.info_table,
        platform=notice.platform,
        faithfulness=FaithfulnessResponse(
            passed=faithfulness.passed,
            flagged_sentences=[
                FlaggedSentenceResponse(**item.to_dict())
                for item in faithfulness.flagged_sentences
            ],
        ),
    )


def build_notice_response(
    slots: AdoptionNoticeSlots,
    platform: Platform = "naver_cafe",
) -> NoticeResponse:
    """슬롯으로 플랫폼별 공고문을 생성하고 Faithfulness 검증 결과를 반환한다."""
    generator = _get_generator()
    checker = _get_checker()
    notice = generate_notice(slots, platform, generator=generator)
    return _to_notice_response(notice, slots, checker)


@router.post("/generate", response_model=NoticeResponse)
def generate_adoption_notice(
    slots: AdoptionNoticeSlots,
    platform: Platform = Query(
        default="naver_cafe",
        description="공고 대상 플랫폼: instagram | daangn | naver_cafe",
    ),
) -> NoticeResponse:
    """완성된 슬롯으로 플랫폼별 입양 공고문을 생성하고 Faithfulness를 검증한다."""
    try:
        return build_notice_response(slots, platform=platform)
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc


@router.post("/generate-all", response_model=NoticeAllResponse)
def generate_all_adoption_notices(slots: AdoptionNoticeSlots) -> NoticeAllResponse:
    """3개 플랫폼(인스타그램, 당근, 네이버 카페) 공고문을 모두 생성한다."""
    try:
        generator = _get_generator()
        checker = _get_checker()
        notices = generate_all_notices(slots, generator=generator)
        return NoticeAllResponse(
            notices={
                platform: _to_notice_response(notice, slots, checker)
                for platform, notice in notices.items()
            }
        )
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc
