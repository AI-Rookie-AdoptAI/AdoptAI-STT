"""AdoptAI STT → 슬롯 추출 → 재질의 → 공고문 생성 → Faithfulness 검증 파이프라인."""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm.askback import AskBackEngine, AskBackResult, AskBackRound, DEFAULT_MAX_ROUNDS
from llm.faithfulness_checker import FaithfulnessChecker, FaithfulnessResult, check_faithfulness
from llm.notice_generator import GeneratedNotice, NoticeGenerator, generate_notice
from llm.slot_extractor import SlotExtractor, SlotExtractionResult, extract_slots
from models.slots import AdoptionNoticeSlots

AnswerCallback = Callable[[str, str], str]


@dataclass
class PipelineResult:
    """슬롯 추출 + 재질의 파이프라인 결과."""

    raw_text: str
    corrected_text: str
    slots: AdoptionNoticeSlots
    missing_slots: list[str]
    askback: AskBackResult | None = None
    extraction: SlotExtractionResult | None = None
    completed: bool = False

    @property
    def askback_rounds(self) -> list[AskBackRound]:
        if self.askback is None:
            return []
        return self.askback.rounds


@dataclass
class FullPipelineResult:
    """슬롯 추출 → 재질의 → 공고문 생성 → Faithfulness 검증 전체 결과."""

    pipeline: PipelineResult
    notice: GeneratedNotice | None = None
    faithfulness: FaithfulnessResult | None = None

    @property
    def raw_text(self) -> str:
        return self.pipeline.raw_text

    @property
    def corrected_text(self) -> str:
        return self.pipeline.corrected_text

    @property
    def slots(self) -> AdoptionNoticeSlots:
        return self.pipeline.slots

    @property
    def missing_slots(self) -> list[str]:
        return self.pipeline.missing_slots

    @property
    def completed(self) -> bool:
        return self.pipeline.completed

    @property
    def askback_rounds(self) -> list[AskBackRound]:
        return self.pipeline.askback_rounds


def run_pipeline(
    stt_text: str,
    *,
    reference_date: date | None = None,
    max_rounds: int = DEFAULT_MAX_ROUNDS,
    get_answer: AnswerCallback | None = None,
    extractor: SlotExtractor | None = None,
    askback: AskBackEngine | None = None,
) -> PipelineResult:
    """
    자유 발화 STT 텍스트에서 슬롯을 추출하고, 누락된 필수 슬롯만 재질의한다.

    입력은 한 번에 자유롭게 말한 전사문이다. 슬롯을 미리 나열해 묻지 않는다.
    get_answer(slot_name, question) 콜백으로 부족한 슬롯 답변만 받는다.
    콜백이 None이면 재질의 없이 추출 결과만 반환한다.

    마이크 TTS↔STT 순차 제어가 필요하면 llm.voice_session.run_voice_session 을 사용한다.
    """
    worker = extractor or SlotExtractor()
    askback_engine = askback or AskBackEngine(client=worker._client, model=worker.model)

    extraction = worker.extract_slots(stt_text, reference_date=reference_date)
    result = PipelineResult(
        raw_text=extraction.raw_text,
        corrected_text=extraction.corrected_text,
        slots=extraction.slots,
        missing_slots=list(extraction.missing_slots),
        extraction=extraction,
        completed=not extraction.missing_slots,
    )

    if not extraction.missing_slots or get_answer is None:
        return result

    askback_result = askback_engine.run_askback_loop(
        extraction.slots,
        extraction.corrected_text,
        extraction.missing_slots,
        get_answer=get_answer,
        max_rounds=max_rounds,
        reference_date=reference_date,
    )
    result.askback = askback_result
    result.slots = askback_result.slots
    result.missing_slots = askback_result.missing_slots
    result.completed = askback_result.completed
    return result


def run_full_pipeline(
    stt_text: str,
    *,
    reference_date: date | None = None,
    max_rounds: int = DEFAULT_MAX_ROUNDS,
    get_answer: AnswerCallback | None = None,
    generate_notice_on_complete: bool = True,
    extractor: SlotExtractor | None = None,
    askback: AskBackEngine | None = None,
    generator: NoticeGenerator | None = None,
    checker: FaithfulnessChecker | None = None,
) -> FullPipelineResult:
    """
    STT 텍스트부터 공고문 생성·Faithfulness 검증까지 전체 파이프라인을 실행한다.

    generate_notice_on_complete=False이면 슬롯 추출·재질의까지만 수행한다.
    """
    worker = extractor or SlotExtractor()
    pipeline_result = run_pipeline(
        stt_text,
        reference_date=reference_date,
        max_rounds=max_rounds,
        get_answer=get_answer,
        extractor=worker,
        askback=askback,
    )

    full = FullPipelineResult(pipeline=pipeline_result)
    if not generate_notice_on_complete or not pipeline_result.completed:
        return full

    notice_gen = generator or NoticeGenerator(client=worker._client, model=worker.model)
    faith_checker = checker or FaithfulnessChecker(
        client=worker._client, model=worker.model
    )

    notice = generate_notice(pipeline_result.slots, generator=notice_gen)
    faithfulness = check_faithfulness(notice, pipeline_result.slots, checker=faith_checker)
    full.notice = notice
    full.faithfulness = faithfulness
    return full


def _interactive_answer(slot_name: str, question: str) -> str:
    print(f"\n[{slot_name}] {question}")
    return input("> ").strip()


def _demo() -> int:
    sample = (
        "믹스견 추정 3살 수컷, 5kg, 슬개골 탈구 2기, 사람 잘 따름. "
        "어제 OO동 구조"
    )
    demo_answers = {
        "is_neutered": "중성화 안 했어요",
        "rescue_region": "서울 강남구 역삼동에서 구조했습니다",
        "contact_methods": "064-710-4805",
    }

    def demo_get_answer(slot_name: str, question: str) -> str:
        print(f"\n[{slot_name}] {question}")
        answer = demo_answers.get(slot_name, "")
        if answer:
            print(f"> {answer}")
        return answer

    get_answer = _interactive_answer if sys.stdin.isatty() else demo_get_answer

    print("AdoptAI 전체 파이프라인 (슬롯 추출 + 재질의 + 공고 생성)")
    print(f"입력: {sample}\n")

    try:
        result = run_full_pipeline(
            sample,
            reference_date=date(2026, 7, 7),
            max_rounds=5,
            get_answer=get_answer,
        )
    except RuntimeError as exc:
        print(f"오류: {exc}")
        return 1

    print(f"\n보정 텍스트: {result.corrected_text}")
    print(f"재질의 횟수: {len(result.askback_rounds)}")
    for idx, round_ in enumerate(result.askback_rounds, start=1):
        print(f"  {idx}. [{round_.slot_name}] Q: {round_.question}")
        print(f"     A: {round_.answer}")
    print(f"\n최종 슬롯:\n{result.slots.model_dump_json(indent=2)}")
    print(f"남은 누락 슬롯: {result.missing_slots}")
    print(f"완료 여부: {result.completed}")

    if result.notice:
        print(f"\n공고 제목: {result.notice.title}")
        print(f"공고 본문:\n{result.notice.body}")
    if result.faithfulness:
        print(f"\nFaithfulness 통과: {result.faithfulness.passed}")
        if result.faithfulness.flagged_sentences:
            for item in result.faithfulness.flagged_sentences:
                print(f"  - [{item.label}] {item.sentence}")
    return 0


if __name__ == "__main__":
    raise SystemExit(_demo())
