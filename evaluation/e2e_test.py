"""AdoptAI 전체 파이프라인 E2E 테스트.

STT 텍스트 → 슬롯 추출 → 재질의 → 공고문 생성 → Faithfulness 검증

실행:
    uv run python evaluation/e2e_test.py
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm.askback import AskBackEngine, generate_question, pick_next_slot
from llm.faithfulness_checker import FaithfulnessChecker, check_faithfulness
from llm.notice_generator import NoticeGenerator, generate_notice
from llm.slot_extractor import SlotExtractor, extract_slots

# ---------------------------------------------------------------------------
# 시나리오 설정
# ---------------------------------------------------------------------------

STT_TEXT = (
    "믹스견 추정 3살 수컷, 5kg, 슬개골 탈구 2기. "
    "어제 대현동에서 구조했습니다."
)

# 재질의 시뮬레이션용 미리 정해진 답변
DEMO_ANSWERS: dict[str, str] = {
    "is_neutered": "중성화 안 했어요",
    "shelter_contact": "064-710-4805",
}

REFERENCE_DATE = date(2026, 7, 14)

SEPARATOR = "=" * 60
SUB_SEPARATOR = "-" * 60


def _print_section(step: int, title: str) -> None:
    print(f"\n{SEPARATOR}")
    print(f"  [{step}] {title}")
    print(SEPARATOR)


def _print_json(label: str, data: object) -> None:
    print(f"\n{label}:")
    if hasattr(data, "model_dump_json"):
        print(data.model_dump_json(indent=2))
    elif isinstance(data, dict):
        print(json.dumps(data, ensure_ascii=False, indent=2, default=str))
    else:
        print(data)


def _get_answer(slot_name: str, question: str) -> str:
    """재질의에 미리 정해진 답변을 반환한다."""
    answer = DEMO_ANSWERS.get(slot_name, "")
    print(f"\n  Q [{slot_name}]: {question}")
    if answer:
        print(f"  A: {answer}")
    else:
        print(f"  A: (미리 정해진 답변 없음 — 스킵)")
    return answer


def run_e2e() -> int:
    print(SEPARATOR)
    print("  AdoptAI E2E Pipeline Test")
    print(f"  기준일(reference_date): {REFERENCE_DATE.isoformat()}")
    print(SEPARATOR)

    # ------------------------------------------------------------------
    # 1. STT 텍스트 입력
    # ------------------------------------------------------------------
    _print_section(1, "STT 텍스트 입력")
    print(f"\n입력: {STT_TEXT}")

    # ------------------------------------------------------------------
    # 2. 슬롯 추출
    # ------------------------------------------------------------------
    _print_section(2, "슬롯 추출 (오인식 보정 + 추출)")

    try:
        extractor = SlotExtractor()
        extraction = extract_slots(
            STT_TEXT,
            reference_date=REFERENCE_DATE,
            extractor=extractor,
        )
    except RuntimeError as exc:
        print(f"\n오류: 슬롯 추출 실패 — {exc}")
        return 1

    print(f"\n원문(raw):     {extraction.raw_text}")
    print(f"보정(corrected): {extraction.corrected_text}")
    _print_json("추출된 슬롯", extraction.slots)
    print(f"\n누락/모호 슬롯: {extraction.missing_slots or '(없음)'}")

    # ------------------------------------------------------------------
    # 3. 재질의 시뮬레이션
    # ------------------------------------------------------------------
    _print_section(3, "누락 슬롯 재질의 시뮬레이션")

    slots = extraction.slots
    source_text = extraction.corrected_text
    missing = list(extraction.missing_slots)

    if not missing:
        print("\n누락 슬롯이 없어 재질의를 건너뜁니다.")
        askback_result = None
    else:
        print(f"\n재질의 대상: {missing}")
        print(f"자동 답변 맵: {json.dumps(DEMO_ANSWERS, ensure_ascii=False)}")
        print(f"\n{SUB_SEPARATOR}")

        askback = AskBackEngine(client=extractor._client, model=extractor.model)
        try:
            askback_result = askback.run_askback_loop(
                slots,
                source_text,
                missing,
                get_answer=_get_answer,
                max_rounds=5,
                reference_date=REFERENCE_DATE,
            )
        except RuntimeError as exc:
            print(f"\n오류: 재질의 실패 — {exc}")
            return 1

        print(f"\n{SUB_SEPARATOR}")
        print(f"재질의 횟수: {len(askback_result.rounds)}")
        for idx, round_ in enumerate(askback_result.rounds, start=1):
            print(f"  {idx}. [{round_.slot_name}]")
            print(f"     Q: {round_.question}")
            print(f"     A: {round_.answer}")

        slots = askback_result.slots
        source_text = askback_result.source_text
        missing = askback_result.missing_slots

        print(f"\n남은 누락 슬롯: {missing or '(없음)'}")
        print(f"완료 여부: {askback_result.completed}")
        print(f"종료 사유: {askback_result.stopped_reason}")
        _print_json("갱신된 슬롯", slots)

        if missing:
            pending = pick_next_slot(missing)
            print(
                f"\n경고: 슬롯이 아직 미완성입니다 "
                f"(다음 후보: {pending} / {generate_question(pending) if pending else 'N/A'})."
            )
            print("미완성 슬롯으로 공고문 생성을 계속합니다.")

    # ------------------------------------------------------------------
    # 4. 공고문 생성
    # ------------------------------------------------------------------
    _print_section(4, "입양 공고문 생성")

    generator = NoticeGenerator(client=extractor._client, model=extractor.model)
    try:
        notice = generate_notice(slots, generator=generator)
    except RuntimeError as exc:
        print(f"\n오류: 공고문 생성 실패 — {exc}")
        return 1

    print(f"\n제목(title):\n  {notice.title}")
    print(f"\n본문(body):\n{notice.body}")
    print("\n구조화 정보 표(info_table):")
    for key, value in notice.info_table.items():
        print(f"  {key}: {value}")

    # ------------------------------------------------------------------
    # 5. Faithfulness 검증
    # ------------------------------------------------------------------
    _print_section(5, "Faithfulness 검증 (NLI)")

    checker = FaithfulnessChecker(client=extractor._client, model=extractor.model)
    try:
        faithfulness = check_faithfulness(notice, slots, checker=checker)
    except RuntimeError as exc:
        print(f"\n오류: Faithfulness 검증 실패 — {exc}")
        return 1

    print(f"\npassed: {faithfulness.passed}")
    if faithfulness.flagged_sentences:
        print(f"flagged_sentences ({len(faithfulness.flagged_sentences)}건):")
        for idx, item in enumerate(faithfulness.flagged_sentences, start=1):
            print(f"  {idx}. [{item.label}] {item.sentence}")
            print(f"     이유: {item.reason}")
    else:
        print("flagged_sentences: (없음)")

    # ------------------------------------------------------------------
    # 요약
    # ------------------------------------------------------------------
    _print_section(0, "E2E 요약")
    print(f"\n  STT 입력 길이     : {len(STT_TEXT)}자")
    print(f"  초기 누락 슬롯    : {extraction.missing_slots}")
    if askback_result is not None:
        print(f"  재질의 라운드     : {len(askback_result.rounds)}")
        print(f"  슬롯 완성 여부    : {askback_result.completed}")
    else:
        print("  재질의 라운드     : 0 (불필요)")
        print("  슬롯 완성 여부    : True")
    print(f"  공고 제목         : {notice.title}")
    print(f"  Faithfulness 통과 : {faithfulness.passed}")
    print(f"  플래그 문장 수    : {len(faithfulness.flagged_sentences)}")
    print()

    return 0 if faithfulness.passed else 2


if __name__ == "__main__":
    raise SystemExit(run_e2e())
