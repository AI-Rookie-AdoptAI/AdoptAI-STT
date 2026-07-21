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

from llm.pipeline import run_full_pipeline

# ---------------------------------------------------------------------------
# 시나리오 설정
# ---------------------------------------------------------------------------

STT_TEXT = (
    "믹스견 추정 3살 수컷, 5kg, 슬개골 탈구 2기. "
    "어제 대현동에서 구조했습니다."
)

DEMO_ANSWERS: dict[str, str] = {
    "is_neutered": "중성화 안 했어요",
    "contact_methods": "064-710-4805",
}

REFERENCE_DATE = date(2026, 7, 14)

SEPARATOR = "=" * 60


def _print_section(step: int, title: str) -> None:
    print(f"\n{SEPARATOR}")
    print(f"  [{step}] {title}")
    print(SEPARATOR)


def _get_answer(slot_name: str, question: str) -> str:
    answer = DEMO_ANSWERS.get(slot_name, "")
    print(f"\n  Q [{slot_name}]: {question}")
    print(f"  A: {answer or '(미리 정해진 답변 없음 — 스킵)'}")
    return answer


def run_e2e() -> int:
    print(SEPARATOR)
    print("  AdoptAI E2E Pipeline Test")
    print(f"  기준일(reference_date): {REFERENCE_DATE.isoformat()}")
    print(SEPARATOR)

    _print_section(1, "STT 텍스트 입력")
    print(f"\n입력: {STT_TEXT}")

    _print_section(2, "전체 파이프라인 실행 (슬롯 추출 → 재질의 → 공고 → Faithfulness)")
    print(f"\n자동 답변 맵: {json.dumps(DEMO_ANSWERS, ensure_ascii=False)}")

    try:
        result = run_full_pipeline(
            STT_TEXT,
            reference_date=REFERENCE_DATE,
            get_answer=_get_answer,
        )
    except RuntimeError as exc:
        print(f"\n오류: 파이프라인 실패 — {exc}")
        return 1

    print(f"\n보정(corrected): {result.corrected_text}")
    print(f"재질의 횟수: {len(result.askback_rounds)}")
    for idx, round_ in enumerate(result.askback_rounds, start=1):
        print(f"  {idx}. [{round_.slot_name}] Q: {round_.question}")
        print(f"     A: {round_.answer}")

    print(f"\n남은 누락 슬롯: {result.missing_slots or '(없음)'}")
    print(f"슬롯 완성 여부: {result.completed}")
    print(f"\n최종 슬롯:\n{result.slots.model_dump_json(indent=2)}")

    if result.notice:
        _print_section(4, "입양 공고문")
        print(f"\n제목: {result.notice.title}")
        print(f"\n본문:\n{result.notice.body}")
        print("\n구조화 정보 표:")
        for key, value in result.notice.info_table.items():
            print(f"  {key}: {value}")

    if result.faithfulness:
        _print_section(5, "Faithfulness 검증")
        print(f"\npassed: {result.faithfulness.passed}")
        if result.faithfulness.flagged_sentences:
            for idx, item in enumerate(result.faithfulness.flagged_sentences, start=1):
                print(f"  {idx}. [{item.label}] {item.sentence}")
                print(f"     이유: {item.reason}")
        else:
            print("flagged_sentences: (없음)")

    _print_section(0, "E2E 요약")
    print(f"\n  재질의 라운드     : {len(result.askback_rounds)}")
    print(f"  슬롯 완성 여부    : {result.completed}")
    print(f"  공고 제목         : {result.notice.title if result.notice else 'N/A'}")
    passed = result.faithfulness.passed if result.faithfulness else False
    print(f"  Faithfulness 통과 : {passed}")
    print()

    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(run_e2e())
