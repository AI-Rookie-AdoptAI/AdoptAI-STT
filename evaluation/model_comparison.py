"""Gemini Flash vs Pro 품질·응답 시간 비교 (현실 시나리오).

시나리오:
  1. 짧고 노이즈 있는 발화 (현장 급한 말투)
  2. 정보가 많은 발화 (베테랑 실무자)
  3. 오인식 포함 발화 (STT 오류 시뮬레이션) ← 보정 품질 중점

실행:
    # flash + pro 전체 시나리오 비교 (권장)
    uv run python evaluation/model_comparison.py --both

    # 특정 시나리오만
    uv run python evaluation/model_comparison.py --both --scenario stt_noise

    # PowerShell 티어 단독
    $env:MODEL_TIER="flash"; uv run python evaluation/model_comparison.py
    $env:MODEL_TIER="pro"; uv run python evaluation/model_comparison.py
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm.config import (
    MODEL_BY_TIER,
    MODEL_TIER_FLASH,
    MODEL_TIER_PRO,
    get_model_tier,
    model_name_for_tier,
)
from llm.notice_generator import NoticeGenerator, generate_notice
from llm.slot_extractor import SlotExtractor, extract_slots
from models.slots import AdoptionNoticeSlots

REFERENCE_DATE = date(2026, 7, 20)
SEPARATOR = "=" * 72
SUB_SEP = "-" * 72


@dataclass(frozen=True)
class CorrectionCheck:
    """오인식 보정 기대치."""

    label: str
    raw_terms: tuple[str, ...]  # 보정 후 남아 있으면 안 되는 표현
    expected_terms: tuple[str, ...]  # 보정 후 포함되어야 하는 표현


@dataclass(frozen=True)
class Scenario:
    id: str
    name: str
    description: str
    text: str
    focus: str  # 비교 시 강조 포인트
    corrections: tuple[CorrectionCheck, ...] = ()


SCENARIOS: tuple[Scenario, ...] = (
    Scenario(
        id="baseline",
        name="기준 (짧고 깔끔한 발화)",
        description="기존 비교용 표준 입력",
        text=(
            "믹스견 추정 3살 수컷, 5kg, 슬개골 탈구 2기. "
            "어제 대현동에서 구조했습니다."
        ),
        focus="기본 슬롯 추출·공고 품질",
    ),
    Scenario(
        id="noisy_short",
        name="짧고 노이즈 있는 발화",
        description="현장에서 급하게 말하는 경우 - 불확실·구어체·정보 누락",
        text=(
            "아 이거 믹스견인데요 수컷이고 한 2살? 3살? 잘 모르겠고 "
            "어디서 구조했냐면 어제 대현동 골목에서... 발 좀 절뚝거려요"
        ),
        focus="불확실 나이·증상 서술(절뚝거림) 처리 / 누락 슬롯 감지",
    ),
    Scenario(
        id="rich_veteran",
        name="정보가 많은 발화",
        description="베테랑 실무자 - 필수·선택 슬롯이 대부분 채워진 경우",
        text=(
            "포메라니안 암컷 중성화 완료됐고요, 추정 나이 5살에 "
            "체중은 3.2킬로그램이에요. 모색은 크림색이고 귀가 좀 "
            "처져있어요. 심장사상충 음성 확인했고 슬개골은 정상이에요. "
            "성격이 되게 온순하고 사람 잘 따라요. 어제 OO동 "
            "편의점 앞에서 구조했고 저희 보호소 번호는 02-1234-5678이에요."
        ),
        focus="선택 슬롯(외형·성격·건강) 풍부도 / 모호 지역(OO동) 감지",
    ),
    Scenario(
        id="stt_noise",
        name="오인식 포함 발화 (STT 오류)",
        description="STT 오인식 시뮬레이션 - 도메인 용어 보정 품질 중점 비교",
        text=(
            "심장사상이 음성이고요, 쓸개골 탈구 있어요. "
            "추정 나이는 개월령으로 사계원령 정도 됩니다."
        ),
        focus="오인식 보정: 심장사상이->심장사상충, 쓸개골->슬개골, 사계원령->4개월령",
        corrections=(
            CorrectionCheck(
                label="심장사상충",
                raw_terms=("심장사상이",),
                expected_terms=("심장사상충",),
            ),
            CorrectionCheck(
                label="슬개골",
                raw_terms=("쓸개골",),
                expected_terms=("슬개골",),
            ),
            CorrectionCheck(
                label="4개월령",
                raw_terms=("사계원령",),
                expected_terms=("4개월", "네 개월", "사개월"),
            ),
        ),
    ),
)


@dataclass
class CorrectionScore:
    label: str
    raw_removed: bool
    expected_present: bool

    @property
    def passed(self) -> bool:
        return self.raw_removed and self.expected_present


@dataclass
class TierResult:
    tier: str
    model: str
    scenario_id: str
    extract_seconds: float = 0.0
    notice_seconds: float = 0.0
    raw_text: str = ""
    corrected_text: str = ""
    slots: AdoptionNoticeSlots | None = None
    missing_slots: list[str] = field(default_factory=list)
    notice_title: str = ""
    notice_body: str = ""
    info_table: dict[str, str] = field(default_factory=dict)
    correction_scores: list[CorrectionScore] = field(default_factory=list)
    error: str | None = None

    @property
    def total_seconds(self) -> float:
        return self.extract_seconds + self.notice_seconds

    @property
    def correction_pass_count(self) -> int:
        return sum(1 for c in self.correction_scores if c.passed)

    @property
    def correction_total(self) -> int:
        return len(self.correction_scores)


def _score_corrections(
    corrected: str,
    checks: tuple[CorrectionCheck, ...],
) -> list[CorrectionScore]:
    scores: list[CorrectionScore] = []
    for check in checks:
        raw_removed = not any(term in corrected for term in check.raw_terms)
        expected_present = any(term in corrected for term in check.expected_terms)
        # 슬롯 health/age에도 반영됐는지까지는 보정 텍스트 기준으로 1차 판정
        scores.append(
            CorrectionScore(
                label=check.label,
                raw_removed=raw_removed,
                expected_present=expected_present,
            )
        )
    return scores


def _score_slot_corrections(
    slots: AdoptionNoticeSlots | None,
    checks: tuple[CorrectionCheck, ...],
    text_scores: list[CorrectionScore],
) -> list[CorrectionScore]:
    """보정 텍스트 점수에 더해, 슬롯 값에도 기대 용어가 들어갔는지 보강한다."""
    if slots is None or not checks:
        return text_scores

    blob = json.dumps(slots.model_dump(mode="json"), ensure_ascii=False)
    enriched: list[CorrectionScore] = []
    for check, text_score in zip(checks, text_scores, strict=True):
        expected_in_slots = any(term in blob for term in check.expected_terms)
        enriched.append(
            CorrectionScore(
                label=check.label,
                raw_removed=text_score.raw_removed,
                expected_present=text_score.expected_present or expected_in_slots,
            )
        )
    return enriched


def _run_tier(tier: str, scenario: Scenario) -> TierResult:
    model = model_name_for_tier(tier)
    result = TierResult(tier=tier, model=model, scenario_id=scenario.id, raw_text=scenario.text)
    print(f"\n{SUB_SEP}")
    print(f"  [{tier.upper()}] {model}")
    print(SUB_SEP)

    try:
        extractor = SlotExtractor(model=model)
        t0 = time.perf_counter()
        extraction = extract_slots(
            scenario.text,
            reference_date=REFERENCE_DATE,
            extractor=extractor,
        )
        result.extract_seconds = time.perf_counter() - t0
        result.corrected_text = extraction.corrected_text
        result.slots = extraction.slots
        result.missing_slots = list(extraction.missing_slots)

        if scenario.corrections:
            text_scores = _score_corrections(result.corrected_text, scenario.corrections)
            result.correction_scores = _score_slot_corrections(
                result.slots, scenario.corrections, text_scores
            )

        print(f"  슬롯 추출: {result.extract_seconds:.2f}s")
        print(f"  원문:     {scenario.text}")
        print(f"  보정:     {result.corrected_text}")
        print(f"  누락 슬롯: {result.missing_slots or '(없음)'}")
        if result.correction_scores:
            for score in result.correction_scores:
                mark = "OK" if score.passed else "FAIL"
                print(
                    f"  보정[{mark}] {score.label}: "
                    f"오인식제거={score.raw_removed}, 기대용어={score.expected_present}"
                )

        generator = NoticeGenerator(client=extractor._client, model=model)
        t1 = time.perf_counter()
        notice = generate_notice(extraction.slots, generator=generator)
        result.notice_seconds = time.perf_counter() - t1
        result.notice_title = notice.title
        result.notice_body = notice.body
        result.info_table = dict(notice.info_table)

        print(f"  공고 생성: {result.notice_seconds:.2f}s")
        print(f"  제목: {result.notice_title}")
    except Exception as exc:  # noqa: BLE001
        result.error = str(exc)
        print(f"  오류: {exc}")

    return result


def _truncate(text: str, width: int = 36) -> str:
    text = text.replace("\n", " ")
    if len(text) <= width:
        return text
    return text[: width - 3] + "..."


def _print_timing(results: list[TierResult]) -> None:
    print("\n[응답 시간]")
    print(f"{'티어':<8} {'모델':<22} {'슬롯추출(s)':>12} {'공고생성(s)':>12} {'합계(s)':>10}")
    print(SUB_SEP)
    for r in results:
        if r.error:
            print(f"{r.tier:<8} {r.model:<22} {'ERROR':>12} {'ERROR':>12} {'-':>10}")
        else:
            print(
                f"{r.tier:<8} {r.model:<22} "
                f"{r.extract_seconds:>12.2f} {r.notice_seconds:>12.2f} "
                f"{r.total_seconds:>10.2f}"
            )


def _print_slots(results: list[TierResult]) -> None:
    print("\n[슬롯 추출]")
    print(f"{'항목':<18}", end="")
    for r in results:
        print(f" | {r.tier:<36}", end="")
    print()
    print("-" * (18 + 40 * len(results)))

    keys = [
        ("corrected_text", "보정 텍스트"),
        ("missing_slots", "누락 슬롯"),
        ("breed", "품종"),
        ("estimated_age", "추정 나이"),
        ("sex", "성별"),
        ("is_neutered", "중성화"),
        ("weight_kg", "체중"),
        ("appearance", "외형"),
        ("health_conditions", "건강"),
        ("personality_notes", "성격"),
        ("rescue_region", "구조 지역"),
        ("rescue_date", "구조 일자"),
        ("shelter_contact", "연락처"),
    ]

    for key, label in keys:
        print(f"{label:<18}", end="")
        for r in results:
            if r.error or r.slots is None:
                val = r.error or "(없음)"
            elif key == "corrected_text":
                val = r.corrected_text
            elif key == "missing_slots":
                val = ", ".join(r.missing_slots) if r.missing_slots else "(없음)"
            else:
                data = r.slots.model_dump(mode="json")
                val = json.dumps(data.get(key), ensure_ascii=False)
            print(f" | {_truncate(val):<36}", end="")
        print()


def _print_notice(results: list[TierResult]) -> None:
    print("\n[공고문 생성]")
    for r in results:
        print(f"\n--- {r.tier} ({r.model}) ---")
        if r.error:
            print(f"  오류: {r.error}")
            continue
        print(f"  제목: {r.notice_title}")
        print(f"  본문:\n{r.notice_body}")
        print("  info_table:")
        for k, v in r.info_table.items():
            print(f"    {k}: {v}")


def _print_correction_focus(
    scenario: Scenario,
    results: list[TierResult],
) -> None:
    if not scenario.corrections:
        return

    print(f"\n{SEPARATOR}")
    print("  * 오인식 보정 품질 비교 (중점)")
    print(SEPARATOR)
    print(f"  원문: {scenario.text}")
    print()
    print(f"{'보정 항목':<12} {'기대 변환':<28}", end="")
    for r in results:
        print(f" | {r.tier + ' 통과':^10}", end="")
    print()
    print("-" * (40 + 14 * len(results)))

    for idx, check in enumerate(scenario.corrections):
        expected = " / ".join(check.expected_terms)
        print(f"{check.label:<12} {_truncate(expected, 28):<28}", end="")
        for r in results:
            if r.error or idx >= len(r.correction_scores):
                mark = "ERROR"
            else:
                mark = "PASS" if r.correction_scores[idx].passed else "FAIL"
            print(f" | {mark:^10}", end="")
        print()

    print()
    for r in results:
        passed = r.correction_pass_count
        total = r.correction_total or len(scenario.corrections)
        print(f"  [{r.tier}] 보정 통과 {passed}/{total}  |  보정문: {r.corrected_text or '(실패)'}")

    ok_results = [r for r in results if not r.error and r.correction_total]
    if len(ok_results) >= 2:
        ranked = sorted(
            ok_results,
            key=lambda r: (-r.correction_pass_count, r.extract_seconds),
        )
        best = ranked[0]
        print(
            f"\n  -> 오인식 보정 우위: {best.tier} "
            f"({best.correction_pass_count}/{best.correction_total}, "
            f"추출 {best.extract_seconds:.2f}s)"
        )


def _print_scenario_verdict(scenario: Scenario, results: list[TierResult]) -> None:
    ok = [r for r in results if r.error is None]
    if len(ok) < 2:
        return

    flash = next((r for r in ok if r.tier == MODEL_TIER_FLASH), ok[0])
    pro = next((r for r in ok if r.tier == MODEL_TIER_PRO), ok[-1])

    print(f"\n[시나리오 판정] {scenario.name}")
    print(f"  초점: {scenario.focus}")
    faster = flash.tier if flash.total_seconds <= pro.total_seconds else pro.tier
    print(f"  더 빠른 티어: {faster} (flash {flash.total_seconds:.2f}s / pro {pro.total_seconds:.2f}s)")
    print(f"  Flash 누락 슬롯: {flash.missing_slots or '(없음)'}")
    print(f"  Pro   누락 슬롯: {pro.missing_slots or '(없음)'}")

    if flash.slots and pro.slots:
        same = flash.slots.model_dump(mode="json") == pro.slots.model_dump(mode="json")
        print(f"  슬롯 값 일치: {'동일' if same else '차이 있음'}")
        if not same:
            f_data = flash.slots.model_dump(mode="json")
            p_data = pro.slots.model_dump(mode="json")
            diffs = [
                k for k in f_data if f_data.get(k) != p_data.get(k)
            ]
            print(f"  차이 필드: {diffs}")


def _print_scenario_comparison(scenario: Scenario, results: list[TierResult]) -> None:
    print(f"\n{SEPARATOR}")
    print(f"  시나리오 비교: {scenario.name} ({scenario.id})")
    print(SEPARATOR)
    _print_timing(results)
    _print_slots(results)
    _print_notice(results)
    _print_correction_focus(scenario, results)
    _print_scenario_verdict(scenario, results)


def _print_overall_summary(
    scenario_results: list[tuple[Scenario, list[TierResult]]],
) -> None:
    print(f"\n{SEPARATOR}")
    print("  전체 시나리오 요약")
    print(SEPARATOR)

    print(
        f"\n{'시나리오':<22} {'flash(s)':>10} {'pro(s)':>10} "
        f"{'보정 flash':>12} {'보정 pro':>10} {'비고'}"
    )
    print(SUB_SEP)

    for scenario, results in scenario_results:
        by_tier = {r.tier: r for r in results}
        flash = by_tier.get(MODEL_TIER_FLASH)
        pro = by_tier.get(MODEL_TIER_PRO)

        def _sec(r: TierResult | None) -> str:
            if r is None or r.error:
                return "ERROR"
            return f"{r.total_seconds:.1f}"

        def _corr(r: TierResult | None) -> str:
            if r is None or not scenario.corrections:
                return "-"
            if r.error:
                return "ERROR"
            return f"{r.correction_pass_count}/{r.correction_total}"

        note = ""
        if scenario.corrections and flash and pro and not flash.error and not pro.error:
            if flash.correction_pass_count > pro.correction_pass_count:
                note = "보정: flash 우세"
            elif pro.correction_pass_count > flash.correction_pass_count:
                note = "보정: pro 우세"
            else:
                note = "보정: 동점"

        print(
            f"{_truncate(scenario.name, 22):<22} "
            f"{_sec(flash):>10} {_sec(pro):>10} "
            f"{_corr(flash):>12} {_corr(pro):>10} {note}"
        )

    # STT 시나리오 강조
    stt_rows = [
        (s, rs) for s, rs in scenario_results if s.id == "stt_noise"
    ]
    if stt_rows:
        scenario, results = stt_rows[0]
        print(f"\n* STT 오인식 시나리오 (`{scenario.id}`) 상세")
        for r in results:
            if r.error:
                print(f"  [{r.tier}] 실패: {r.error}")
            else:
                detail = ", ".join(
                    f"{c.label}={'PASS' if c.passed else 'FAIL'}"
                    for c in r.correction_scores
                )
                print(f"  [{r.tier}] {r.correction_pass_count}/{r.correction_total} - {detail}")
                print(f"           원문 -> {scenario.text}")
                print(f"           보정 -> {r.corrected_text}")


def _resolve_tiers(both: bool) -> list[str]:
    if both:
        return [MODEL_TIER_FLASH, MODEL_TIER_PRO]
    if "MODEL_TIER" in os.environ and os.environ["MODEL_TIER"].strip():
        return [get_model_tier()]
    return [MODEL_TIER_FLASH, MODEL_TIER_PRO]


def _select_scenarios(ids: list[str] | None) -> list[Scenario]:
    if not ids:
        return list(SCENARIOS)
    wanted = set(ids)
    selected = [s for s in SCENARIOS if s.id in wanted]
    unknown = wanted - {s.id for s in selected}
    if unknown:
        valid = ", ".join(s.id for s in SCENARIOS)
        raise SystemExit(f"알 수 없는 시나리오: {sorted(unknown)}. 허용: {valid}")
    return selected


def main() -> int:
    parser = argparse.ArgumentParser(description="Gemini Flash vs Pro 현실 시나리오 비교")
    parser.add_argument(
        "--both",
        action="store_true",
        help="MODEL_TIER와 무관하게 flash와 pro를 모두 비교",
    )
    parser.add_argument(
        "--scenario",
        action="append",
        dest="scenarios",
        metavar="ID",
        help=(
            "실행할 시나리오 ID (반복 가능). "
            f"선택지: {', '.join(s.id for s in SCENARIOS)}"
        ),
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="시나리오 목록만 출력",
    )
    args = parser.parse_args()

    if args.list:
        for s in SCENARIOS:
            print(f"{s.id:<14} {s.name} - {s.description}")
            print(f"{'':14} focus: {s.focus}")
            print(f"{'':14} text: {s.text[:80]}...")
            print()
        return 0

    scenarios = _select_scenarios(args.scenarios)
    tiers = _resolve_tiers(both=args.both)

    print(SEPARATOR)
    print("  AdoptAI Model Comparison (현실 시나리오)")
    print(f"  기준일: {REFERENCE_DATE.isoformat()}")
    print(f"  티어: {tiers}")
    print(f"  시나리오: {[s.id for s in scenarios]}")
    print(f"  모델 맵: {json.dumps(MODEL_BY_TIER, ensure_ascii=False)}")
    print(SEPARATOR)

    all_results: list[tuple[Scenario, list[TierResult]]] = []
    exit_code = 0

    for scenario in scenarios:
        print(f"\n{SEPARATOR}")
        print(f"  ▶ {scenario.name} [{scenario.id}]")
        print(f"  {scenario.description}")
        print(f"  초점: {scenario.focus}")
        print(SEPARATOR)
        print(f"  입력:\n  {scenario.text}")

        results = [_run_tier(tier, scenario) for tier in tiers]
        _print_scenario_comparison(scenario, results)
        all_results.append((scenario, results))

        if any(r.error for r in results):
            exit_code = 1

    if len(all_results) > 1 or any(s.corrections for s, _ in all_results):
        _print_overall_summary(all_results)

    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
