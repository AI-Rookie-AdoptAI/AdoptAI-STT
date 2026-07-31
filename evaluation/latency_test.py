"""파이프라인 구간별 응답 시간 측정 (Vertex AI 실연동).

시나리오 4개 × 5회 반복으로 슬롯 추출 / 재질의 1회 / 공고 생성 / 전체 합계의
P50, P95, 최대값을 출력합니다.

실행:
    uv run python evaluation/latency_test.py
"""

from __future__ import annotations

import json
import sys
import time
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm.askback import AskBackEngine, pick_next_slot
from llm.notice_generator import NoticeGenerator, generate_notice
from llm.slot_extractor import SlotExtractor, detect_missing_slots

EVAL_DIR = Path(__file__).parent
RESULTS_PATH = EVAL_DIR / "latency_results.json"

REFERENCE_DATE = date(2026, 7, 14)
REPEATS = 5
P95_TARGET_SECONDS = 30.0

SCENARIOS: dict[str, dict[str, str]] = {
    "short": {
        "text": "믹스견 추정 3살 수컷, 5kg. 어제 대현동 구조",
        "askback_answers": {
            "is_neutered": "중성화 안 했어요",
            "contact_methods": "064-710-4805",
            "rescue_region": "서울 강남구 대현동",
        },
    },
    "medium": {
        "text": (
            "포메라니안 암컷 중성화 완료, 추정 5살, 3.2kg, 크림색, 온순함. "
            "OO동 구조, 02-1234-5678"
        ),
        "askback_answers": {
            "rescue_region": "서울 강남구 OO동",
            "rescue_date": "2026-07-13",
            "contact_methods": "02-1234-5678",
        },
    },
    "ambiguous": {
        "text": (
            "아 이거 믹스견인데요 수컷이고 한 2살? 3살? 잘 모르겠고 "
            "어디서 구조했냐면 어제 대현동 골목에서... 발 좀 절뚝거려요. "
            "중성화는 안 했고요 체중은 한 5킬로 될 것 같아요"
        ),
        "askback_answers": {
            "estimated_age": "3살이에요",
            "contact_methods": "064-710-4805",
            "health_conditions": "발 절뚝거림",
        },
    },
    "long": {
        "text": (
            "포메라니안 암컷이고요, 중성화 완료됐어요. "
            "추정 나이는 한 5살 정도 되고, 체중은 3.2킬로그램이에요. "
            "모색은 크림색이고 귀가 처져있어요. "
            "심장사상충 음성 확인했고 슬개골은 정상이에요. "
            "성격이 온순하고 사람 잘 따라요. "
            "어제 OO동 편의점 앞에서 구조했고 "
            "보호소 번호는 02-1234-5678이고 "
            "인스타그램은 @shelter_oo예요."
        ),
        "askback_answers": {
            "contact_methods": "02-1234-5678",
            "personality_notes": "사람을 잘 따르고 온순해요",
        },
    },
}

METRIC_KEYS = ("extract_sec", "askback_sec", "notice_sec", "total_sec")


@dataclass
class RunTiming:
    scenario: str
    run: int
    extract_sec: float
    askback_sec: float
    notice_sec: float
    total_sec: float
    askback_slot: str


@dataclass
class MetricSummary:
    p50: float
    p95: float
    max: float


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    rank = (len(ordered) - 1) * (pct / 100.0)
    low = int(rank)
    high = min(low + 1, len(ordered) - 1)
    weight = rank - low
    return ordered[low] * (1.0 - weight) + ordered[high] * weight


def _summarize(values: list[float]) -> MetricSummary:
    return MetricSummary(
        p50=_percentile(values, 50),
        p95=_percentile(values, 95),
        max=max(values),
    )


def _pick_askback_slot(
    slots,
    source_text: str,
    answers: dict[str, str],
) -> tuple[str, str]:
    missing = detect_missing_slots(slots, source_text, reference_date=REFERENCE_DATE)
    slot = pick_next_slot(missing) if missing else None
    if slot is None:
        for candidate in ("contact_methods", "personality_notes", "is_neutered"):
            if candidate in answers:
                slot = candidate
                break
        if slot is None:
            slot = "personality_notes"
    answer = answers.get(slot, "")
    if not answer:
        if slot == "contact_methods":
            answer = "064-710-4805"
        elif slot == "is_neutered":
            answer = "중성화 안 했어요"
        else:
            answer = "특이사항 없음"
    return slot, answer


def _run_once(
    scenario_name: str,
    run_index: int,
    *,
    extractor: SlotExtractor,
    askback: AskBackEngine,
    generator: NoticeGenerator,
) -> RunTiming:
    scenario = SCENARIOS[scenario_name]
    text = scenario["text"]
    answers: dict[str, str] = scenario["askback_answers"]

    total_start = time.perf_counter()

    t0 = time.perf_counter()
    extraction = extractor.extract_slots(text, reference_date=REFERENCE_DATE)
    extract_sec = time.perf_counter() - t0

    slot_name, answer = _pick_askback_slot(
        extraction.slots,
        extraction.corrected_text,
        answers,
    )

    t0 = time.perf_counter()
    updated_slots, _ = askback.update_slots(
        extraction.slots,
        slot_name,
        answer,
        extraction.corrected_text,
        reference_date=REFERENCE_DATE,
    )
    askback_sec = time.perf_counter() - t0

    t0 = time.perf_counter()
    generate_notice(updated_slots, generator=generator)
    notice_sec = time.perf_counter() - t0

    total_sec = time.perf_counter() - total_start

    return RunTiming(
        scenario=scenario_name,
        run=run_index,
        extract_sec=extract_sec,
        askback_sec=askback_sec,
        notice_sec=notice_sec,
        total_sec=total_sec,
        askback_slot=slot_name,
    )


def _print_summary_table(
    title: str,
    rows: dict[str, dict[str, MetricSummary]],
) -> None:
    print(f"\n{title}")
    header = f"{'구간':<14} {'P50(s)':>10} {'P95(s)':>10} {'MAX(s)':>10}"
    print(header)
    print("-" * len(header))
    labels = {
        "extract_sec": "슬롯 추출",
        "askback_sec": "재질의 1회",
        "notice_sec": "공고 생성",
        "total_sec": "전체 합계",
    }
    for key in METRIC_KEYS:
        summary = rows.get(key)
        if summary is None:
            continue
        print(
            f"{labels[key]:<14} "
            f"{summary.p50:>10.2f} "
            f"{summary.p95:>10.2f} "
            f"{summary.max:>10.2f}"
        )


def run_latency_test() -> int:
    print("=" * 60)
    print("  AdoptAI 파이프라인 응답 시간 측정")
    print(f"  기준일: {REFERENCE_DATE.isoformat()}")
    print(f"  시나리오: {len(SCENARIOS)}개 × {REPEATS}회")
    print(f"  목표: 전체 P95 ≤ {P95_TARGET_SECONDS:.0f}초")
    print("=" * 60)

    extractor = SlotExtractor()
    askback = AskBackEngine(client=extractor._client)
    generator = NoticeGenerator(client=extractor._client)

    timings: list[RunTiming] = []

    for scenario_name in SCENARIOS:
        print(f"\n--- 시나리오: {scenario_name} ---")
        for run_idx in range(1, REPEATS + 1):
            try:
                timing = _run_once(
                    scenario_name,
                    run_idx,
                    extractor=extractor,
                    askback=askback,
                    generator=generator,
                )
            except RuntimeError as exc:
                print(f"  run {run_idx} 실패: {exc}")
                return 1

            timings.append(timing)
            print(
                f"  run {run_idx}: "
                f"extract={timing.extract_sec:.2f}s "
                f"askback({timing.askback_slot})={timing.askback_sec:.2f}s "
                f"notice={timing.notice_sec:.2f}s "
                f"total={timing.total_sec:.2f}s"
            )

    all_totals = [t.total_sec for t in timings]
    overall_total = _summarize(all_totals)
    passed = overall_total.p95 <= P95_TARGET_SECONDS

    # Per-scenario summaries
    for scenario_name in SCENARIOS:
        scenario_rows: dict[str, MetricSummary] = {}
        subset = [t for t in timings if t.scenario == scenario_name]
        for key in METRIC_KEYS:
            scenario_rows[key] = _summarize([getattr(t, key) for t in subset])
        _print_summary_table(f"[{scenario_name}] 구간별 요약", scenario_rows)

    overall_rows: dict[str, MetricSummary] = {}
    for key in METRIC_KEYS:
        overall_rows[key] = _summarize([getattr(t, key) for t in timings])
    _print_summary_table("[전체] 구간별 요약", overall_rows)

    print(f"\n전체 합계 P95: {overall_total.p95:.2f}s - 목표 {'달성' if passed else '미달'}")

    payload = {
        "reference_date": REFERENCE_DATE.isoformat(),
        "repeats": REPEATS,
        "p95_target_seconds": P95_TARGET_SECONDS,
        "passed": passed,
        "runs": [asdict(t) for t in timings],
        "overall_total_p95_sec": overall_total.p95,
    }
    RESULTS_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n결과 저장: {RESULTS_PATH}")

    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(run_latency_test())
