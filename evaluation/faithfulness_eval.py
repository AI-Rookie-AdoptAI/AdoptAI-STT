"""Faithfulness 오류 탐지 Precision / Recall / F1 평가.

골드셋(evaluation/faithfulness_gold.json)의 각 문장에 대해
Gemini Flash LLM-as-NLI가 플래그해야 하는지(gold_should_flag)를 비교한다.

Positive = gold_should_flag True (탐지해야 할 오류 문장)
예측 Positive = should_flag_sentence(...) True

실행 (Vertex AI 실연동):
    uv run python evaluation/faithfulness_eval.py

제한 실행(스모크):
    uv run python evaluation/faithfulness_eval.py --limit 5
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm.faithfulness_checker import FaithfulnessChecker, should_flag_sentence
from llm.notice_generator import GeneratedNotice
from models.slots import AdoptionNoticeSlots

EVAL_DIR = Path(__file__).parent
GOLD_PATH = EVAL_DIR / "faithfulness_gold.json"
RESULTS_PATH = EVAL_DIR / "faithfulness_results.json"

INFO_TABLE_PLACEHOLDER = {
    "품종": "",
    "추정나이": "",
    "성별": "",
    "중성화": "",
    "체중": "",
    "외형": "",
    "건강상태": "",
    "성격/특이사항": "",
    "구조지역": "",
    "구조일자": "",
    "연락처": "",
}


@dataclass
class Confusion:
    tp: int = 0
    fp: int = 0
    tn: int = 0
    fn: int = 0

    def add(self, *, gold: bool, pred: bool) -> None:
        if gold and pred:
            self.tp += 1
        elif not gold and pred:
            self.fp += 1
        elif not gold and not pred:
            self.tn += 1
        else:
            self.fn += 1

    @property
    def precision(self) -> float:
        denom = self.tp + self.fp
        return self.tp / denom if denom else 0.0

    @property
    def recall(self) -> float:
        denom = self.tp + self.fn
        return self.tp / denom if denom else 0.0

    @property
    def f1(self) -> float:
        p, r = self.precision, self.recall
        return (2 * p * r / (p + r)) if (p + r) else 0.0

    def to_dict(self) -> dict[str, float | int]:
        return {
            "tp": self.tp,
            "fp": self.fp,
            "tn": self.tn,
            "fn": self.fn,
            "precision": self.precision,
            "recall": self.recall,
            "f1": self.f1,
            "support": self.tp + self.fp + self.tn + self.fn,
        }


@dataclass
class SampleOutcome:
    id: str
    category: str
    gold_should_flag: bool
    pred_should_flag: bool
    pred_label: str | None
    reason: str
    sentence: str
    correct: bool


def load_gold(path: Path = GOLD_PATH) -> list[dict[str, Any]]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    samples = payload.get("samples")
    if not isinstance(samples, list) or not samples:
        raise ValueError(f"{path}: samples가 비어 있거나 올바르지 않습니다.")
    return samples


def _normalize_slots_payload(raw: dict[str, Any]) -> dict[str, Any]:
    data = dict(raw)
    if data.get("appearance") is None:
        data["appearance"] = None
    if data.get("personality_notes") is None:
        data["personality_notes"] = None
    if data.get("health_conditions") is None:
        data["health_conditions"] = []
    if data.get("contact_methods") is None:
        data["contact_methods"] = []
    return data


def _dummy_notice(sentence: str) -> GeneratedNotice:
    return GeneratedNotice(
        title=sentence,
        body="",
        info_table=dict(INFO_TABLE_PLACEHOLDER),
        platform="naver_cafe",
    )


def predict_should_flag(
    checker: FaithfulnessChecker,
    *,
    slots: AdoptionNoticeSlots,
    sentence: str,
) -> tuple[bool, str | None, str]:
    """단일 문장에 대해 플래그 여부와 NLI 라벨·사유를 반환한다."""
    result = checker.check(_dummy_notice(sentence), slots, sentences=[sentence])
    if result.flagged_sentences:
        flagged = result.flagged_sentences[0]
        return True, flagged.label, flagged.reason
    return False, None, ""


def evaluate_samples(
    samples: list[dict[str, Any]],
    *,
    checker: FaithfulnessChecker,
) -> tuple[list[SampleOutcome], Confusion, dict[str, Confusion]]:
    outcomes: list[SampleOutcome] = []
    overall = Confusion()
    by_category: dict[str, Confusion] = defaultdict(Confusion)

    for idx, sample in enumerate(samples, start=1):
        sample_id = str(sample["id"])
        category = str(sample["category"])
        gold = bool(sample["gold_should_flag"])
        sentence = str(sample["sentence"]).strip()
        slots = AdoptionNoticeSlots.model_validate(
            _normalize_slots_payload(sample["slots"])
        )

        print(f"[{idx}/{len(samples)}] {sample_id} ({category})")
        pred, label, reason = predict_should_flag(
            checker, slots=slots, sentence=sentence
        )
        overall.add(gold=gold, pred=pred)
        by_category[category].add(gold=gold, pred=pred)

        outcomes.append(
            SampleOutcome(
                id=sample_id,
                category=category,
                gold_should_flag=gold,
                pred_should_flag=pred,
                pred_label=label,
                reason=reason,
                sentence=sentence,
                correct=gold == pred,
            )
        )
        mark = "OK" if gold == pred else "MISS"
        print(f"  gold={gold} pred={pred} label={label} [{mark}]")

    return outcomes, overall, dict(by_category)


def _print_metrics(overall: Confusion, by_category: dict[str, Confusion]) -> None:
    print("\n" + "=" * 64)
    print("Faithfulness 오류 탐지 성능 (Positive = 플래그해야 하는 문장)")
    print("=" * 64)
    print(
        f"{'구분':<22} {'P':>8} {'R':>8} {'F1':>8} {'support':>8}"
    )
    print("-" * 64)
    for category in sorted(by_category):
        m = by_category[category]
        print(
            f"{category:<22} {m.precision:>8.3f} {m.recall:>8.3f} "
            f"{m.f1:>8.3f} {m.tp + m.fp + m.tn + m.fn:>8}"
        )
    print("-" * 64)
    print(
        f"{'overall':<22} {overall.precision:>8.3f} {overall.recall:>8.3f} "
        f"{overall.f1:>8.3f} {overall.tp + overall.fp + overall.tn + overall.fn:>8}"
    )
    print(
        f"\nTP={overall.tp} FP={overall.fp} TN={overall.tn} FN={overall.fn}"
    )


def save_results(
    *,
    outcomes: list[SampleOutcome],
    overall: Confusion,
    by_category: dict[str, Confusion],
    path: Path = RESULTS_PATH,
) -> None:
    payload = {
        "n_samples": len(outcomes),
        "overall": overall.to_dict(),
        "by_category": {
            name: conf.to_dict() for name, conf in sorted(by_category.items())
        },
        "samples": [asdict(item) for item in outcomes],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n결과 저장: {path}")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Faithfulness P/R/F1 평가")
    parser.add_argument(
        "--gold",
        type=Path,
        default=GOLD_PATH,
        help="골드셋 JSON 경로",
    )
    parser.add_argument(
        "--limit",
        type=int,
        default=None,
        help="앞에서부터 N개만 평가 (스모크용)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=RESULTS_PATH,
        help="결과 JSON 경로",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    samples = load_gold(args.gold)
    if args.limit is not None:
        samples = samples[: max(0, args.limit)]

    print("AdoptAI Faithfulness 평가")
    print(f"골드셋: {args.gold}")
    print(f"샘플 수: {len(samples)}")

    checker = FaithfulnessChecker()
    outcomes, overall, by_category = evaluate_samples(samples, checker=checker)
    _print_metrics(overall, by_category)
    save_results(
        outcomes=outcomes,
        overall=overall,
        by_category=by_category,
        path=args.output,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
