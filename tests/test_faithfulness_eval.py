"""Faithfulness 평가 골드셋·지표 계산 단위 테스트 (Vertex 불필요)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from evaluation.faithfulness_eval import Confusion, load_gold
from models.slots import AdoptionNoticeSlots

GOLD_PATH = ROOT / "evaluation" / "faithfulness_gold.json"

EXPECTED_CATEGORIES = {
    "entailment",
    "numeric_change",
    "sex_change",
    "disease_change",
    "negation_flip",
    "overgeneralization",
}


class TestFaithfulnessGoldSet:
    def test_gold_file_exists_and_has_50_samples(self) -> None:
        samples = load_gold(GOLD_PATH)
        assert len(samples) == 50

    def test_category_counts_and_labels(self) -> None:
        samples = load_gold(GOLD_PATH)
        counts: dict[str, int] = {}
        for sample in samples:
            category = sample["category"]
            counts[category] = counts.get(category, 0) + 1
            assert category in EXPECTED_CATEGORIES
            assert isinstance(sample["gold_should_flag"], bool)
            assert sample["sentence"].strip()
            AdoptionNoticeSlots.model_validate(sample["slots"])

        assert counts["entailment"] == 20
        assert counts["numeric_change"] == 8
        assert counts["sex_change"] == 5
        assert counts["disease_change"] == 5
        assert counts["negation_flip"] == 5
        assert counts["overgeneralization"] == 7

        for sample in samples:
            if sample["category"] == "entailment":
                assert sample["gold_should_flag"] is False
            else:
                assert sample["gold_should_flag"] is True

    def test_meta_counts_match_samples(self) -> None:
        payload = json.loads(GOLD_PATH.read_text(encoding="utf-8"))
        target = payload["meta"]["counts_target"]
        samples = payload["samples"]
        for category, expected in target.items():
            actual = sum(1 for s in samples if s["category"] == category)
            assert actual == expected


class TestConfusionMetrics:
    def test_perfect_detection(self) -> None:
        c = Confusion()
        c.add(gold=True, pred=True)
        c.add(gold=False, pred=False)
        assert c.precision == 1.0
        assert c.recall == 1.0
        assert c.f1 == 1.0

    def test_false_positive_lowers_precision(self) -> None:
        c = Confusion()
        c.add(gold=True, pred=True)
        c.add(gold=False, pred=True)
        assert c.precision == 0.5
        assert c.recall == 1.0

    def test_false_negative_lowers_recall(self) -> None:
        c = Confusion()
        c.add(gold=True, pred=True)
        c.add(gold=True, pred=False)
        assert c.precision == 1.0
        assert c.recall == 0.5
