"""슬롯 추출 F1 Score 평가 (Vertex AI 실연동).

골드 라벨 5개와 예측 슬롯을 비교해 슬롯별 Precision / Recall / F1을 계산합니다.

실행:
    uv run python evaluation/f1_test.py
"""

from __future__ import annotations

import json
import re
import sys
from dataclasses import asdict, dataclass
from datetime import date
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm.slot_extractor import SlotExtractor
from models.slots import AdoptionNoticeSlots

EVAL_DIR = Path(__file__).parent
RESULTS_PATH = EVAL_DIR / "f1_results.json"

REFERENCE_DATE = date(2026, 7, 14)
F1_TARGET = 0.80

SLOT_FIELDS = [
    "breed",
    "estimated_age",
    "sex",
    "is_neutered",
    "weight_kg",
    "appearance",
    "health_conditions",
    "personality_notes",
    "rescue_region",
    "rescue_date",
    "contact_methods",
]

# 골드 라벨 5개 (입력 텍스트 + 정답 슬롯)
GOLD_SAMPLES: list[dict[str, Any]] = [
    {
        "id": "gold_1",
        "text": (
            "믹스견 추정 3살 수컷, 5kg, 슬개골 탈구 2기, 사람 잘 따름. "
            "어제 OO동 구조"
        ),
        "slots": {
            "breed": "믹스견",
            "estimated_age": {"value": 3, "unit": "년"},
            "sex": "수컷",
            "is_neutered": False,
            "weight_kg": 5.0,
            "appearance": None,
            "health_conditions": ["슬개골 탈구"],
            "personality_notes": "사람 잘 따름",
            "rescue_region": "OO동",
            "rescue_date": "2026-07-13",
            "contact_methods": [],
        },
    },
    {
        "id": "gold_2",
        "text": (
            "한국 고양이 암컷, 중성화 완료, 심장사상충 음성, 2.8킬로. "
            "2026년 6월 30일 제주시 일도이동에서 구조. 연락처 064-710-4805"
        ),
        "slots": {
            "breed": "한국 고양이",
            "estimated_age": {"value": 0, "unit": "년"},
            "sex": "암컷",
            "is_neutered": True,
            "weight_kg": 2.8,
            "appearance": None,
            "health_conditions": ["심장사상충 음성"],
            "personality_notes": None,
            "rescue_region": "제주시 일도이동",
            "rescue_date": "2026-06-30",
            "contact_methods": [{"type": "phone", "value": "064-710-4805"}],
        },
    },
    {
        "id": "gold_3",
        "text": (
            "포메라니안 암컷 중성화 완료, 추정 5살, 3.2kg, 크림색, 온순함. "
            "OO동 구조, 02-1234-5678"
        ),
        "slots": {
            "breed": "포메라니안",
            "estimated_age": {"value": 5, "unit": "년"},
            "sex": "암컷",
            "is_neutered": True,
            "weight_kg": 3.2,
            "appearance": "크림색",
            "health_conditions": [],
            "personality_notes": "온순함",
            "rescue_region": "OO동",
            "rescue_date": "2026-07-13",
            "contact_methods": [{"type": "phone", "value": "02-1234-5678"}],
        },
    },
    {
        "id": "gold_4",
        "text": (
            "말티즈 수컷, 체중 미상, 중성화 미완료. "
            "경남 창원시 성산구 대방동에서 포획"
        ),
        "slots": {
            "breed": "말티즈",
            "estimated_age": {"value": 0, "unit": "년"},
            "sex": "수컷",
            "is_neutered": False,
            "weight_kg": 0,
            "appearance": None,
            "health_conditions": [],
            "personality_notes": None,
            "rescue_region": "경남 창원시 성산구 대방동",
            "rescue_date": "2026-07-14",
            "contact_methods": [],
        },
    },
    {
        "id": "gold_5",
        "text": (
            "믹스견 수컷 추정 2살, 5kg, 중성화 안 함, 발 절뚝거림. "
            "어제 대현동 구조. 문의 064-710-4805"
        ),
        "slots": {
            "breed": "믹스견",
            "estimated_age": {"value": 2, "unit": "년"},
            "sex": "수컷",
            "is_neutered": False,
            "weight_kg": 5.0,
            "appearance": None,
            "health_conditions": ["발 절뚝거림"],
            "personality_notes": None,
            "rescue_region": "대현동",
            "rescue_date": "2026-07-13",
            "contact_methods": [{"type": "phone", "value": "064-710-4805"}],
        },
    },
]


@dataclass
class SlotScores:
    tp: int = 0
    fp: int = 0
    fn: int = 0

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


def _normalize_text(value: str | None) -> str:
    if not value:
        return ""
    return re.sub(r"\s+", " ", value.strip().lower())


def _normalize_phone(value: str) -> str:
    return re.sub(r"[^\d]", "", value)


def _normalize_contact_methods(value: Any) -> list[tuple[str, str]]:
    if not value:
        return []
    items: list[tuple[str, str]] = []
    for item in value:
        if isinstance(item, dict):
            method_type = str(item.get("type", "")).strip().lower()
            raw_value = str(item.get("value", "")).strip()
        else:
            method_type = str(getattr(item, "type", "")).strip().lower()
            raw_value = str(getattr(item, "value", "")).strip()
        if method_type == "phone":
            raw_value = _normalize_phone(raw_value)
        else:
            raw_value = _normalize_text(raw_value)
        if raw_value:
            items.append((method_type, raw_value))
    return sorted(items)


def _normalize_health_conditions(value: Any) -> list[str]:
    if not value:
        return []
    return sorted(_normalize_text(str(item)) for item in value if str(item).strip())


def _normalize_age(value: Any) -> tuple[float, str] | None:
    if value is None:
        return None
    if isinstance(value, dict):
        unit = str(value.get("unit", "")).strip()
        raw = value.get("value")
    else:
        unit = str(getattr(value, "unit", "")).strip()
        raw = getattr(value, "value", None)
    if raw is None:
        return None
    return (float(raw), unit)


def _slot_present(field: str, value: Any) -> bool:
    if field == "weight_kg":
        return isinstance(value, (int, float)) and float(value) > 0
    if field in ("appearance", "personality_notes"):
        return bool(value and str(value).strip())
    if field == "health_conditions":
        return bool(value)
    if field == "contact_methods":
        return bool(_normalize_contact_methods(value))
    if field == "estimated_age":
        age = _normalize_age(value)
        return age is not None
    if value is None:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    return True


def _slots_match(field: str, gold: Any, pred: Any) -> bool:
    if field == "breed":
        return _normalize_text(str(gold)) == _normalize_text(str(pred))

    if field == "estimated_age":
        return _normalize_age(gold) == _normalize_age(pred)

    if field == "sex":
        return str(gold) == str(pred)

    if field == "is_neutered":
        return bool(gold) == bool(pred)

    if field == "weight_kg":
        gold_val = float(gold or 0)
        pred_val = float(pred or 0)
        if gold_val <= 0 and pred_val <= 0:
            return True
        return abs(gold_val - pred_val) <= 0.15

    if field in ("appearance", "personality_notes", "rescue_region"):
        return _normalize_text(str(gold) if gold else None) == _normalize_text(
            str(pred) if pred else None
        )

    if field == "rescue_date":
        gold_str = gold.isoformat() if hasattr(gold, "isoformat") else str(gold)
        pred_str = pred.isoformat() if hasattr(pred, "isoformat") else str(pred)
        return gold_str == pred_str

    if field == "health_conditions":
        gold_set = set(_normalize_health_conditions(gold))
        pred_set = set(_normalize_health_conditions(pred))
        if not gold_set and not pred_set:
            return True
        if not gold_set or not pred_set:
            return False
        return bool(gold_set & pred_set)

    if field == "contact_methods":
        return _normalize_contact_methods(gold) == _normalize_contact_methods(pred)

    return gold == pred


def _compare_sample(
    gold_slots: dict[str, Any],
    pred_slots: AdoptionNoticeSlots,
    scores: dict[str, SlotScores],
) -> dict[str, bool]:
    pred_data = pred_slots.model_dump(mode="json")
    per_field: dict[str, bool] = {}

    for field in SLOT_FIELDS:
        gold_value = gold_slots.get(field)
        pred_value = pred_data.get(field)
        gold_present = _slot_present(field, gold_value)
        pred_present = _slot_present(field, pred_value)
        matched = _slots_match(field, gold_value, pred_value)

        if matched:
            scores[field].tp += 1
        else:
            if pred_present:
                scores[field].fp += 1
            if gold_present:
                scores[field].fn += 1

        per_field[field] = matched

    return per_field


def _print_table(scores: dict[str, SlotScores], macro_f1: float) -> None:
    print(f"\n{'슬롯':<20} {'Precision':>10} {'Recall':>10} {'F1':>10}")
    print("-" * 54)
    for field in SLOT_FIELDS:
        slot_scores = scores[field]
        print(
            f"{field:<20} "
            f"{slot_scores.precision:>10.3f} "
            f"{slot_scores.recall:>10.3f} "
            f"{slot_scores.f1:>10.3f}"
        )
    print("-" * 54)
    print(f"{'전체 평균 F1':<20} {'':>10} {'':>10} {macro_f1:>10.3f}")


def run_f1_test() -> int:
    print("=" * 60)
    print("  AdoptAI 슬롯 추출 F1 평가")
    print(f"  기준일: {REFERENCE_DATE.isoformat()}")
    print(f"  골드 샘플: {len(GOLD_SAMPLES)}개")
    print(f"  목표: 전체 평균 F1 ≥ {F1_TARGET:.2f}")
    print("=" * 60)

    extractor = SlotExtractor()
    scores = {field: SlotScores() for field in SLOT_FIELDS}
    sample_results: list[dict[str, Any]] = []

    for sample in GOLD_SAMPLES:
        sample_id = sample["id"]
        text = sample["text"]
        gold_slots = sample["slots"]

        print(f"\n--- {sample_id} ---")
        print(f"입력: {text[:80]}{'...' if len(text) > 80 else ''}")

        try:
            extraction = extractor.extract_slots(text, reference_date=REFERENCE_DATE)
        except RuntimeError as exc:
            print(f"오류: {exc}")
            return 1

        per_field = _compare_sample(gold_slots, extraction.slots, scores)
        matched_count = sum(1 for ok in per_field.values() if ok)
        print(
            f"일치 슬롯: {matched_count}/{len(SLOT_FIELDS)} | "
            f"누락 감지: {extraction.missing_slots or '(없음)'}"
        )

        sample_results.append(
            {
                "id": sample_id,
                "text": text,
                "gold_slots": gold_slots,
                "predicted_slots": extraction.slots.model_dump(mode="json"),
                "field_match": per_field,
                "missing_slots": extraction.missing_slots,
            }
        )

    macro_f1 = sum(scores[field].f1 for field in SLOT_FIELDS) / len(SLOT_FIELDS)
    passed = macro_f1 >= F1_TARGET

    _print_table(scores, macro_f1)
    print(f"\n전체 평균 F1: {macro_f1:.3f} - 목표 {'달성' if passed else '미달'}")

    payload = {
        "reference_date": REFERENCE_DATE.isoformat(),
        "f1_target": F1_TARGET,
        "macro_f1": macro_f1,
        "passed": passed,
        "slot_scores": {
            field: {
                "tp": scores[field].tp,
                "fp": scores[field].fp,
                "fn": scores[field].fn,
                "precision": scores[field].precision,
                "recall": scores[field].recall,
                "f1": scores[field].f1,
            }
            for field in SLOT_FIELDS
        },
        "samples": sample_results,
    }
    RESULTS_PATH.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n결과 저장: {RESULTS_PATH}")

    return 0 if passed else 2


if __name__ == "__main__":
    raise SystemExit(run_f1_test())
