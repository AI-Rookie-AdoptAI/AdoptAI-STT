"""LLM 공통 설정 — 역할별 모델 및 Vertex AI 상수."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env")

DEFAULT_LOCATION = "us-central1"
VERTEX_SCOPES = ["https://www.googleapis.com/auth/cloud-platform"]

MODEL_TIER_FLASH = "flash"
MODEL_TIER_PRO = "pro"
MODEL_TIER_AUTO = "auto"  # 역할별 기본 모델 사용

MODEL_BY_TIER: dict[str, str] = {
    MODEL_TIER_FLASH: "gemini-2.5-flash",
    MODEL_TIER_PRO: "gemini-2.5-pro",
}

# 역할별 기본 모델 (MODEL_TIER=auto 또는 미설정 시)
SLOT_MODEL = "gemini-2.5-flash"  # 속도 우선 (모델 비교에서 flash 충분)
NOTICE_MODEL = "gemini-2.5-pro"  # 공고 품질 중요
ASKBACK_MODEL = "gemini-2.5-flash"  # 속도 중요
CHECKER_MODEL = "gemini-2.5-flash"  # 속도 중요

ModelRole = Literal["slot", "notice", "askback", "checker"]

ROLE_DEFAULT_MODELS: dict[ModelRole, str] = {
    "slot": SLOT_MODEL,
    "notice": NOTICE_MODEL,
    "askback": ASKBACK_MODEL,
    "checker": CHECKER_MODEL,
}

# 하위 호환
DEFAULT_MODEL = ASKBACK_MODEL


def get_model_tier() -> str:
    """
    현재 MODEL_TIER 환경변수 값.

    - flash / pro: 모든 역할에 동일 모델 강제
    - auto / 미설정: 역할별 기본 모델 사용
    """
    raw = os.environ.get("MODEL_TIER", MODEL_TIER_AUTO).strip().lower()
    if not raw:
        return MODEL_TIER_AUTO
    if raw in {MODEL_TIER_FLASH, MODEL_TIER_PRO, MODEL_TIER_AUTO}:
        return raw
    valid = f"{MODEL_TIER_FLASH}, {MODEL_TIER_PRO}, {MODEL_TIER_AUTO}"
    raise ValueError(f"알 수 없는 MODEL_TIER={raw!r}. 허용 값: {valid}")


def resolve_model_name(
    *,
    role: ModelRole = "slot",
    model: str | None = None,
) -> str:
    """
    역할에 맞는 Gemini 모델명을 결정한다.

    우선순위:
    1. 생성자 등에서 명시적으로 전달된 model
    2. MODEL_TIER=flash|pro → 전 역할 동일 모델
    3. MODEL_TIER=auto (또는 미설정) → 역할별 기본 모델
    4. VERTEX_MODEL (레거시, 역할 기본보다 후순위가 아니라 auto일 때만)
    """
    if model:
        return model

    if role not in ROLE_DEFAULT_MODELS:
        raise ValueError(f"알 수 없는 모델 역할: {role!r}")

    tier = get_model_tier()
    if tier in MODEL_BY_TIER:
        return MODEL_BY_TIER[tier]

    # auto: 역할별 기본. VERTEX_MODEL이 있으면 슬롯 역할에만 레거시 적용하지 않고
    # 전체 오버라이드로 쓰지 않는다 — 역할 분리를 우선한다.
    return ROLE_DEFAULT_MODELS[role]


def model_name_for_tier(tier: str) -> str:
    """티어 이름으로 모델명을 반환한다."""
    key = tier.strip().lower()
    if key not in MODEL_BY_TIER:
        valid = ", ".join(sorted(MODEL_BY_TIER))
        raise ValueError(f"알 수 없는 티어={tier!r}. 허용 값: {valid}")
    return MODEL_BY_TIER[key]
