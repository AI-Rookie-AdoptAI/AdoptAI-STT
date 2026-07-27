"""llm/config.py 단위 테스트."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm.config import (
    ASKBACK_MODEL,
    CHECKER_MODEL,
    MODEL_BY_TIER,
    NOTICE_MODEL,
    SLOT_MODEL,
    model_name_for_tier,
    resolve_model_name,
)


class TestResolveModelName:
    def test_explicit_model_wins(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("MODEL_TIER", "flash")
        assert resolve_model_name(role="slot", model="gemini-custom") == "gemini-custom"

    def test_model_tier_flash_overrides_roles(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("MODEL_TIER", "flash")
        assert resolve_model_name(role="slot") == "gemini-2.5-flash"
        assert resolve_model_name(role="notice") == "gemini-2.5-flash"

    def test_model_tier_pro_overrides_roles(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("MODEL_TIER", "pro")
        assert resolve_model_name(role="askback") == "gemini-2.5-pro"
        assert resolve_model_name(role="checker") == "gemini-2.5-pro"

    def test_auto_uses_role_defaults(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("MODEL_TIER", "auto")
        assert resolve_model_name(role="slot") == SLOT_MODEL
        assert resolve_model_name(role="notice") == NOTICE_MODEL
        assert resolve_model_name(role="askback") == ASKBACK_MODEL
        assert resolve_model_name(role="checker") == CHECKER_MODEL

    def test_unset_tier_uses_role_defaults(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("MODEL_TIER", raising=False)
        assert resolve_model_name(role="slot") == "gemini-2.5-flash"
        assert resolve_model_name(role="askback") == "gemini-2.5-flash"

    def test_invalid_tier_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("MODEL_TIER", "ultra")
        with pytest.raises(ValueError, match="알 수 없는 MODEL_TIER"):
            resolve_model_name(role="slot")

    def test_invalid_role_raises(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("MODEL_TIER", "auto")
        with pytest.raises(ValueError, match="알 수 없는 모델 역할"):
            resolve_model_name(role="unknown")  # type: ignore[arg-type]

    def test_model_name_for_tier(self) -> None:
        assert model_name_for_tier("flash") == MODEL_BY_TIER["flash"]
        assert model_name_for_tier("pro") == MODEL_BY_TIER["pro"]
        with pytest.raises(ValueError, match="알 수 없는"):
            model_name_for_tier("ultra")

    def test_role_default_constants(self) -> None:
        assert SLOT_MODEL == "gemini-2.5-flash"
        assert NOTICE_MODEL == "gemini-2.5-pro"
        assert ASKBACK_MODEL == "gemini-2.5-flash"
        assert CHECKER_MODEL == "gemini-2.5-flash"
