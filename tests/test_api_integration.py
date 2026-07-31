"""API 통합 엔드포인트 테스트 (mock)."""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path
from unittest.mock import MagicMock, patch

import pytest
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from api.app import app
from api.schemas import FaithfulnessResponse, NoticeResponse
from api.session_store import pipeline_sessions
from models.slots import AdoptionNoticeSlots

client = TestClient(app)

SAMPLE_SLOTS = {
    "breed": "믹스견",
    "estimated_age": {"value": 3, "unit": "년"},
    "sex": "수컷",
    "is_neutered": False,
    "weight_kg": 5.0,
    "health_conditions": ["슬개골 탈구"],
    "rescue_region": "대현동",
    "rescue_date": "2026-07-13",
    "contact_methods": [{"type": "phone", "value": "064-710-4805"}],
}

SAMPLE_NOTICE = {
    "title": "믹스견 입양 공고",
    "body": "믹스견 수컷입니다.",
    "info_table": {
        "품종": "믹스견",
        "추정나이": "3년",
        "성별": "수컷",
        "중성화": "미완료",
        "체중": "5kg",
        "외형": "-",
        "건강상태": "슬개골 탈구",
        "성격/특이사항": "-",
        "구조지역": "대현동",
        "구조일자": "2026-07-13",
        "연락처": "064-710-4805",
    },
}


def _mock_vertex(responses: list[dict]) -> MagicMock:
    mock = MagicMock()
    mock.models.generate_content.side_effect = [
        MagicMock(text=json.dumps(p, ensure_ascii=False)) for p in responses
    ]
    return mock


@pytest.fixture(autouse=True)
def _clear_sessions() -> None:
    pipeline_sessions._sessions.clear()
    yield
    pipeline_sessions._sessions.clear()


class TestPipelineFlow:
    def test_complete_rejects_missing_required_slots(self) -> None:
        session = pipeline_sessions.create(
            raw_text="믹스견을 구조했어요",
            corrected_text="믹스견을 구조했어요",
            slots=AdoptionNoticeSlots.model_validate(SAMPLE_SLOTS),
            missing_slots=["contact_methods"],
            pending_slot=None,
            reference_date=date(2026, 7, 22),
        )

        response = client.post(
            "/pipeline/complete",
            json={"session_id": session.session_id},
        )

        assert response.status_code == 409
        assert "contact_methods" in response.json()["detail"]

    def test_start_answer_complete_flow(self) -> None:
        extract_payload = {
            "corrected_text": "믹스견 3살 수컷 5kg",
            **SAMPLE_SLOTS,
            "contact_methods": [],
        }
        extract_slots_data = {k: v for k, v in extract_payload.items() if k != "corrected_text"}

        vertex = _mock_vertex(
            [
                {"corrected_text": extract_payload["corrected_text"]},
                extract_slots_data,
                {"is_neutered": False},
                SAMPLE_NOTICE,
                {
                    "results": [
                        {
                            "sentence": SAMPLE_NOTICE["title"],
                            "label": "entailment",
                            "introduces_unsupported_fact": False,
                            "reason": "ok",
                        }
                    ]
                },
            ]
        )

        import api.routes.pipeline as pipeline_route
        import api.routes.notice as notice_route

        pipeline_route._extractor = None
        pipeline_route._askback = None
        notice_route._extractor = None
        notice_route._generator = None
        notice_route._checker = None

        with patch("llm.slot_extractor.SlotExtractor") as MockExt, patch(
            "llm.askback.AskBackEngine"
        ) as MockAsk, patch("llm.notice_generator.NoticeGenerator") as MockGen, patch(
            "llm.faithfulness_checker.FaithfulnessChecker"
        ) as MockCheck:
            ext_inst = MagicMock()
            ext_inst._client = vertex
            ext_inst.model = "gemini-2.5-flash"
            ext_inst.extract_slots.return_value = MagicMock(
                raw_text="믹스견 3살",
                corrected_text="믹스견 3살 수컷 5kg",
                slots=AdoptionNoticeSlots.model_validate(
                    {**SAMPLE_SLOTS, "contact_methods": [], "is_neutered": False}
                ),
                missing_slots=["is_neutered", "contact_methods"],
            )
            MockExt.return_value = ext_inst

            ask_inst = MagicMock()
            ask_inst._client = vertex
            ask_inst.model = "gemini-2.5-flash"
            ask_inst.update_slots.return_value = (
                AdoptionNoticeSlots.model_validate(SAMPLE_SLOTS),
                "믹스견 3살 중성화 안 했어요",
            )
            MockAsk.return_value = ask_inst

            gen_inst = MagicMock()
            gen_inst._client = vertex
            gen_inst.model = "gemini-2.5-flash"
            MockGen.return_value = gen_inst

            check_inst = MagicMock()
            check_inst._client = vertex
            check_inst.model = "gemini-2.5-flash"
            MockCheck.return_value = check_inst

            # Simpler approach: patch _get_extractor at route level
            pipeline_route._extractor = ext_inst
            pipeline_route._askback = ask_inst
            notice_route._extractor = ext_inst
            notice_route._generator = gen_inst
            notice_route._checker = check_inst

            with patch(
                "api.routes.pipeline.build_notice_response",
                return_value=NoticeResponse(
                    title=SAMPLE_NOTICE["title"],
                    body=SAMPLE_NOTICE["body"],
                    info_table=SAMPLE_NOTICE["info_table"],
                    platform="naver_cafe",
                    faithfulness=FaithfulnessResponse(passed=True),
                ),
            ), patch(
                "api.routes.pipeline.detect_missing_slots",
                return_value=[],
            ):
                start = client.post(
                    "/pipeline/start",
                    json={"stt_text": "믹스견 3살 수컷 5kg"},
                )
                assert start.status_code == 200
                data = start.json()
                session_id = data["session_id"]
                assert data["completed"] is False
                assert data["pending_slot"] == "_confirm"
                assert data["question"] is not None
                assert "맞나요?" in data["question"]
                assert data["confirmation"] == data["question"]

                confirm = client.post(
                    "/pipeline/answer",
                    json={"session_id": session_id, "answer": "네 맞아요"},
                )
                assert confirm.status_code == 200
                confirm_data = confirm.json()
                assert confirm_data["pending_slot"] == "is_neutered"
                assert confirm_data["question"] is not None

                answer = client.post(
                    "/pipeline/answer",
                    json={"session_id": session_id, "answer": "중성화 안 했어요"},
                )
                assert answer.status_code == 200
                assert answer.json()["completed"] is True
                assert answer.json()["ready_for_notice"] is True

                complete = client.post(
                    "/pipeline/complete",
                    json={"session_id": session_id},
                )
                assert complete.status_code == 200
                assert complete.json()["notice"]["title"] == SAMPLE_NOTICE["title"]
                assert complete.json()["notice"]["faithfulness"]["passed"] is True

    def test_status_not_found(self) -> None:
        resp = client.get("/pipeline/status/nonexistent-id")
        assert resp.status_code == 200
        assert resp.json()["exists"] is False


class TestSttEndpoint:
    def test_empty_audio_returns_400(self) -> None:
        resp = client.post(
            "/stt/transcribe",
            files={"file": ("empty.wav", b"", "audio/wav")},
        )
        assert resp.status_code == 400
        assert resp.json()["detail"] == "빈 파일입니다."

    def test_invalid_audio_mime_returns_415(self) -> None:
        resp = client.post(
            "/stt/transcribe",
            files={"file": ("fake.wav", b"not audio", "text/plain")},
        )
        assert resp.status_code == 415

    def test_oversized_audio_returns_413(self) -> None:
        with patch("api.routes.stt._MAX_AUDIO_BYTES", 3):
            resp = client.post(
                "/stt/transcribe",
                files={"file": ("large.wav", b"four", "audio/wav")},
            )
        assert resp.status_code == 413

    def test_transcribe_and_start(self, tmp_path: Path) -> None:
        audio = tmp_path / "test.wav"
        audio.write_bytes(b"fake")

        with patch("api.routes.stt.transcribe", return_value="믹스견 3살 수컷"), patch(
            "api.routes.stt.start_pipeline_from_text"
        ) as mock_start:
            mock_start.return_value = MagicMock(
                session_id="sess-1",
                completed=False,
                question="믹스견 수컷 3살으로 들었어요. 맞나요?",
                slots=AdoptionNoticeSlots.model_validate(SAMPLE_SLOTS),
                corrected_text="믹스견 3살 수컷",
                missing_slots=["is_neutered"],
                pending_slot="_confirm",
                confirmation="믹스견 수컷 3살으로 들었어요. 맞나요?",
                ready_for_notice=False,
                ttl_remaining_seconds=3600,
            )

            with open(audio, "rb") as f:
                resp = client.post(
                    "/stt/transcribe-and-start",
                    files={"file": ("test.wav", f, "audio/wav")},
                )

        assert resp.status_code == 200
        assert resp.json()["stt_text"] == "믹스견 3살 수컷"
        assert resp.json()["session_id"] == "sess-1"
