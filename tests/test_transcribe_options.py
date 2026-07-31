"""STT transcribe 기본 옵션 단위 테스트."""

from __future__ import annotations

import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from stt.transcribe import transcribe


class TestTranscribeDefaults:
    def test_vad_and_hallucination_options_passed(self, tmp_path: Path) -> None:
        audio = tmp_path / "a.wav"
        audio.write_bytes(b"fake")

        segment = MagicMock()
        segment.text = "믹스견"

        model = MagicMock()
        model.transcribe.return_value = ([segment], MagicMock())

        with patch("stt.transcribe.get_model", return_value=model):
            text = transcribe(audio)

        assert text == "믹스견"
        kwargs = model.transcribe.call_args.kwargs
        assert kwargs["vad_filter"] is True
        assert kwargs["condition_on_previous_text"] is False
        assert kwargs["hallucination_silence_threshold"] == 0.5
        assert kwargs["no_speech_threshold"] == 0.6
