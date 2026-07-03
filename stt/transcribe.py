"""faster-whisper 기반 STT transcribe."""

from __future__ import annotations

from pathlib import Path

from faster_whisper import WhisperModel

from whisper_prompt import WHISPER_PROMPT

MODEL_SIZE = "large-v3"
LANGUAGE = "ko"

_model: WhisperModel | None = None


def _detect_device() -> tuple[str, str]:
    try:
        import ctranslate2

        if ctranslate2.get_cuda_device_count() > 0:
            return "cuda", "float16"
    except Exception:
        pass
    return "cpu", "int8"


def get_model() -> WhisperModel:
    """WhisperModel을 한 번만 로드해 재사용한다."""
    global _model
    if _model is None:
        device, compute_type = _detect_device()
        _model = WhisperModel(MODEL_SIZE, device=device, compute_type=compute_type)
    return _model


def transcribe(
    audio_path: str | Path,
    *,
    use_prompt: bool = True,
    initial_prompt: str | None = None,
) -> str:
    """
    음성 파일을 transcribe하고 텍스트를 반환한다.

    use_prompt=True이면 whisper_prompt.WHISPER_PROMPT를 initial_prompt로 주입한다.
    initial_prompt를 직접 넘기면 해당 값을 우선 사용한다.
    """
    path = Path(audio_path)
    if not path.is_file():
        raise FileNotFoundError(f"음성 파일을 찾을 수 없습니다: {path}")

    prompt = None
    if use_prompt:
        prompt = initial_prompt if initial_prompt is not None else WHISPER_PROMPT

    model = get_model()
    segments, _info = model.transcribe(
        str(path),
        language=LANGUAGE,
        initial_prompt=prompt,
    )
    return "".join(segment.text for segment in segments).strip()
