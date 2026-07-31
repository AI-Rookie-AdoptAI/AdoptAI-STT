"""faster-whisper 기반 STT transcribe."""

from __future__ import annotations

import re
from pathlib import Path

from faster_whisper import WhisperModel

from whisper_prompt import WHISPER_PROMPT

MODEL_SIZE = "small"
LANGUAGE = "ko"

# 보호소 배경소음(짖음 등) 대응 기본값
DEFAULT_VAD_FILTER = True
DEFAULT_CONDITION_ON_PREVIOUS_TEXT = False
DEFAULT_NO_SPEECH_THRESHOLD = 0.6
DEFAULT_HALLUCINATION_SILENCE_THRESHOLD = 0.5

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


def _is_hallucination(text: str) -> bool:
    """Whisper 반복 환각 감지 — 같은 구절이 3회 이상 반복되면 True."""
    if not text:
        return False
    # 2~10자 구절이 3회 이상 연속/비연속 반복되는지 검사
    for length in range(2, 11):
        chunks = [text[i:i + length] for i in range(0, len(text) - length, length)]
        if len(chunks) >= 3:
            from collections import Counter
            top_phrase, top_count = Counter(chunks).most_common(1)[0]
            if top_count >= 3 and top_count / len(chunks) > 0.4:
                return True
    # 쉼표 구분 토큰이 절반 이상인 경우 (예: "대구광역시, 대구광역시, ...")
    tokens = [t.strip() for t in re.split(r"[,，]", text) if t.strip()]
    if len(tokens) >= 4:
        from collections import Counter
        top, count = Counter(tokens).most_common(1)[0]
        if count / len(tokens) > 0.5:
            return True
    return False


def transcribe(
    audio_path: str | Path,
    *,
    use_prompt: bool = True,
    initial_prompt: str | None = None,
    vad_filter: bool = DEFAULT_VAD_FILTER,
    condition_on_previous_text: bool = DEFAULT_CONDITION_ON_PREVIOUS_TEXT,
    no_speech_threshold: float = DEFAULT_NO_SPEECH_THRESHOLD,
    hallucination_silence_threshold: float | None = DEFAULT_HALLUCINATION_SILENCE_THRESHOLD,
) -> str:
    """
    음성 파일을 transcribe하고 텍스트를 반환한다.

    use_prompt=True이면 whisper_prompt.WHISPER_PROMPT를 initial_prompt로 주입한다.
    initial_prompt를 직접 넘기면 해당 값을 우선 사용한다.

    기본값으로 Silero VAD(vad_filter)와 이전 문맥 비의존(condition_on_previous_text=False)을
    켜 두어, 짖음·침묵 구간의 환청을 줄인다.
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
        beam_size=1,
        best_of=1,
        temperature=0.0,
        vad_filter=vad_filter,
        condition_on_previous_text=condition_on_previous_text,
        no_speech_threshold=no_speech_threshold,
        hallucination_silence_threshold=hallucination_silence_threshold,
        compression_ratio_threshold=1.35,
        log_prob_threshold=-1.0,
    )
    result = "".join(segment.text for segment in segments).strip()

    if _is_hallucination(result):
        return ""

    return result
