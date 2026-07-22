"""마이크 녹음 후 Whisper STT. TTS 재생 중에는 시작을 거부한다."""

from __future__ import annotations

import tempfile
import wave
from pathlib import Path

from tts.speak import is_tts_active

from stt.transcribe import transcribe

DEFAULT_SAMPLE_RATE = 16_000
DEFAULT_CHANNELS = 1
DEFAULT_MAX_SECONDS = 45.0
DEFAULT_SILENCE_SECONDS = 1.5
DEFAULT_SILENCE_RMS = 500


class TtsActiveError(RuntimeError):
    """TTS 재생 중에 STT를 시작하려 할 때 발생."""


def _rms(frames: bytes) -> float:
    if not frames:
        return 0.0
    import audioop

    return float(audioop.rms(frames, 2))


def record_wav(
    out_path: str | Path,
    *,
    max_seconds: float = DEFAULT_MAX_SECONDS,
    silence_seconds: float = DEFAULT_SILENCE_SECONDS,
    sample_rate: int = DEFAULT_SAMPLE_RATE,
    silence_rms: int = DEFAULT_SILENCE_RMS,
) -> Path:
    """
    마이크에서 음성을 녹음해 WAV로 저장한다.

    말끝 침묵이 silence_seconds 이상이면 조기 종료한다.
    TTS 재생 중이면 TtsActiveError를 발생시킨다.
    """
    if is_tts_active():
        raise TtsActiveError(
            "TTS 재생 중에는 STT를 시작할 수 없습니다. TTS가 끝난 뒤 다시 시도하세요."
        )

    try:
        import sounddevice as sd
    except ImportError as exc:
        raise RuntimeError(
            "마이크 녹음에는 sounddevice가 필요합니다. "
            "`uv add sounddevice` 후 다시 실행하세요."
        ) from exc

    path = Path(out_path)
    block_size = int(sample_rate * 0.1)  # 100ms
    max_blocks = max(1, int(max_seconds / 0.1))
    silence_blocks_needed = max(1, int(silence_seconds / 0.1))

    chunks: list[bytes] = []
    silent_streak = 0
    heard_speech = False

    with sd.RawInputStream(
        samplerate=sample_rate,
        channels=DEFAULT_CHANNELS,
        dtype="int16",
        blocksize=block_size,
    ) as stream:
        for _ in range(max_blocks):
            if is_tts_active():
                raise TtsActiveError("녹음 중 TTS가 활성화되어 STT를 중단합니다.")
            data, _overflowed = stream.read(block_size)
            chunk = bytes(data)
            chunks.append(chunk)
            level = _rms(chunk)
            if level >= silence_rms:
                heard_speech = True
                silent_streak = 0
            elif heard_speech:
                silent_streak += 1
                if silent_streak >= silence_blocks_needed:
                    break

    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(DEFAULT_CHANNELS)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(b"".join(chunks))
    return path


def listen(
    *,
    max_seconds: float = DEFAULT_MAX_SECONDS,
    silence_seconds: float = DEFAULT_SILENCE_SECONDS,
    use_prompt: bool = True,
) -> str:
    """
    마이크 녹음 → Whisper STT 텍스트.

    TTS가 재생 중이면 시작하지 않는다 (AI 음성이 다시 인식되는 것을 방지).
    """
    if is_tts_active():
        raise TtsActiveError(
            "TTS 재생 중에는 STT를 시작할 수 없습니다. TTS가 끝난 뒤 다시 시도하세요."
        )

    with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tmp:
        wav_path = Path(tmp.name)

    try:
        record_wav(
            wav_path,
            max_seconds=max_seconds,
            silence_seconds=silence_seconds,
        )
        return transcribe(wav_path, use_prompt=use_prompt)
    finally:
        if wav_path.exists():
            try:
                wav_path.unlink()
            except OSError:
                pass
