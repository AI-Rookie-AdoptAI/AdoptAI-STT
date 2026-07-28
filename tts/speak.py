"""edge-tts 기반 TTS. 재생 중에는 STT가 시작되지 않도록 전역 잠금을 둔다."""

from __future__ import annotations

import asyncio
import re
import subprocess
import sys
import tempfile
import threading
from pathlib import Path


def clean_for_tts(text: str) -> str:
    """TTS 전 텍스트에서 이모티콘·마크다운 등 읽히면 어색한 요소를 제거한다."""
    # 마크다운 굵게/기울임 (**text**, *text*, __text__, _text_)
    text = re.sub(r"\*{1,3}(.*?)\*{1,3}", r"\1", text)
    text = re.sub(r"_{1,2}(.*?)_{1,2}", r"\1", text)
    # 마크다운 헤딩 (#, ##, ###)
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.MULTILINE)
    # 인라인 코드/코드블록
    text = re.sub(r"`{1,3}.*?`{1,3}", "", text, flags=re.DOTALL)
    # 이모티콘 (유니코드 이모지 범위)
    text = re.sub(
        r"[\U0001F300-\U0001F9FF"   # 일반 이모지
        r"\U00002600-\U000027BF"    # 기타 기호
        r"\U0001FA00-\U0001FAFF"    # 추가 이모지
        r"☀-➿"            # 잡다한 기호
        r"︀-️"            # 변형 선택자
        r"‍"                   # 제로너비 결합자
        r"]+",
        "",
        text,
    )
    # 마크다운 링크 [text](url) → text
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    # 수평선 ---
    text = re.sub(r"^[-*_]{3,}\s*$", "", text, flags=re.MULTILINE)
    # 연속 공백/줄바꿈 정리
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()

DEFAULT_VOICE = "ko-KR-SunHiNeural"

# 시작 안내 — 슬롯 목록을 나열하지 않는 짧은 문장들
INTRO_LINES: tuple[str, ...] = (
    "안녕하세요.",
    "사진을 제외한 나머지 정보는 음성으로 입력받겠습니다.",
    "입양 공고 작성에 필요한 정보를 자유롭게 말씀해주세요.",
    "부족한 정보는 제가 추가로 질문드리겠습니다.",
)

_tts_lock = threading.Lock()
_tts_active = False


def is_tts_active() -> bool:
    """TTS가 재생 중이면 True. STT는 이 값이 True일 때 시작하면 안 된다."""
    with _tts_lock:
        return _tts_active


def _set_tts_active(active: bool) -> None:
    global _tts_active
    with _tts_lock:
        _tts_active = active


async def _synthesize_to_file(text: str, out_path: Path, *, voice: str) -> None:
    import edge_tts

    communicate = edge_tts.Communicate(text.strip(), voice)
    await communicate.save(str(out_path))


async def synthesize_to_bytes(text: str, *, voice: str = DEFAULT_VOICE) -> bytes:
    """텍스트를 TTS로 합성하고 MP3 바이트를 반환한다. HTTP 응답용."""
    import edge_tts

    text = clean_for_tts(text)
    if not text:
        return b""

    audio_chunks: list[bytes] = []
    communicate = edge_tts.Communicate(text, voice)
    async for chunk in communicate.stream():
        if chunk["type"] == "audio":
            audio_chunks.append(chunk["data"])
    return b"".join(audio_chunks)


def _play_audio_file(path: Path) -> None:
    """플랫폼별 오디오 재생. 재생이 끝날 때까지 블록한다."""
    if sys.platform == "win32":
        # Windows MediaPlayer — 외부 플레이어 창 없이 동기 재생
        resolved = str(path.resolve()).replace("'", "''")
        script = f"""
Add-Type -AssemblyName PresentationCore
$player = New-Object System.Windows.Media.MediaPlayer
$uri = [System.Uri]::new('{resolved}')
$player.Open($uri)
Start-Sleep -Milliseconds 200
$player.Play()
$timeout = [DateTime]::UtcNow.AddSeconds(120)
do {{
  Start-Sleep -Milliseconds 150
  if ([DateTime]::UtcNow -gt $timeout) {{ break }}
}} while (-not $player.NaturalDuration.HasTimeSpan)
if ($player.NaturalDuration.HasTimeSpan) {{
  while ($player.Position -lt $player.NaturalDuration.TimeSpan) {{
    Start-Sleep -Milliseconds 100
    if ([DateTime]::UtcNow -gt $timeout) {{ break }}
  }}
}} else {{
  Start-Sleep -Seconds 3
}}
$player.Stop()
$player.Close()
"""
        subprocess.run(
            ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-Command", script],
            check=False,
            capture_output=True,
        )
        return

    # macOS / Linux: afplay 또는 ffplay
    for cmd in (
        ["afplay", str(path)],
        ["ffplay", "-nodisp", "-autoexit", "-loglevel", "quiet", str(path)],
    ):
        try:
            subprocess.run(cmd, check=True, capture_output=True)
            return
        except (FileNotFoundError, subprocess.CalledProcessError):
            continue
    raise RuntimeError(
        "TTS 오디오를 재생할 수 없습니다. Windows이거나 afplay/ffplay가 필요합니다."
    )


def speak(text: str, *, voice: str = DEFAULT_VOICE) -> None:
    """
    텍스트를 TTS로 말하고, 재생이 끝날 때까지 블록한다.

    재생 중 is_tts_active() == True 이므로 STT listen은 거부된다.
    """
    text = text.strip()
    if not text:
        return

    _set_tts_active(True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
            tmp_path = Path(tmp.name)
        asyncio.run(_synthesize_to_file(text, tmp_path, voice=voice))
        _play_audio_file(tmp_path)
    finally:
        _set_tts_active(False)
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


def speak_lines(lines: list[str] | tuple[str, ...], *, voice: str = DEFAULT_VOICE) -> None:
    """여러 문장을 순서대로 TTS로 재생한다. 전체 구간 동안 TTS active."""
    cleaned = [line.strip() for line in lines if line.strip()]
    if not cleaned:
        return
    _set_tts_active(True)
    try:
        for line in cleaned:
            # speak()가 다시 active를 토글하지 않도록 내부 경로 사용
            tmp_path: Path | None = None
            try:
                with tempfile.NamedTemporaryFile(suffix=".mp3", delete=False) as tmp:
                    tmp_path = Path(tmp.name)
                asyncio.run(_synthesize_to_file(line, tmp_path, voice=voice))
                _play_audio_file(tmp_path)
            finally:
                if tmp_path is not None and tmp_path.exists():
                    try:
                        tmp_path.unlink()
                    except OSError:
                        pass
    finally:
        _set_tts_active(False)
