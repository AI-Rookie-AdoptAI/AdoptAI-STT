"""TTS 음성 합성 API."""

from __future__ import annotations

from fastapi import APIRouter, HTTPException, Query
from fastapi.responses import Response
from pydantic import BaseModel, Field
from starlette.concurrency import run_in_threadpool

from tts.speak import DEFAULT_VOICE, synthesize_to_bytes

router = APIRouter(prefix="/tts", tags=["tts"])


class TtsSynthesizeRequest(BaseModel):
    text: str = Field(min_length=1, max_length=500, description="합성할 텍스트")
    voice: str = Field(default=DEFAULT_VOICE, description="edge-tts 음성 이름")


@router.post("/synthesize")
async def synthesize(
    body: TtsSynthesizeRequest,
) -> Response:
    """텍스트를 MP3 오디오로 합성해 반환한다."""
    try:
        audio_bytes = await synthesize_to_bytes(body.text, voice=body.voice)
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"TTS 합성에 실패했습니다: {exc}") from exc

    if not audio_bytes:
        raise HTTPException(status_code=422, detail="합성 결과가 비어 있습니다.")

    return Response(content=audio_bytes, media_type="audio/mpeg")
