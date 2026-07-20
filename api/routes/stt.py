"""STT 음성 전사 API."""

from __future__ import annotations

import tempfile
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile

from api.routes.pipeline import start_pipeline_from_text
from api.schemas import SttTranscribeAndStartResponse, SttTranscribeResponse
from stt.transcribe import transcribe

router = APIRouter(prefix="/stt", tags=["stt"])

_AUDIO_EXTENSIONS = {".m4a", ".mp3", ".wav", ".flac", ".ogg", ".webm", ".mp4", ".mpeg", ".mpga"}


def _validate_audio_filename(filename: str | None) -> str:
    if not filename:
        raise HTTPException(status_code=400, detail="파일명이 필요합니다.")
    suffix = Path(filename).suffix.lower()
    if suffix not in _AUDIO_EXTENSIONS:
        raise HTTPException(
            status_code=400,
            detail=f"지원하지 않는 오디오 형식입니다. 허용: {sorted(_AUDIO_EXTENSIONS)}",
        )
    return suffix


@router.post("/transcribe", response_model=SttTranscribeResponse)
async def transcribe_audio(
    file: UploadFile = File(..., description="음성 파일 (m4a, mp3, wav 등)"),
    use_prompt: bool = True,
) -> SttTranscribeResponse:
    """음성 파일을 STT로 전사한다."""
    suffix = _validate_audio_filename(file.filename)

    try:
        contents = await file.read()
        if not contents:
            raise HTTPException(status_code=400, detail="빈 파일입니다.")

        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp.write(contents)
            tmp_path = Path(tmp.name)

        try:
            stt_text = transcribe(tmp_path, use_prompt=use_prompt)
        finally:
            tmp_path.unlink(missing_ok=True)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"STT 처리 실패: {exc}") from exc

    if not stt_text.strip():
        raise HTTPException(status_code=422, detail="전사 결과가 비어 있습니다.")

    return SttTranscribeResponse(stt_text=stt_text, use_prompt=use_prompt)


@router.post("/transcribe-and-start", response_model=SttTranscribeAndStartResponse)
async def transcribe_and_start(
    file: UploadFile = File(..., description="음성 파일 (m4a, mp3, wav 등)"),
    use_prompt: bool = True,
) -> SttTranscribeAndStartResponse:
    """음성 파일을 STT 전사한 뒤 슬롯 추출 파이프라인을 시작한다."""
    transcribe_result = await transcribe_audio(file=file, use_prompt=use_prompt)

    try:
        pipeline_result = start_pipeline_from_text(transcribe_result.stt_text)
    except RuntimeError as exc:
        raise HTTPException(status_code=500, detail=str(exc)) from exc

    return SttTranscribeAndStartResponse(
        stt_text=transcribe_result.stt_text,
        use_prompt=use_prompt,
        session_id=pipeline_result.session_id,
        completed=pipeline_result.completed,
        question=pipeline_result.question,
        slots=pipeline_result.slots,
        corrected_text=pipeline_result.corrected_text,
        missing_slots=pipeline_result.missing_slots,
        ready_for_notice=pipeline_result.ready_for_notice,
        ttl_remaining_seconds=pipeline_result.ttl_remaining_seconds,
    )
