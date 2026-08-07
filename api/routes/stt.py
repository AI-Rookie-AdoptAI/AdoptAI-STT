"""STT 음성 전사 API."""

from __future__ import annotations

import tempfile
import logging
import os
from pathlib import Path

from fastapi import APIRouter, File, HTTPException, UploadFile, status
from starlette.concurrency import run_in_threadpool

from api.routes.pipeline import start_pipeline_from_text
from api.schemas import SttTranscribeAndStartResponse, SttTranscribeResponse
from stt.transcribe import transcribe

router = APIRouter(prefix="/stt", tags=["stt"])

_AUDIO_EXTENSIONS = {".m4a", ".mp3", ".wav", ".flac", ".ogg", ".webm", ".mp4", ".mpeg", ".mpga"}
_AUDIO_CONTENT_TYPES = {
    "audio/mp4", "audio/mpeg", "audio/ogg", "audio/wav", "audio/x-wav",
    "audio/flac", "audio/webm", "video/mp4", "video/webm",
}
_MAX_AUDIO_BYTES = int(os.environ.get("MAX_AUDIO_UPLOAD_BYTES", str(25 * 1024 * 1024)))
_UPLOAD_CHUNK_BYTES = 1024 * 1024
logger = logging.getLogger(__name__)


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


def _validate_audio_content_type(content_type: str | None) -> None:
    if content_type:
        base = content_type.lower().split(";")[0].strip()
        if base not in _AUDIO_CONTENT_TYPES:
            raise HTTPException(status_code=415, detail="지원하지 않는 오디오 MIME 형식입니다.")


async def _save_upload(file: UploadFile, suffix: str) -> Path:
    """업로드를 크기 제한을 적용해 임시 파일로 스트리밍한다."""
    total = 0
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tmp:
            tmp_path = Path(tmp.name)
            while chunk := await file.read(_UPLOAD_CHUNK_BYTES):
                total += len(chunk)
                if total > _MAX_AUDIO_BYTES:
                    raise HTTPException(
                        status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                        detail=f"오디오 파일은 최대 {_MAX_AUDIO_BYTES // (1024 * 1024)}MB까지 업로드할 수 있습니다.",
                    )
                tmp.write(chunk)
        if total == 0:
            raise HTTPException(status_code=400, detail="빈 파일입니다.")
        return tmp_path
    except Exception:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        raise
    finally:
        await file.close()


@router.post("/transcribe", response_model=SttTranscribeResponse)
async def transcribe_audio(
    file: UploadFile = File(..., description="음성 파일 (m4a, mp3, wav 등)"),
    use_prompt: bool = True,
) -> SttTranscribeResponse:
    """음성 파일을 STT로 전사한다."""
    suffix = _validate_audio_filename(file.filename)
    _validate_audio_content_type(file.content_type)
    tmp_path: Path | None = None

    try:
        tmp_path = await _save_upload(file, suffix)
        stt_text = await run_in_threadpool(transcribe, tmp_path, use_prompt=use_prompt)
    except HTTPException:
        raise
    except FileNotFoundError as exc:
        logger.warning("STT input file not found", exc_info=exc)
        raise HTTPException(status_code=400, detail="업로드한 오디오 파일을 처리할 수 없습니다.") from exc
    except Exception as exc:
        logger.exception("STT processing failed")
        raise HTTPException(status_code=500, detail="STT 처리에 실패했습니다.") from exc
    finally:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)

    return SttTranscribeResponse(stt_text=stt_text, use_prompt=use_prompt)


@router.post("/transcribe-and-start", response_model=SttTranscribeAndStartResponse)
async def transcribe_and_start(
    file: UploadFile = File(..., description="음성 파일 (m4a, mp3, wav 등)"),
    use_prompt: bool = True,
) -> SttTranscribeAndStartResponse:
    """음성 파일을 STT 전사한 뒤 슬롯 추출 파이프라인을 시작한다."""
    transcribe_result = await transcribe_audio(file=file, use_prompt=use_prompt)

    if not transcribe_result.stt_text.strip():
        raise HTTPException(status_code=400, detail="음성에서 텍스트를 인식하지 못했습니다.")

    try:
        pipeline_result = await run_in_threadpool(
            start_pipeline_from_text,
            transcribe_result.stt_text,
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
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
        pending_slot=pipeline_result.pending_slot,
        confirmation=pipeline_result.confirmation,
        ready_for_notice=pipeline_result.ready_for_notice,
        ttl_remaining_seconds=pipeline_result.ttl_remaining_seconds,
    )
