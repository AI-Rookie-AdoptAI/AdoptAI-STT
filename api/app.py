"""AdoptAI FastAPI 애플리케이션."""

import hmac
import os

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from api.routes.notice import router as notice_router
from api.routes.pipeline import router as pipeline_router
from api.routes.slots import router as slots_router
from api.routes.stt import router as stt_router
from api.routes.tts import router as tts_router

app = FastAPI(
    title="AdoptAI",
    description="유기동물 입양 공고 자동 생성 시스템",
    version="0.2.0",
)


@app.middleware("http")
async def require_internal_api_key(request: Request, call_next):
    """Protect service-to-service endpoints when a key is configured."""
    expected = os.environ.get("STT_INTERNAL_API_KEY", "")
    if expected and request.url.path != "/health":
        provided = request.headers.get("X-Internal-API-Key", "")
        if not hmac.compare_digest(provided, expected):
            return JSONResponse(status_code=401, content={"detail": "인증되지 않은 내부 요청입니다."})
    return await call_next(request)

app.include_router(slots_router)
app.include_router(stt_router)
app.include_router(pipeline_router)
app.include_router(notice_router)
app.include_router(tts_router)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
