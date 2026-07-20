"""AdoptAI FastAPI 애플리케이션."""

from fastapi import FastAPI

from api.routes.notice import router as notice_router
from api.routes.pipeline import router as pipeline_router
from api.routes.slots import router as slots_router
from api.routes.stt import router as stt_router

app = FastAPI(
    title="AdoptAI",
    description="유기동물 입양 공고 자동 생성 시스템",
    version="0.2.0",
)

app.include_router(slots_router)
app.include_router(stt_router)
app.include_router(pipeline_router)
app.include_router(notice_router)


@app.get("/health")
def health() -> dict[str, str]:
    return {"status": "ok"}
