# AdoptAI STT

유기동물 입양 공고 자동 생성 파이프라인.

**STT** → **슬롯 추출** → **재질의** → **공고문 생성** → **Faithfulness 검증**

| 단계 | 모듈 | 기술 |
|------|------|------|
| STT | `stt/transcribe.py` | faster-whisper large-v3 |
| 슬롯 추출 | `llm/slot_extractor.py` | Vertex AI Gemini 2.5 Flash |
| 재질의 | `llm/askback.py` | Gemini 2.5 Flash |
| 공고문 생성 | `llm/notice_generator.py` | Gemini 2.5 Flash |
| Faithfulness | `llm/faithfulness_checker.py` | Gemini NLI |

> **프론트/백엔드 연동**: [docs/API_INTEGRATION.md](docs/API_INTEGRATION.md) 참고

## 요구 사항

- Python 3.12
- [uv](https://docs.astral.sh/uv/) 패키지 매니저
- Vertex AI가 활성화된 Google Cloud 프로젝트
- Vertex AI 사용 권한이 있는 서비스 계정 키 (`gcp_key.json`)
- STT API 사용 시: NVIDIA GPU 권장 (없으면 CPU 동작, 느림)

## 설치

```bash
uv sync
```

## Vertex AI 인증 설정

### 1. 서비스 계정 준비

Google Cloud Console에서 서비스 계정을 만들고 **Vertex AI User** (`roles/aiplatform.user`) 역할을 부여합니다.

JSON 키를 프로젝트 루트에 `gcp_key.json`으로 저장합니다.

### 2. `.env` 설정

```env
GCP_PROJECT_ID=your-gcp-project-id
GOOGLE_APPLICATION_CREDENTIALS=./gcp_key.json
```

| 변수 | 필수 | 설명 |
| --- | --- | --- |
| `GCP_PROJECT_ID` | 필수 | GCP 프로젝트 ID |
| `GOOGLE_APPLICATION_CREDENTIALS` | 필수 | 서비스 계정 키 경로 |
| `GCP_LOCATION` | 선택 | Vertex AI 리전 (기본: `us-central1`) |
| `MODEL_TIER` | 선택 | `flash`/`pro`(전 역할 동일) 또는 `auto`(역할별 기본, 권장) |
| `VERTEX_MODEL` | 선택 | 레거시. `MODEL_TIER=flash\|pro`가 우선 |
| `SESSION_TTL_SECONDS` | 선택 | 파이프라인 세션 TTL (기본: `3600`) |

## API 서버 실행

```bash
uv run uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload
```

Swagger UI: http://localhost:8000/docs

### 주요 엔드포인트

```
POST /stt/transcribe-and-start   # 음성 → STT → 슬롯 추출 → 세션
POST /pipeline/answer            # 재질의 답변
POST /pipeline/complete          # 공고문 생성 + Faithfulness
POST /notice/generate            # 슬롯만으로 공고 생성
GET  /pipeline/status/{id}       # 세션 상태
```

상세 연동 가이드: [docs/API_INTEGRATION.md](docs/API_INTEGRATION.md)

## 스크립트 실행

```bash
# 슬롯 추출 데모
uv run python llm/slot_extractor.py

# 전체 파이프라인 데모 (슬롯 + 재질의 + 공고)
uv run python llm/pipeline.py

# E2E 테스트 (Vertex AI 실연동)
uv run python evaluation/e2e_test.py

# Flash vs Pro 품질·응답시간 비교 (현실 시나리오 포함)
uv run python evaluation/model_comparison.py --both
uv run python evaluation/model_comparison.py --both --scenario stt_noise
uv run python evaluation/model_comparison.py --list
```

## Python 라이브러리

```python
from datetime import date
from llm.pipeline import run_full_pipeline

result = run_full_pipeline(
    "믹스견 추정 3살 수컷, 5kg, 슬개골 탈구 2기. 어제 OO동 구조",
    reference_date=date.today(),
    get_answer=lambda slot, q: "중성화 안 했어요" if slot == "is_neutered" else "",
)

print(result.slots)
print(result.notice.title if result.notice else None)
print(result.faithfulness.passed if result.faithfulness else None)
```

## 테스트

```bash
uv run pytest tests/ -v
```

단위 테스트는 Vertex AI 클라이언트를 mock으로 주입하므로 API 키 없이 실행됩니다.
