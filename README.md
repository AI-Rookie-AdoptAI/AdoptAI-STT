# AdoptAI STT

유기동물 입양 공고 자동 생성 파이프라인.

**STT** → **슬롯 추출** → **재질의** → **공고문 생성** → **Faithfulness 검증**

| 단계 | 모듈 | 기술 |
|------|------|------|
| STT | `stt/transcribe.py` | faster-whisper large-v3 |
| 슬롯 추출 | `llm/slot_extractor.py` | Vertex AI Gemini (`SLOT_MODEL`, 기본 pro) |
| 재질의 | `llm/askback.py` | Gemini (`ASKBACK_MODEL`, 기본 flash) |
| 공고문 생성 | `llm/notice_generator.py` | Gemini (`NOTICE_MODEL`, 기본 pro) — 플랫폼별 맞춤 |
| Faithfulness | `llm/faithfulness_checker.py` | Gemini NLI (`CHECKER_MODEL`, 기본 flash) |

`MODEL_TIER=auto`(기본)이면 역할별로 위 모델이 적용됩니다. `flash`/`pro`로 지정하면 전 역할에 동일 모델을 씁니다.

### 플랫폼별 공고문

`llm/notice_generator.py`는 슬롯 데이터로 플랫폼에 맞는 공고를 생성합니다.

| 플랫폼 | `platform` 값 | 스타일 |
|--------|---------------|--------|
| 인스타그램 | `instagram` | 짧고 감성적, 해시태그, 150자 이내 |
| 당근 동네생활 | `daangn` | 친근한 존댓말, 동네 강조, 200자 이내 |
| 네이버 카페 | `naver_cafe` | 격식체, 상세 본문 + info_table (기본) |

### 주요 슬롯

필수 슬롯에 `contact_methods`(입양 문의 방법)가 포함됩니다. 전화·인스타·카카오 등을 `{"type": "phone"|"instagram"|"kakao"|"other", "value": "..."}` 형태의 리스트로 저장하며, 빈 리스트일 때만 재질의 대상이 됩니다. 공고 `info_table`의 연락처는 이 필드를 조합해 채웁니다.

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
POST /stt/transcribe-and-start        # 음성 → STT → 슬롯 추출 → 세션
POST /pipeline/answer                 # 재질의 답변
POST /pipeline/complete               # 공고문 생성 + Faithfulness (naver_cafe)
POST /notice/generate?platform=...    # 슬롯만으로 플랫폼별 공고 생성
POST /notice/generate-all             # 인스타·당근·네이버 카페 3종 일괄 생성
GET  /pipeline/status/{id}            # 세션 상태
```

`platform` 쿼리: `instagram` | `daangn` | `naver_cafe` (기본: `naver_cafe`)

상세 연동 가이드: [docs/API_INTEGRATION.md](docs/API_INTEGRATION.md)

## 스크립트 실행

```bash
# 슬롯 추출 데모
uv run python llm/slot_extractor.py

# 전체 파이프라인 데모 (슬롯 + 재질의 + 공고)
uv run python llm/pipeline.py

# 플랫폼별 공고문 생성 데모
uv run python llm/notice_generator.py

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
from llm.notice_generator import generate_all_notices, generate_notice
from models.slots import AdoptionNoticeSlots

# 전체 파이프라인 (슬롯 → 재질의 → 공고 → Faithfulness)
result = run_full_pipeline(
    "믹스견 추정 3살 수컷, 5kg, 슬개골 탈구 2기. 어제 OO동 구조",
    reference_date=date.today(),
    get_answer=lambda slot, q: (
        "중성화 안 했어요" if slot == "is_neutered"
        else "064-710-4805" if slot == "contact_methods"
        else ""
    ),
)

print(result.slots)
print(result.notice.title if result.notice else None)
print(result.faithfulness.passed if result.faithfulness else None)

# 슬롯만으로 플랫폼별 공고 생성
slots = AdoptionNoticeSlots.model_validate({
    "breed": "믹스견",
    "estimated_age": {"value": 3, "unit": "년"},
    "sex": "수컷",
    "is_neutered": False,
    "weight_kg": 5.0,
    "rescue_region": "대현동",
    "rescue_date": "2026-07-13",
    "contact_methods": [{"type": "phone", "value": "064-710-4805"}],
})

instagram = generate_notice(slots, "instagram")
all_notices = generate_all_notices(slots)  # instagram, daangn, naver_cafe
```

## 테스트

```bash
uv run pytest tests/ -v
```

단위 테스트는 Vertex AI 클라이언트를 mock으로 주입하므로 API 키 없이 실행됩니다.
