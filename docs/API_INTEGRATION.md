# AdoptAI API 연동 가이드

프론트엔드·백엔드 팀이 AdoptAI 파이프라인을 연동할 때 참고하는 문서입니다.

## 전체 흐름

```
[음성 파일] ──POST /stt/transcribe-and-start──▶ STT + 슬롯 추출 + 세션 생성
                                                      │
                                                      ▼
                                            재질의 필요? ──Yes──▶ POST /pipeline/answer (반복)
                                                      │
                                                     No
                                                      ▼
                                            POST /pipeline/complete
                                                      │
                                                      ▼
                              공고문(title, body, info_table) + Faithfulness 결과
```

### 대안: 텍스트만 있는 경우

```
POST /pipeline/start  { "stt_text": "..." }
  → POST /pipeline/answer (반복)
  → POST /pipeline/complete
```

### 대안: 슬롯이 이미 완성된 경우

```
POST /notice/generate  (AdoptionNoticeSlots JSON)
```

---

## 서버 실행

```bash
uv run uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload
```

- Swagger UI: `http://localhost:8000/docs`
- OpenAPI JSON: `http://localhost:8000/openapi.json` (코드 생성·타입 정의용)

---

## 엔드포인트 요약

| 메서드 | 경로 | 설명 |
|--------|------|------|
| `GET` | `/health` | 헬스체크 |
| `POST` | `/stt/transcribe` | 음성 → STT 텍스트 |
| `POST` | `/stt/transcribe-and-start` | 음성 → STT → 슬롯 추출 → 세션 생성 |
| `POST` | `/pipeline/start` | STT 텍스트 → 슬롯 추출 → 세션 생성 |
| `POST` | `/pipeline/answer` | 재질의 답변 반영 |
| `GET` | `/pipeline/status/{session_id}` | 세션 상태 조회 |
| `POST` | `/pipeline/complete` | 공고문 생성 + Faithfulness |
| `POST` | `/notice/generate` | 슬롯만으로 공고문 생성 (세션 불필요) |
| `GET` | `/slots/schema` | 슬롯 JSON Schema |
| `GET` | `/slots/example` | 예시 슬롯 |

---

## 권장 연동 시퀀스 (음성 입력)

### 1. 음성 업로드 + 파이프라인 시작

```http
POST /stt/transcribe-and-start
Content-Type: multipart/form-data

file: (음성 파일)
use_prompt: true
```

**응답 예시:**

```json
{
  "stt_text": "믹스견 추정 3살 수컷, 5kg...",
  "use_prompt": true,
  "session_id": "uuid-...",
  "completed": false,
  "question": "중성화 여부를 확인해 주실 수 있나요?",
  "slots": { "breed": "믹스견", ... },
  "corrected_text": "믹스견 추정 3살 수컷...",
  "missing_slots": ["is_neutered", "contact_methods"],
  "ready_for_notice": false,
  "ttl_remaining_seconds": 3600
}
```

### 2. 재질의 루프

`completed: false` 이고 `question`이 있으면 사용자에게 질문을 표시하고 답변을 전송합니다.

```http
POST /pipeline/answer
Content-Type: application/json

{
  "session_id": "uuid-...",
  "answer": "중성화 안 했어요"
}
```

`question`이 `null`이고 `ready_for_notice: true`이면 다음 단계로 진행합니다.

### 3. 공고문 생성

```http
POST /pipeline/complete
Content-Type: application/json

{
  "session_id": "uuid-..."
}
```

**응답 예시:**

```json
{
  "session_id": "uuid-...",
  "slots": { ... },
  "notice": {
    "title": "믹스견 수컷 입양 공고",
    "body": "...",
    "info_table": { "품종": "믹스견", ... },
    "faithfulness": {
      "passed": true,
      "flagged_sentences": []
    }
  }
}
```

### 4. 세션 상태 폴링 (선택)

```http
GET /pipeline/status/{session_id}
```

---

## 세션 관리

| 항목 | 값 |
|------|-----|
| 저장소 | 서버 인메모리 (`api/session_store.py`) |
| TTL | 기본 3600초 (1시간), `SESSION_TTL_SECONDS` 환경변수로 변경 |
| 만료 시 | `404` 반환 — 처음부터 다시 시작 필요 |
| 서버 재시작 | 모든 세션 소멸 |

프론트엔드는 `session_id`를 로컬에 보관하고, `ttl_remaining_seconds`를 참고해 만료 전에 완료하세요.

---

## 슬롯 스키마

`GET /slots/schema` 또는 `GET /slots/example`로 필드 구조를 확인하세요.

필수 필드: `breed`, `estimated_age`, `sex`, `is_neutered`, `weight_kg`, `rescue_region`, `rescue_date`, `contact_methods`

---

## 에러 코드

| HTTP | 상황 |
|------|------|
| `400` | 잘못된 음성 파일 형식 / 빈 파일 |
| `404` | 세션 없음 또는 만료 |
| `409` | 재질의 진행 중인데 `/pipeline/complete` 호출 |
| `422` | 재질의 답변 파싱 실패 / 빈 STT 결과 |
| `500` | Vertex AI / STT 내부 오류 |

---

## 인프라 요구사항

### Vertex AI (LLM)

- **필수**: GCP 프로젝트 + 서비스 계정 키 (`gcp_key.json`)
- **GPU 불필요** (클라우드 API 호출)
- 환경변수: `GCP_PROJECT_ID`, `GOOGLE_APPLICATION_CREDENTIALS`
- 선택: `GCP_LOCATION` (기본 `us-central1`), `MODEL_TIER` (`flash`|`pro`|`auto`), 역할별 기본은 slot/notice=pro, askback/checker=flash

### STT (faster-whisper large-v3)

| 환경 | 디바이스 | compute_type | 권장 |
|------|----------|--------------|------|
| GPU 있음 | `cuda` | `float16` | **권장** — 실시간에 가까운 속도 |
| GPU 없음 | `cpu` | `int8` | 동작 가능, 느림 (수십 초~) |

- STT API(`POST /stt/*`)를 쓰는 서버에 **NVIDIA GPU + CUDA**가 있으면 응답 속도가 크게 개선됩니다.
- STT를 별도 마이크로서비스로 분리할 경우, GPU 서버에 STT만 배치하고 LLM API 서버는 CPU만으로도 충분합니다.

### 메모리

- STT 모델 로드: GPU VRAM ~3GB 이상 권장 (large-v3)
- LLM: Vertex AI 원격 호출이므로 로컬 GPU 불필요

---

## Python 라이브러리 (배치/스크립트용)

전체 파이프라인을 한 번에 실행:

```python
from datetime import date
from llm.pipeline import run_full_pipeline

result = run_full_pipeline(
    "믹스견 추정 3살 수컷, 5kg, 슬개골 탈구 2기. 어제 대현동에서 구조",
    reference_date=date.today(),
    get_answer=lambda slot, q: {"is_neutered": "중성화 안 했어요"}.get(slot, ""),
)

print(result.notice.title)
print(result.faithfulness.passed)
```

E2E 테스트 스크립트:

```bash
uv run python evaluation/e2e_test.py
```

---

## 팀별 역할 분담 예시

| 팀 | 담당 |
|----|------|
| **프론트엔드** | 음성 녹음 → `/stt/transcribe-and-start` → 재질의 UI → `/pipeline/complete` → 공고문 표시 |
| **백엔드 (BFF)** | 이 API를 프록시하거나, 세션 ID를 자체 DB에 매핑해 TTL 연장 |
| **AI (본 레포)** | `api.app:app` 서버 운영, Vertex AI 키 관리, STT GPU 서버 |

OpenAPI 스펙(`openapi.json`)을 백엔드 팀에 전달하면 클라이언트 SDK 자동 생성이 가능합니다.
