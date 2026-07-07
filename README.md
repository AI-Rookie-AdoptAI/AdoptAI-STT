# AdoptAI STT

유기동물 입양 공고 자동 생성을 위한 STT + LLM 슬롯 추출 파이프라인.

- **STT**: `faster-whisper` (large-v3) 기반 한국어 음성 전사 (`stt/transcribe.py`)
- **슬롯 추출**: Google **Vertex AI**의 **Gemini 2.5 Flash**로 도메인 용어 보정 + 입양 공고 슬롯 추출 (`llm/slot_extractor.py`)

## 요구 사항

- Python 3.12
- [uv](https://docs.astral.sh/uv/) 패키지 매니저
- Vertex AI가 활성화된 Google Cloud 프로젝트
- Vertex AI 사용 권한이 있는 서비스 계정 키 (`gcp_key.json`)

## 설치

```bash
uv sync
```

## Vertex AI 인증 설정

이 프로젝트는 **Vertex AI 백엔드**(Gemini Developer API 아님)를 서비스 계정으로 인증합니다.

### 1. 서비스 계정 준비

Google Cloud Console에서 서비스 계정을 만들고 다음 역할을 부여합니다.

- **Vertex AI User** (`roles/aiplatform.user`)

JSON 키를 발급받아 프로젝트 루트에 `gcp_key.json`으로 저장합니다.
(키 파일에는 `project_id`, `client_email`, `private_key` 등이 포함됩니다.)

> 보안: `gcp_key.json`과 `.env`는 절대 커밋하지 마세요. `.gitignore`에 `.env`가 포함되어 있으며, 키 파일도 리포지토리에서 제외하는 것을 권장합니다.

### 2. `.env` 설정

프로젝트 루트에 `.env` 파일을 만들고 아래 값을 채웁니다.

```env
GCP_PROJECT_ID=your-gcp-project-id
GOOGLE_APPLICATION_CREDENTIALS=./gcp_key.json
```

| 변수 | 필수 | 설명 |
| --- | --- | --- |
| `GCP_PROJECT_ID` | 필수 | Vertex AI가 활성화된 GCP 프로젝트 ID |
| `GOOGLE_APPLICATION_CREDENTIALS` | 필수 | 서비스 계정 키 파일 경로 (상대 경로는 프로젝트 루트 기준) |
| `GCP_LOCATION` | 선택 | Vertex AI 리전 (기본: `us-central1`) |
| `VERTEX_MODEL` | 선택 | 사용할 Gemini 모델 (기본: `gemini-2.5-flash`) |

인증은 `google-auth`의 `service_account.Credentials`로 처리되며, `cloud-platform` OAuth 스코프가 자동 적용됩니다.

## 실행

슬롯 추출 데모:

```bash
uv run python llm/slot_extractor.py
```

## 프로그램에서 사용

```python
from datetime import date
from llm.slot_extractor import extract_slots

result = extract_slots(
    "믹스견 추정 3살 수컷, 5kg, 슬개골 탈구 2기, 사람 잘 따름. 어제 OO동 구조",
    reference_date=date(2026, 7, 7),
)

print(result.corrected_text)      # 도메인 용어 보정된 텍스트
print(result.slots.model_dump())  # AdoptionNoticeSlots (Pydantic v2)
print(result.missing_slots)       # 비어 있거나 모호한 필수 슬롯 목록
```

### 공개 API

| 함수/클래스 | 설명 |
| --- | --- |
| `correct_stt_text(text)` | STT 텍스트의 도메인 용어 오인식을 문맥 기반으로 보정 |
| `extract_slots(text, ...)` | 보정 → 슬롯 추출 → 검증 → 누락 슬롯 감지까지 수행 |
| `detect_missing_slots(slots, source_text, ...)` | 필수 슬롯 중 비어 있거나 모호한 항목 반환 |
| `SlotExtractor` | Vertex AI 클라이언트를 감싼 추출기 (테스트 시 `client=` 주입 가능) |

## 테스트

```bash
uv run pytest tests/ -v
```

단위 테스트는 Vertex AI 클라이언트를 목(mock)으로 주입하므로 실제 API 호출 없이 실행됩니다.
