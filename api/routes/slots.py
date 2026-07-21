"""입양 공고 슬롯 API."""

from fastapi import APIRouter, HTTPException

from models.slots import AdoptionNoticeSlots, SLOT_FIELD_META

router = APIRouter(prefix="/slots", tags=["slots"])


@router.get("/schema")
def get_slot_schema() -> dict:
    """Pydantic 모델에서 생성된 JSON Schema 반환."""
    return AdoptionNoticeSlots.model_json_schema()


@router.get("/meta")
def get_slot_meta() -> dict:
    """슬롯 필드 메타데이터(required/optional 구분) 반환."""
    required = [m.model_dump() for m in SLOT_FIELD_META if m.required]
    optional = [m.model_dump() for m in SLOT_FIELD_META if not m.required]
    return {"required": required, "optional": optional}


@router.post("/validate", response_model=AdoptionNoticeSlots)
def validate_slots(slots: AdoptionNoticeSlots) -> AdoptionNoticeSlots:
    """추출된 슬롯 값 검증. 유효하면 정규화된 슬롯을 반환."""
    return slots


@router.get("/example", response_model=AdoptionNoticeSlots)
def get_example_slots() -> AdoptionNoticeSlots:
    """실제 공고 형식에 가까운 예시 슬롯 반환."""
    return AdoptionNoticeSlots.model_validate(
        {
            "breed": "말티즈",
            "estimated_age": {"value": 11, "unit": "년"},
            "sex": "수컷",
            "is_neutered": True,
            "weight_kg": 3.0,
            "appearance": "흰색",
            "health_conditions": ["심장사상충"],
            "personality_notes": "사람을 잘 따름, 온순함",
            "rescue_region": "경남 창원시 성산구 대방동",
            "rescue_date": "2026-06-30",
            "contact_methods": [{"type": "phone", "value": "064-710-4805"}],
        }
    )
