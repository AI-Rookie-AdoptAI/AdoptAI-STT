"""자유 발화 후 짧은 확인 TTS 문구 생성·응답 판별."""

from __future__ import annotations

import re

from models.slots import AdoptionNoticeSlots, Sex

# API pending_slot / ask-back 특수 단계
CONFIRM_PENDING = "_confirm"

_AFFIRMATIVE = re.compile(
    r"(맞|네|예|응|어|좋아|그래|맞습|맞아요|맞습니다|맞어|ㅇㅇ|ok|okay|yes)",
    re.IGNORECASE,
)
_NEGATIVE = re.compile(
    r"(아니|틀렸|잘못|수정|고치|달라|아니요|아뇨|no)",
    re.IGNORECASE,
)


def build_slot_confirmation(slots: AdoptionNoticeSlots) -> str | None:
    """
    채워진 핵심 슬롯으로 짧은 확인 문장을 만든다.

    예: "푸들 수컷 3살, 4kg, 대현동으로 들었어요. 맞나요?"
    확인할 내용이 없으면 None.
    """
    parts: list[str] = []

    if slots.breed and slots.breed.strip():
        parts.append(slots.breed.strip())

    if slots.sex != Sex.UNKNOWN:
        parts.append(slots.sex.value)

    age = slots.estimated_age
    if age is not None and age.value is not None:
        value = int(age.value) if float(age.value).is_integer() else age.value
        unit = age.unit.value if hasattr(age.unit, "value") else str(age.unit)
        if unit == "년":
            parts.append(f"{value}살")
        else:
            parts.append(f"{value}{unit}")

    if slots.weight_kg is not None:
        w = slots.weight_kg
        w_str = str(int(w)) if float(w).is_integer() else str(w)
        parts.append(f"{w_str}kg")

    if slots.rescue_region and slots.rescue_region.strip():
        parts.append(slots.rescue_region.strip())

    if not parts:
        return None

    if len(parts) == 1:
        summary = parts[0]
    elif len(parts) == 2:
        summary = f"{parts[0]} {parts[1]}"
    else:
        summary = f"{' '.join(parts[:-1])}, {parts[-1]}"

    return f"다음처럼 들었어요. {summary}. 맞나요?"


def is_affirmative(text: str) -> bool:
    """확인 질문에 대한 긍정 응답 여부."""
    cleaned = text.strip()
    if not cleaned:
        return False
    # 부정어가 있으면 긍정으로 보지 않음 ("아니 맞아" 등은 수정 경로)
    if _NEGATIVE.search(cleaned):
        return False
    return bool(_AFFIRMATIVE.search(cleaned))


def is_correction(text: str) -> bool:
    """부정·수정 의도가 있거나, 긍정만으로 끝나지 않는 응답."""
    cleaned = text.strip()
    if not cleaned:
        return False
    if _NEGATIVE.search(cleaned):
        return True
    return not is_affirmative(cleaned)
