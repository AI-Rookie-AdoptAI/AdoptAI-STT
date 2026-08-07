"""AdoptAI 입양 공고 슬롯 — Pydantic v2 모델."""

from __future__ import annotations

from datetime import date
from enum import StrEnum
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field


class HeartwormResult(StrEnum):
    NEGATIVE = "음성"
    POSITIVE = "양성"
    NOT_TESTED = "미검사"
    UNKNOWN = "미상"


class Sex(StrEnum):
    MALE = "수컷"
    FEMALE = "암컷"
    UNKNOWN = "미상"


class AgeUnit(StrEnum):
    YEAR = "년"
    MONTH = "개월"
    DAY = "일"


class ContactMethodType(StrEnum):
    PHONE = "phone"
    INSTAGRAM = "instagram"
    KAKAO = "kakao"
    OTHER = "other"


class ContactMethod(BaseModel):
    """입양 문의 방법."""

    model_config = ConfigDict(json_schema_extra={"examples": [{"type": "phone", "value": "064-710-4805"}]})

    type: Annotated[
        ContactMethodType,
        Field(description="문의 채널 유형", examples=["phone", "instagram", "kakao", "other"]),
    ]
    value: Annotated[
        str,
        Field(min_length=1, description="문의 연락처 값", examples=["064-710-4805", "adopt_ai"]),
    ]


class EstimatedAge(BaseModel):
    """추정 나이(숫자 + 단위)."""

    model_config = ConfigDict(json_schema_extra={"examples": [{"value": 2, "unit": "년"}]})

    value: Annotated[float, Field(ge=0, description="나이 수치", examples=[2, 6, 60])]
    unit: Annotated[AgeUnit, Field(description="나이 단위", examples=["년", "개월", "일"])]


class SlotFieldMeta(BaseModel):
    """슬롯 필드 메타데이터(스키마 문서화·프롬프트 생성용)."""

    name: str
    required: bool
    type: str
    description: str
    examples: list[str | float | bool | dict | list]


SLOT_FIELD_META: list[SlotFieldMeta] = [
    SlotFieldMeta(
        name="name",
        required=False,
        type="string",
        description="반려동물 이름. 이름이 아직 없거나 언급되지 않으면 비워 둔다.",
        examples=["보리", "초코"],
    ),
    SlotFieldMeta(
        name="species",
        required=False,
        type="string",
        description="동물 종류. 개/고양이/그 외 동물을 dog/cat/other로 구분한다.",
        examples=["dog", "cat", "other"],
    ),
    SlotFieldMeta(
        name="breed",
        required=True,
        type="string",
        description="동물 품종. 대분류(개/고양이)와 세부 품종을 포함할 수 있다.",
        examples=["말티즈", "한국 고양이", "믹스견"],
    ),
    SlotFieldMeta(
        name="estimated_age",
        required=True,
        type="object",
        description="추정 나이. 숫자와 단위(년/개월/일)로 표현한다.",
        examples=[{"value": 2, "unit": "년"}, {"value": 6, "unit": "개월"}],
    ),
    SlotFieldMeta(
        name="sex",
        required=True,
        type="string",
        description="성별",
        examples=["수컷", "암컷", "미상"],
    ),
    SlotFieldMeta(
        name="is_neutered",
        required=True,
        type="boolean",
        description="중성화 수술 여부",
        examples=[True, False],
    ),
    SlotFieldMeta(
        name="is_vaccinated",
        required=True,
        type="boolean",
        description="기본 예방접종(종합백신 등) 완료 여부. 미확인이면 null",
        examples=[True, False],
    ),
    SlotFieldMeta(
        name="heartworm_result",
        required=False,
        type="string",
        description="심장사상충 검사 결과 (음성/양성/미검사/미상)",
        examples=["음성", "양성", "미검사", "미상"],
    ),
    SlotFieldMeta(
        name="microchip_registered",
        required=False,
        type="boolean",
        description="마이크로칩 등록 여부. 미확인이면 null",
        examples=[True, False],
    ),
    SlotFieldMeta(
        name="weight_kg",
        required=True,
        type="number",
        description="체중(킬로그램)",
        examples=[0.2, 3.5, 12],
    ),
    SlotFieldMeta(
        name="appearance",
        required=False,
        type="string",
        description="모색 및 외형 특징(털색, 크기, 눈 색, 특이한 표식 등)",
        examples=["흰색", "삼색", "블랙탄, 단모"],
    ),
    SlotFieldMeta(
        name="health_conditions",
        required=False,
        type="array",
        description="건강 상태 및 확인된 질환명 목록. 건강 이상이 없다고 확인되면 '특이사항 없음'을 담을 수 있다.",
        examples=[[], ["특이사항 없음"], ["심장사상충"], ["피부병", "슬개골 탈구"]],
    ),
    SlotFieldMeta(
        name="personality_notes",
        required=False,
        type="string",
        description="성격, 행동 특성, 구조 경위 등 입양 희망자에게 전달할 특이사항",
        examples=["사람을 잘 따름, 온순함", "활발하고 장난기 많음"],
    ),
    SlotFieldMeta(
        name="rescue_region",
        required=True,
        type="string",
        description="구조(발견) 지역. 행정구역 또는 구체적 장소",
        examples=["제주시 일도이동", "경남 창원시 성산구 대방동"],
    ),
    SlotFieldMeta(
        name="rescue_date",
        required=True,
        type="string",
        description="구조(발견) 일자(ISO 8601, YYYY-MM-DD)",
        examples=["2026-06-30"],
    ),
    SlotFieldMeta(
        name="contact_methods",
        required=True,
        type="array",
        description=(
            "입양 문의 방법 목록. 각 항목은 type(phone|instagram|kakao|other)과 value로 구성한다."
        ),
        examples=[
            [{"type": "phone", "value": "02-1234-5678"}],
            [
                {"type": "phone", "value": "02-1234-5678"},
                {"type": "kakao", "value": "adopt_ai"},
            ],
        ],
    ),
]


class AdoptionNoticeSlots(BaseModel):
    """유기동물 입양 공고 자동 생성 슬롯."""

    model_config = ConfigDict(
        json_schema_extra={
            "examples": [
                {
                    "name": "보리",
                    "species": "dog",
                    "breed": "말티즈",
                    "estimated_age": {"value": 11, "unit": "년"},
                    "sex": "수컷",
                    "is_neutered": True,
                    "is_vaccinated": True,
                    "heartworm_result": "음성",
                    "microchip_registered": True,
                    "weight_kg": 3.0,
                    "appearance": "흰색",
                    "health_conditions": [],
                    "personality_notes": "사람을 잘 따름, 온순함",
                    "rescue_region": "경남 창원시 성산구 대방동",
                    "rescue_date": "2026-06-30",
                    "contact_methods": [{"type": "phone", "value": "064-710-4805"}],
                }
            ]
        }
    )

    # --- required ---
    breed: Annotated[
        str,
        Field(
            min_length=1,
            description="동물 품종. 대분류(개/고양이)와 세부 품종을 포함할 수 있다.",
            examples=["말티즈", "한국 고양이", "믹스견"],
        ),
    ]
    estimated_age: Annotated[
        EstimatedAge,
        Field(description="추정 나이. 숫자와 단위(년/개월/일)로 표현한다."),
    ]
    sex: Annotated[Sex, Field(description="성별", examples=["수컷", "암컷", "미상"])]
    is_neutered: Annotated[bool, Field(description="중성화 수술 여부", examples=[True, False])]
    is_vaccinated: Annotated[
        bool | None,
        Field(default=None, description="기본 예방접종 완료 여부. 미확인이면 null", examples=[True, False]),
    ] = None
    weight_kg: Annotated[
        float,
        Field(ge=0, description="체중(킬로그램)", examples=[0.2, 3.5, 12]),
    ]
    rescue_region: Annotated[
        str,
        Field(
            min_length=1,
            description="구조(발견) 지역. 행정구역 또는 구체적 장소",
            examples=["제주시 일도이동", "서울 강남구 역삼동"],
        ),
    ]
    rescue_date: Annotated[
        date,
        Field(description="구조(발견) 일자(ISO 8601, YYYY-MM-DD)", examples=["2026-06-30"]),
    ]
    contact_methods: Annotated[
        list[ContactMethod],
        Field(
            default_factory=list,
            description=(
                "입양 문의 방법 목록. type은 phone|instagram|kakao|other, value는 연락처 값."
            ),
            examples=[
                [{"type": "phone", "value": "02-1234-5678"}],
                [
                    {"type": "phone", "value": "02-1234-5678"},
                    {"type": "kakao", "value": "adopt_ai"},
                ],
            ],
        ),
    ]

    # --- optional ---
    heartworm_result: Annotated[
        HeartwormResult | None,
        Field(default=None, description="심장사상충 검사 결과", examples=["음성", "양성", "미검사"]),
    ] = None
    microchip_registered: Annotated[
        bool | None,
        Field(default=None, description="마이크로칩 등록 여부. 미확인이면 null", examples=[True, False]),
    ] = None
    name: Annotated[
        str | None,
        Field(
            default=None,
            description="반려동물 이름. 미언급 시 null",
            examples=["보리", "초코"],
        ),
    ] = None
    species: Annotated[
        Literal["dog", "cat", "other"] | None,
        Field(
            default=None,
            description="동물 종류. dog(개), cat(고양이), other(그 외)",
            examples=["dog", "cat", "other"],
        ),
    ] = None
    appearance: Annotated[
        str | None,
        Field(
            default=None,
            description="모색 및 외형 특징(털색, 크기, 눈 색, 특이한 표식 등)",
            examples=["흰색", "삼색", "블랙탄, 단모"],
        ),
    ] = None
    health_conditions: Annotated[
        list[str],
        Field(
            default_factory=list,
            description="건강 상태 및 확인된 질환명 목록. 건강 이상이 없다고 확인되면 '특이사항 없음'을 담을 수 있다.",
            examples=[[], ["특이사항 없음"], ["심장사상충"], ["피부병", "슬개골 탈구"]],
        ),
    ]
    personality_notes: Annotated[
        str | None,
        Field(
            default=None,
            description="성격, 행동 특성, 구조 경위 등 입양 희망자에게 전달할 특이사항",
            examples=["사람을 잘 따름, 온순함", "활발하고 장난기 많음"],
        ),
    ] = None

    @classmethod
    def required_field_names(cls) -> list[str]:
        return [meta.name for meta in SLOT_FIELD_META if meta.required]

    @classmethod
    def optional_field_names(cls) -> list[str]:
        return [meta.name for meta in SLOT_FIELD_META if not meta.required]
