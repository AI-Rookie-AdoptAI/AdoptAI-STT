"""핸즈프리 음성 세션: TTS 안내 → 자유 발화 STT → 슬롯 추출 → 누락만 TTS 재질문.

프론트엔드가 제공하는 항목(보호소명·보호시작일·접종·건강검진 등)은
STT/재질문 대상에서 제외한다. API/UI는 이 모듈을 호출하지 않아도 되며.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from llm.askback import (
    DEFAULT_MAX_ROUNDS,
    AskBackEngine,
    AskBackRound,
    generate_question,
    pick_next_slot,
)
from llm.confirmation import build_slot_confirmation, is_affirmative
from llm.faithfulness_checker import FaithfulnessChecker, FaithfulnessResult, check_faithfulness
from llm.notice_generator import GeneratedNotice, NoticeGenerator, generate_notice
from llm.slot_extractor import SlotExtractor, detect_missing_slots
from models.slots import AdoptionNoticeSlots
from time_utils import korea_today
from tts.speak import INTRO_LINES, speak, speak_lines

# 프론트엔드에서 입력받아 전달한다고 가정 — STT/재질문 대상 아님
FRONTEND_PROVIDED_FIELDS: frozenset[str] = frozenset(
    {
        "shelter_name",
        "protection_start_date",
        "vaccination_status",
        "checkup_status",
    }
)

SpeakFn = Callable[[str], None]
ListenFn = Callable[[], str]


@dataclass
class VoiceSessionResult:
    """음성 세션 전체 결과."""

    intro_lines: list[str]
    freeform_text: str
    corrected_text: str
    slots: AdoptionNoticeSlots
    missing_slots: list[str]
    confirmation: str | None = None
    confirmation_answer: str | None = None
    askback_rounds: list[AskBackRound] = field(default_factory=list)
    completed: bool = False
    notice: GeneratedNotice | None = None
    faithfulness: FaithfulnessResult | None = None


def _default_listen() -> str:
    from stt.listen import listen

    return listen()


def _filter_stt_missing(missing: list[str]) -> list[str]:
    """프론트 제공 필드는 재질문 목록에서 제외한다."""
    return [name for name in missing if name not in FRONTEND_PROVIDED_FIELDS]


def run_voice_session(
    *,
    reference_date: date | None = None,
    max_rounds: int = DEFAULT_MAX_ROUNDS,
    speak_fn: SpeakFn | None = None,
    listen_fn: ListenFn | None = None,
    skip_intro: bool = False,
    confirm_slots: bool = True,
    generate_notice_on_complete: bool = True,
    extractor: SlotExtractor | None = None,
    askback: AskBackEngine | None = None,
    generator: NoticeGenerator | None = None,
    checker: FaithfulnessChecker | None = None,
) -> VoiceSessionResult:
    """
    핸즈프리 음성 입양 공고 작성 세션.

    순서 (필수):
      TTS 안내 → (TTS 종료) → STT 자유 발화 → 슬롯 추출
      → (선택) 짧은 확인 TTS → STT 긍정/수정
      → 누락 시 [TTS 질문 → STT 답변 → 슬롯 갱신] 반복
      → 완료 시 공고 생성 + Faithfulness

    speak_fn / listen_fn 을 주입하면 하드웨어 없이 테스트·연동할 수 있다.
    기본 speak는 edge-tts, 기본 listen은 마이크+Whisper.
    """
    do_speak = speak_fn or speak
    do_listen = listen_fn or _default_listen
    ref_date = reference_date or korea_today()

    worker = extractor or SlotExtractor()
    askback_engine = askback or AskBackEngine(client=worker._client, model=worker.model)

    intro = list(INTRO_LINES)
    if not skip_intro:
        if speak_fn is None:
            speak_lines(INTRO_LINES)
        else:
            for line in INTRO_LINES:
                do_speak(line)

    # TTS가 완전히 끝난 뒤에만 STT 시작
    freeform_text = do_listen().strip()
    if not freeform_text:
        raise RuntimeError("자유 발화 STT 결과가 비어 있습니다.")

    extraction = worker.extract_slots(freeform_text, reference_date=ref_date)
    slots = extraction.slots
    source_text = extraction.corrected_text
    missing = _filter_stt_missing(list(extraction.missing_slots))
    rounds: list[AskBackRound] = []
    answered_slots: set[str] = set()
    confirmation: str | None = None
    confirmation_answer: str | None = None

    # 짧은 확인 TTS — 들은 내용을 한 문장으로 되묻고 수정 기회를 준다
    if confirm_slots:
        confirmation = build_slot_confirmation(slots)
        if confirmation:
            do_speak(confirmation)
            confirmation_answer = do_listen().strip()
            if confirmation_answer and not is_affirmative(confirmation_answer):
                merged = f"{source_text}\n{confirmation_answer}"
                try:
                    corrected = worker.extract_slots(merged, reference_date=ref_date)
                    slots = corrected.slots
                    source_text = corrected.corrected_text
                    missing = _filter_stt_missing(list(corrected.missing_slots))
                except Exception:
                    pass

    for _ in range(max_rounds):
        next_slot = pick_next_slot(missing)
        if next_slot is None:
            break
        if next_slot in FRONTEND_PROVIDED_FIELDS:
            missing = [m for m in missing if m != next_slot]
            continue

        question = generate_question(next_slot)
        do_speak(question)  # TTS 종료 후
        answer = do_listen().strip()  # STT
        if not answer:
            break

        try:
            slots, source_text = askback_engine.update_slots(
                slots,
                next_slot,
                answer,
                source_text,
                reference_date=ref_date,
            )
        except Exception:
            break

        rounds.append(AskBackRound(slot_name=next_slot, question=question, answer=answer))
        answered_slots.add(next_slot)
        missing = _filter_stt_missing(
            detect_missing_slots(
                slots,
                source_text,
                reference_date=ref_date,
                answered_slots=answered_slots,
            )
        )

    completed = not missing
    result = VoiceSessionResult(
        intro_lines=intro,
        freeform_text=freeform_text,
        corrected_text=source_text,
        slots=slots,
        missing_slots=missing,
        confirmation=confirmation,
        confirmation_answer=confirmation_answer,
        askback_rounds=rounds,
        completed=completed,
    )

    if not (generate_notice_on_complete and completed):
        return result

    notice_gen = generator or NoticeGenerator(client=worker._client, model=worker.model)
    faith_checker = checker or FaithfulnessChecker(
        client=worker._client, model=worker.model
    )
    notice = generate_notice(slots, generator=notice_gen)
    faithfulness = check_faithfulness(notice, slots, checker=faith_checker)
    result.notice = notice
    result.faithfulness = faithfulness
    return result


def _demo() -> int:
    """텍스트 콜백으로 음성 세션 흐름을 시뮬레이션한다 (마이크/스피커 불필요)."""
    print("AdoptAI 핸즈프리 음성 세션 데모 (speak/listen 콜백 시뮬레이션)\n")

    spoken: list[str] = []
    answers = iter(
        [
            # 자유 발화
            "이름은 초코이고 3살 정도 된 푸들이에요. "
            "사람을 정말 좋아하고 산책을 좋아합니다. "
            "중성화는 되어 있고 체중은 4kg, 어제 대현동에서 구조했어요. "
            "문의는 064-710-4805 로 주세요.",
            # 요약 확인
            "네 맞아요",
            # 혹시 남는 슬롯용
            "수컷이에요",
            "064-710-4805",
        ]
    )

    def fake_speak(text: str) -> None:
        spoken.append(text)
        print(f"[TTS] {text}")

    def fake_listen() -> str:
        try:
            text = next(answers)
        except StopIteration:
            return ""
        print(f"[STT] {text}")
        return text

    try:
        result = run_voice_session(
            reference_date=date(2026, 7, 14),
            speak_fn=fake_speak,
            listen_fn=fake_listen,
            max_rounds=5,
        )
    except RuntimeError as exc:
        print(f"오류: {exc}")
        return 1

    print(f"\n안내 TTS 문장 수: {len(result.intro_lines)}")
    print(f"자유 발화: {result.freeform_text}")
    print(f"확인 TTS: {result.confirmation}")
    print(f"확인 답변: {result.confirmation_answer}")
    print(f"재질문 횟수: {len(result.askback_rounds)}")
    for idx, round_ in enumerate(result.askback_rounds, start=1):
        print(f"  {idx}. [{round_.slot_name}] {round_.question} → {round_.answer}")
    print(f"누락 슬롯: {result.missing_slots or '(없음)'}")
    print(f"완료: {result.completed}")
    print(f"슬롯:\n{result.slots.model_dump_json(indent=2)}")
    if result.notice:
        print(f"\n공고 제목: {result.notice.title}")
    if result.faithfulness:
        print(f"Faithfulness: {result.faithfulness.passed}")

    # 안내가 슬롯 나열이 아닌지 확인
    intro_joined = " ".join(result.intro_lines)
    assert "품종" not in intro_joined or "자유롭게" in intro_joined
    return 0 if result.completed else 2


if __name__ == "__main__":
    raise SystemExit(_demo())
