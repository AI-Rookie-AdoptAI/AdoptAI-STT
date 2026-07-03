"""faster-whisper 프롬프트 컨디셔닝 WER 평가."""

from __future__ import annotations

import asyncio
import re
import sys
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import edge_tts
from jiwer import Compose, ReduceToListOfListOfChars, RemovePunctuation, Strip, wer

from stt.transcribe import get_model, transcribe

SAMPLES_DIR = Path(__file__).parent / "samples"
TTS_VOICE = "ko-KR-SunHiNeural"

# 보호소 실무자가 말할 법한 테스트 문장 5개
TEST_SENTENCES: list[str] = [
    "믹스견 추정 3살 수컷이고요, 슬개골 탈구 2기입니다. 사람은 잘 따라요.",
    "한국 고양이 암컷이에요. 중성화 완료했고 심장사상충 음성입니다.",
    "말티즈로 추정되는데요, 마이크로칩 없고 FVRCP 접종은 했어요.",
    "진돗견 수컷, 중성화 미완료, 체중 12킬로, 제주시에서 구조됐습니다.",
    "비숑 프리제 암컷, TNR 대상이고 피부병 치료 중입니다. 동물보호센터로 문의 주세요.",
]

WER_TRANSFORM = Compose(
    [
        RemovePunctuation(),
        Strip(),
        ReduceToListOfListOfChars(),
    ]
)


@dataclass
class EvalResult:
    reference: str
    hypothesis_with_prompt: str
    hypothesis_without_prompt: str
    wer_with_prompt: float
    wer_without_prompt: float


def normalize_for_display(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def compute_wer(reference: str, hypothesis: str) -> float:
    ref = normalize_for_display(reference)
    hyp = normalize_for_display(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return wer(ref, hyp, reference_transform=WER_TRANSFORM, hypothesis_transform=WER_TRANSFORM)


async def synthesize_sample(text: str, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    communicate = edge_tts.Communicate(text, TTS_VOICE)
    await communicate.save(str(output_path))


async def ensure_sample_audio() -> list[Path]:
    paths: list[Path] = []
    for idx, sentence in enumerate(TEST_SENTENCES, start=1):
        path = SAMPLES_DIR / f"sample_{idx:02d}.mp3"
        if not path.exists():
            print(f"[TTS] 샘플 {idx} 음성 생성 중...")
            await synthesize_sample(sentence, path)
        paths.append(path)
    return paths


def evaluate_prompt_conditioning() -> list[EvalResult]:
    """프롬프트 유무에 따른 WER을 샘플별·평균으로 계산한다."""
    print("Whisper large-v3 모델 로딩 중...")
    get_model()

    audio_paths = asyncio.run(ensure_sample_audio())
    results: list[EvalResult] = []

    for idx, (reference, audio_path) in enumerate(zip(TEST_SENTENCES, audio_paths), start=1):
        print(f"\n[{idx}/{len(TEST_SENTENCES)}] transcribe: {audio_path.name}")

        with_prompt = transcribe(audio_path, use_prompt=True)
        without_prompt = transcribe(audio_path, use_prompt=False)

        wer_with = compute_wer(reference, with_prompt)
        wer_without = compute_wer(reference, without_prompt)

        results.append(
            EvalResult(
                reference=reference,
                hypothesis_with_prompt=with_prompt,
                hypothesis_without_prompt=without_prompt,
                wer_with_prompt=wer_with,
                wer_without_prompt=wer_without,
            )
        )

        print(f"  reference : {reference}")
        print(f"  + prompt  : {with_prompt}")
        print(f"  - prompt  : {without_prompt}")
        print(f"  WER (+)   : {wer_with:.4f}")
        print(f"  WER (-)   : {wer_without:.4f}")

    return results


def print_summary(results: list[EvalResult]) -> None:
    avg_with = sum(r.wer_with_prompt for r in results) / len(results)
    avg_without = sum(r.wer_without_prompt for r in results) / len(results)
    delta = avg_without - avg_with

    print("\n" + "=" * 60)
    print("WER 요약 (문자 단위, jiwer)")
    print("=" * 60)
    print(f"{'#':<4} {'WER (+prompt)':<16} {'WER (-prompt)':<16} {'개선':<10}")
    print("-" * 60)
    for idx, result in enumerate(results, start=1):
        improvement = result.wer_without_prompt - result.wer_with_prompt
        sign = "+" if improvement >= 0 else ""
        print(
            f"{idx:<4} "
            f"{result.wer_with_prompt:<16.4f} "
            f"{result.wer_without_prompt:<16.4f} "
            f"{sign}{improvement:.4f}"
        )
    print("-" * 60)
    print(f"{'평균':<4} {avg_with:<16.4f} {avg_without:<16.4f} {delta:+.4f}")
    print()
    if delta > 0:
        print(f"프롬프트 적용 시 평균 WER {delta:.4f} ({delta / avg_without * 100:.1f}%) 개선")
    elif delta < 0:
        print(f"프롬프트 미적용 시 평균 WER {-delta:.4f} 더 낮음 (이 샘플 기준)")
    else:
        print("프롬프트 유무에 따른 평균 WER 차이 없음")


def main() -> int:
    if sys.platform == "win32":
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

    print("AdoptAI STT 프롬프트 컨디셔닝 WER 평가")
    print(f"샘플 수: {len(TEST_SENTENCES)}")
    print(f"샘플 저장: {SAMPLES_DIR}")

    results = evaluate_prompt_conditioning()
    print_summary(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
