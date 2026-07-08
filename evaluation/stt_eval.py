"""faster-whisper 프롬프트 컨디셔닝 WER 평가."""

from __future__ import annotations

import json
import re
import sys
from dataclasses import asdict, dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from jiwer import Compose, ReduceToListOfListOfChars, RemovePunctuation, Strip, wer

from stt.transcribe import get_model, transcribe

EVAL_DIR = Path(__file__).parent
SAMPLES_DIR = EVAL_DIR / "samples"
GROUND_TRUTH_PATH = EVAL_DIR / "ground_truth.json"
RESULTS_PATH = EVAL_DIR / "wer_results.json"

AUDIO_EXTENSIONS = {".m4a", ".mp3", ".wav", ".flac", ".ogg", ".webm"}

WER_TRANSFORM = Compose(
    [
        RemovePunctuation(),
        Strip(),
        ReduceToListOfListOfChars(),
    ]
)


@dataclass
class EvalSample:
    audio_path: Path
    reference: str


@dataclass
class EvalResult:
    sample: str
    reference: str
    hypothesis_with_prompt: str
    hypothesis_without_prompt: str
    wer_with_prompt: float
    wer_without_prompt: float


def load_ground_truth(path: Path = GROUND_TRUTH_PATH) -> dict[str, str]:
    if not path.is_file():
        raise FileNotFoundError(f"정답 파일을 찾을 수 없습니다: {path}")

    data = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path}은 파일명 → reference 매핑 객체여야 합니다.")

    ground_truth: dict[str, str] = {}
    for filename, reference in data.items():
        if not isinstance(filename, str) or not isinstance(reference, str):
            raise ValueError(f"{path}의 각 항목은 문자열 파일명과 reference여야 합니다.")
        reference = reference.strip()
        if not reference:
            raise ValueError(f"{filename}: reference가 비어 있습니다.")
        ground_truth[filename] = reference
    return ground_truth


def scan_audio_samples(samples_dir: Path = SAMPLES_DIR) -> list[Path]:
    if not samples_dir.is_dir():
        raise FileNotFoundError(f"샘플 폴더를 찾을 수 없습니다: {samples_dir}")

    audio_paths = sorted(
        path for path in samples_dir.iterdir()
        if path.is_file() and path.suffix.lower() in AUDIO_EXTENSIONS
    )
    if not audio_paths:
        raise FileNotFoundError(
            f"평가할 음성 파일이 없습니다: {samples_dir} "
            f"(지원 확장자: {', '.join(sorted(AUDIO_EXTENSIONS))})"
        )
    return audio_paths


def load_eval_samples(
    *,
    samples_dir: Path = SAMPLES_DIR,
    ground_truth_path: Path = GROUND_TRUTH_PATH,
) -> list[EvalSample]:
    ground_truth = load_ground_truth(ground_truth_path)
    audio_paths = scan_audio_samples(samples_dir)

    samples: list[EvalSample] = []
    missing_references: list[str] = []

    for audio_path in audio_paths:
        reference = ground_truth.get(audio_path.name)
        if reference is None:
            missing_references.append(audio_path.name)
            continue
        samples.append(EvalSample(audio_path=audio_path, reference=reference))

    if missing_references:
        raise ValueError(
            "ground_truth.json에 reference가 없는 샘플이 있습니다: "
            + ", ".join(missing_references)
        )

    unused_references = sorted(set(ground_truth) - {path.name for path in audio_paths})
    if unused_references:
        print(
            "참고: samples 폴더에 없어 건너뛴 ground_truth 항목: "
            + ", ".join(unused_references)
        )

    return samples


def normalize_for_display(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def compute_wer(reference: str, hypothesis: str) -> float:
    ref = normalize_for_display(reference)
    hyp = normalize_for_display(hypothesis)
    if not ref:
        return 0.0 if not hyp else 1.0
    return wer(ref, hyp, reference_transform=WER_TRANSFORM, hypothesis_transform=WER_TRANSFORM)


def evaluate_prompt_conditioning(samples: list[EvalSample]) -> list[EvalResult]:
    """프롬프트 유무에 따른 WER을 샘플별·평균으로 계산한다."""
    print("Whisper large-v3 모델 로딩 중...")
    get_model()

    results: list[EvalResult] = []

    for idx, sample in enumerate(samples, start=1):
        print(f"\n[{idx}/{len(samples)}] transcribe: {sample.audio_path.name}")

        with_prompt = transcribe(sample.audio_path, use_prompt=True)
        without_prompt = transcribe(sample.audio_path, use_prompt=False)

        wer_with = compute_wer(sample.reference, with_prompt)
        wer_without = compute_wer(sample.reference, without_prompt)

        results.append(
            EvalResult(
                sample=sample.audio_path.name,
                reference=sample.reference,
                hypothesis_with_prompt=with_prompt,
                hypothesis_without_prompt=without_prompt,
                wer_with_prompt=wer_with,
                wer_without_prompt=wer_without,
            )
        )

        print(f"  reference : {sample.reference}")
        print(f"  + prompt  : {with_prompt}")
        print(f"  - prompt  : {without_prompt}")
        print(f"  WER (+)   : {wer_with:.4f}")
        print(f"  WER (-)   : {wer_without:.4f}")

    return results


def print_summary(results: list[EvalResult]) -> None:
    if not results:
        print("\n평가 결과가 없습니다.")
        return

    avg_with = sum(r.wer_with_prompt for r in results) / len(results)
    avg_without = sum(r.wer_without_prompt for r in results) / len(results)
    delta = avg_without - avg_with

    print("\n" + "=" * 72)
    print("WER 요약 (문자 단위, jiwer)")
    print("=" * 72)
    print(f"{'샘플':<12} {'WER (+prompt)':<16} {'WER (-prompt)':<16} {'개선':<10}")
    print("-" * 72)
    for result in results:
        improvement = result.wer_without_prompt - result.wer_with_prompt
        sign = "+" if improvement >= 0 else ""
        print(
            f"{result.sample:<12} "
            f"{result.wer_with_prompt:<16.4f} "
            f"{result.wer_without_prompt:<16.4f} "
            f"{sign}{improvement:.4f}"
        )
    print("-" * 72)
    print(f"{'평균':<12} {avg_with:<16.4f} {avg_without:<16.4f} {delta:+.4f}")
    print()
    if delta > 0:
        print(f"프롬프트 적용 시 평균 WER {delta:.4f} ({delta / avg_without * 100:.1f}%) 개선")
    elif delta < 0:
        print(f"프롬프트 미적용 시 평균 WER {-delta:.4f} 더 낮음 (이 샘플 기준)")
    else:
        print("프롬프트 유무에 따른 평균 WER 차이 없음")


def save_results(results: list[EvalResult], path: Path) -> None:
    if not results:
        payload = {
            "samples": [],
            "summary": {
                "avg_wer_with_prompt": None,
                "avg_wer_without_prompt": None,
                "avg_improvement": None,
            },
        }
    else:
        avg_with = sum(r.wer_with_prompt for r in results) / len(results)
        avg_without = sum(r.wer_without_prompt for r in results) / len(results)
        payload = {
            "samples": [asdict(r) for r in results],
            "summary": {
                "avg_wer_with_prompt": round(avg_with, 4),
                "avg_wer_without_prompt": round(avg_without, 4),
                "avg_improvement": round(avg_without - avg_with, 4),
            },
        }

    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n결과 저장: {path}")


def main() -> int:
    print("AdoptAI STT 프롬프트 컨디셔닝 WER 평가")
    print(f"정답 파일: {GROUND_TRUTH_PATH}")
    print(f"샘플 경로: {SAMPLES_DIR}")

    samples = load_eval_samples()
    print(f"샘플 수: {len(samples)}")

    results = evaluate_prompt_conditioning(samples)
    print_summary(results)
    save_results(results, RESULTS_PATH)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
