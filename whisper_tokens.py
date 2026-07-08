"""Whisper initial_prompt 토큰 계산 및 224 토큰 한도 트리밍."""

from __future__ import annotations

WHISPER_MAX_PROMPT_TOKENS = 224
# "심장사상충"을 붙여쓴 형태로 자연 문장에 반복 노출해 띄어쓰기 분리("심장 사상충") 오인식을 억제
PROMPT_PREFIX = "유기동물 보호소 입양 공고 음성입니다. 심장사상충 검사로 심장사상충 음성 여부를 확인합니다. "

PROMPT_CATEGORY_ORDER = [
    "breeds",
    "medical_terms",
    "abbreviations",
    "shelter_terms",
    "locations",
]

_whisper_tokenizer = None


def get_whisper_tokenizer():
    global _whisper_tokenizer
    if _whisper_tokenizer is None:
        import whisper.tokenizer as wt

        _whisper_tokenizer = wt.get_tokenizer(
            multilingual=True,
            language="ko",
            task="transcribe",
        )
    return _whisper_tokenizer


def count_whisper_tokens(text: str) -> int:
    return len(get_whisper_tokenizer().encode(text))


def count_tiktoken(text: str, encoding: str = "cl100k_base") -> int:
    import tiktoken

    return len(tiktoken.get_encoding(encoding).encode(text))


def assemble_prompt(terms: list[str]) -> str:
    if not terms:
        return PROMPT_PREFIX.rstrip()
    return PROMPT_PREFIX + ", ".join(terms)


def _flatten(pools: dict[str, list[str]]) -> list[str]:
    terms: list[str] = []
    for cat in PROMPT_CATEGORY_ORDER:
        terms.extend(pools[cat])
    return terms


def build_whisper_prompt(
    vocab: dict,
    max_tokens: int = WHISPER_MAX_PROMPT_TOKENS,
) -> tuple[str, dict[str, list[str]], dict[str, int]]:
    """
    카테고리별 빈도순 리스트에서 라운드로빈으로 용어를 추가해
    whisper 224 토큰 한도 이내 프롬프트를 구성한다.
    (고빈도 품종·의료·보호소 용어가 골고루 포함되도록)
    """
    sources: dict[str, list[str]] = {
        cat: list(vocab.get(cat, [])) for cat in PROMPT_CATEGORY_ORDER
    }
    selected: dict[str, list[str]] = {cat: [] for cat in PROMPT_CATEGORY_ORDER}
    indices = {cat: 0 for cat in PROMPT_CATEGORY_ORDER}

    while True:
        added_any = False
        for cat in PROMPT_CATEGORY_ORDER:
            idx = indices[cat]
            if idx >= len(sources[cat]):
                continue
            term = sources[cat][idx]
            trial = {c: selected[c] + ([term] if c == cat else []) for c in PROMPT_CATEGORY_ORDER}
            # trial: selected with one more term in cat
            trial_selected = {c: list(selected[c]) for c in PROMPT_CATEGORY_ORDER}
            trial_selected[cat] = selected[cat] + [term]
            prompt = assemble_prompt(_flatten(trial_selected))
            if count_whisper_tokens(prompt) <= max_tokens:
                selected[cat].append(term)
                indices[cat] += 1
                added_any = True
            else:
                indices[cat] += 1  # skip too-long term, try next in category
        if not added_any:
            break
        if all(indices[c] >= len(sources[c]) for c in PROMPT_CATEGORY_ORDER):
            break

    prompt = assemble_prompt(_flatten(selected))
    token_info = {
        "whisper": count_whisper_tokens(prompt),
        "tiktoken_cl100k": count_tiktoken(prompt),
        "chars": len(prompt),
        "max_tokens": max_tokens,
    }
    return prompt, selected, token_info
