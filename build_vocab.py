"""APMS 공고 데이터 + 시드 용어로 Whisper 도메인 사전 생성."""

import json
import re
from collections import Counter
from pathlib import Path

import requests

from apms_config import API_KEY, BASE_URL, UP_KIND_CAT, UP_KIND_DOG
from vocab_refine import (
    ABBREVIATIONS,
    refine_abbreviation_counter,
    refine_medical_counter,
    refine_shelter_counter,
    top_n,
    top_n_with_seeds,
)
from whisper_tokens import WHISPER_MAX_PROMPT_TOKENS, build_whisper_prompt

MEDICAL_SEED = [
    "슬개골 탈구",
    "심장사상충",
    "심장사상충 음성",
    "심장사상충 양성",
    "내부 기생충",
    "외부 기생충",
    "진드기",
    "벼룩",
    "구내염",
    "치주염",
    "결막염",
    "각막 궤양",
    "피부병",
    "곰팡이성 피부병",
    "귓병",
    "외이염",
    "중이염",
    "탈장",
    "항문 탈장",
    "좌골 골절",
    "골절",
    "교통사고",
    "하반신 마비",
    "기립 불가",
    "개구호흡",
    "저체온",
    "탈수",
    "구토",
    "설사",
    "구더기",
    "기생충",
    "허피스",
    "예후 불량",
    "기력 저하",
    "인공 수유",
    "호흡 미약",
    "심잡음",
    "내출혈",
    "임신",
    "중성화 수술",
    "거상",
    "절개",
    "백신 접종",
    "종합 백신",
    "광견병",
    "혈액 검사",
    "방사선",
]

SHELTER_SEED = [
    "중성화 완료",
    "중성화 미완료",
    "중성화 O",
    "중성화 X",
    "마이크로칩",
    "내장칩",
    "칩 있음",
    "칩 없음",
    "추정 나이",
    "개월령",
    "주령",
    "성견",
    "자견",
    "노견",
    "입소",
    "입양",
    "유기",
    "구조",
    "소방서 구조",
    "포획",
    "보호중",
    "반환",
    "반환 예정",
    "견주 인계",
    "견주 인계 예정",
    "순함",
    "온순",
    "겁 많음",
    "활발",
    "사람 잘 따름",
    "어미 분리",
    "함께 입양",
    "꼬리 단미",
    "몸통 미용",
    "목줄",
    "하네스",
    "동물보호소",
    "동물보호센터",
    "파출소",
    "진료 예정",
    "자연사",
    "삼색",
    "치즈",
    "고등어",
]

ABBREVIATION_SEED = ["TNR", "DHPPL", "FVRCP"]

MEDICAL_KEYWORDS = re.compile(
    r"슬개골|심장사상충|진드기|벼룩|구내염|치주|결막염|피부병|피부질환|"
    r"귓병|외이염|탈장|항문|골절|좌골|교통사고|마비|기립|개구호흡|"
    r"저체온|구토|설사|구더기|기생충|허피스|예후|인공수유|심잡음|"
    r"내출혈|임신|호흡|탈모|부종|폐사|저하|쇠약|야윔|허피스"
)
SHELTER_KEYWORDS = re.compile(
    r"중성화|마이크로칩|내장칩|칩|입소|유기|구조|반환|인계|"
    r"보호|추정|개월|주령|성견|자견|어미|형제|단미|미용|"
    r"목줄|하네스|파출소|견주|순함|온순|겁|활발|경계"
)
LOCATION_RE = re.compile(
    r"([가-힣]+(?:동|읍|면|리|군|시|역|공원|아파트|보호소|센터))"
)

WHISPER_PROMPT_MAX_CHARS = 800  # fallback; 실제 한도는 whisper_tokens.WHISPER_MAX_PROMPT_TOKENS
TOP_N = 35
ROOT = Path(__file__).parent
CACHE_PATH = ROOT / "animals_cache.json"


def fetch_json(path: str, params: dict) -> dict:
    params = {"serviceKey": API_KEY, "_type": "json", **params}
    response = requests.get(f"{BASE_URL}/{path}", params=params, timeout=30)
    response.raise_for_status()
    return response.json()


def _normalize_items(data: dict) -> list[dict]:
    items = data.get("response", {}).get("body", {}).get("items", {})
    item = items.get("item") if items else None
    if not item:
        return []
    if isinstance(item, dict):
        return [item]
    return item


def fetch_all_kinds(up_kind_cd: str) -> list[str]:
    breeds: list[str] = []
    page = 1
    while True:
        data = fetch_json(
            "kind_v2",
            {"up_kind_cd": up_kind_cd, "pageNo": page, "numOfRows": 100},
        )
        body = data["response"]["body"]
        for row in _normalize_items(data):
            name = row.get("kindNm")
            if name:
                breeds.append(name)
        total = int(body.get("totalCount", 0))
        if page * 100 >= total or not _normalize_items(data):
            break
        page += 1
    return breeds


def fetch_animals(max_pages: int = 15, rows: int = 100) -> list[dict]:
    all_items: list[dict] = []
    for page in range(1, max_pages + 1):
        data = fetch_json(
            "abandonmentPublic_v2",
            {"pageNo": page, "numOfRows": rows},
        )
        batch = _normalize_items(data)
        if not batch:
            break
        all_items.extend(batch)
        total = int(data["response"]["body"].get("totalCount", 0))
        if page * rows >= total:
            break
        if page % 5 == 0:
            print(f"  ... {len(all_items)}건 수집", flush=True)
    return all_items


def load_animals(use_cache: bool = False, max_pages: int = 15) -> list[dict]:
    if use_cache and CACHE_PATH.exists():
        return json.loads(CACHE_PATH.read_text(encoding="utf-8"))
    animals = fetch_animals(max_pages=max_pages)
    CACHE_PATH.write_text(
        json.dumps(animals, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return animals


def extract_from_special_mark(
    text: str,
    medical: Counter,
    shelter: Counter,
) -> None:
    if not text or text.strip() in {".", "해당없음", "-"}:
        return
    for match in MEDICAL_KEYWORDS.findall(text):
        medical[match] += 1
    for match in SHELTER_KEYWORDS.findall(text):
        shelter[match] += 1
    for chunk in re.split(r"[,./·|]+", text):
        chunk = chunk.strip()
        if not (2 <= len(chunk) <= 30) or chunk.startswith("("):
            continue
        if MEDICAL_KEYWORDS.search(chunk):
            medical[chunk] += 1
        elif SHELTER_KEYWORDS.search(chunk):
            shelter[chunk] += 1


def extract_locations(places: list[str]) -> Counter:
    counter: Counter[str] = Counter()
    for place in places:
        if not place:
            continue
        for match in LOCATION_RE.findall(place):
            counter[match] += 1
    return counter


def merge_unique(*lists: list[str]) -> list[str]:
    seen: set[str] = set()
    merged: list[str] = []
    for items in lists:
        for item in items:
            if item and item not in seen:
                seen.add(item)
                merged.append(item)
    return merged


def build_vocab_from_animals(
    animals: list[dict],
    dog_breeds: list[str],
    cat_breeds: list[str],
) -> dict:
    breed_counter = Counter(
        animal.get("kindNm", "") for animal in animals if animal.get("kindNm")
    )
    medical_raw: Counter[str] = Counter()
    shelter_raw: Counter[str] = Counter()

    for term in MEDICAL_SEED:
        medical_raw[term] += 10
    for term in SHELTER_SEED:
        shelter_raw[term] += 10

    for animal in animals:
        extract_from_special_mark(animal.get("specialMark", ""), medical_raw, shelter_raw)

    medical_refined = refine_medical_counter(medical_raw)
    shelter_refined = refine_shelter_counter(shelter_raw)
    abbreviations = refine_abbreviation_counter(medical_raw, shelter_raw)
    for seed in ABBREVIATION_SEED:
        abbreviations[seed] += 1

    breeds_by_freq = [name for name, _ in breed_counter.most_common()]
    breeds_all = merge_unique(breeds_by_freq, dog_breeds, cat_breeds)

    places = [
        place
        for animal in animals
        for place in (animal.get("happenPlace"), animal.get("careAddr"))
        if place
    ]
    location_counter = extract_locations(places)

    return {
        "meta": {
            "animal_count": len(animals),
            "source": "APMS abandonmentPublicService_v2",
            "top_n": TOP_N,
        },
        "breeds": breeds_all[:TOP_N],
        "medical_terms": top_n_with_seeds(medical_refined, MEDICAL_SEED, TOP_N),
        "shelter_terms": top_n_with_seeds(shelter_refined, SHELTER_SEED, TOP_N),
        "abbreviations": top_n(abbreviations, min(TOP_N, len(ABBREVIATIONS) + 3)),
        "locations": top_n(location_counter, TOP_N),
    }


def save_outputs(vocab: dict) -> str:
    whisper_prompt, prompt_terms, token_info = build_whisper_prompt(vocab)

    vocab["meta"]["breed_count"] = len(vocab["breeds"])
    vocab["meta"]["medical_count"] = len(vocab["medical_terms"])
    vocab["meta"]["shelter_count"] = len(vocab["shelter_terms"])
    vocab["meta"]["abbreviation_count"] = len(vocab["abbreviations"])
    vocab["meta"]["location_count"] = len(vocab["locations"])
    vocab["meta"]["whisper_prompt"] = {
        "tokens": token_info,
        "included_counts": {cat: len(terms) for cat, terms in prompt_terms.items()},
    }
    vocab["prompt_terms"] = prompt_terms

    (ROOT / "domain_vocab.json").write_text(
        json.dumps(vocab, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    (ROOT / "whisper_prompt.py").write_text(
        f'WHISPER_PROMPT = "{whisper_prompt}"\n',
        encoding="utf-8",
    )
    return whisper_prompt


def main(use_cache: bool = False, max_pages: int = 15) -> None:
    print("품종 수집 중...")
    dog_breeds = fetch_all_kinds(UP_KIND_DOG)
    cat_breeds = fetch_all_kinds(UP_KIND_CAT)
    print(f"  개 {len(dog_breeds)}종, 고양이 {len(cat_breeds)}종")

    print("공고 수집 중...")
    animals = load_animals(use_cache=use_cache, max_pages=max_pages)
    print(f"  {len(animals)}건")

    vocab = build_vocab_from_animals(animals, dog_breeds, cat_breeds)
    whisper_prompt = save_outputs(vocab)

    print("domain_vocab.json 저장 완료")
    print(f"  breeds: {len(vocab['breeds'])}")
    print(f"  medical_terms: {len(vocab['medical_terms'])}")
    print(f"  shelter_terms: {len(vocab['shelter_terms'])}")
    print(f"  abbreviations: {len(vocab['abbreviations'])}")
    print(f"  locations: {len(vocab['locations'])}")
    tokens = vocab["meta"].get("whisper_prompt", {}).get("tokens", {})
    included = vocab["meta"].get("whisper_prompt", {}).get("included_counts", {})
    print(f"whisper_prompt.py 저장 완료 ({len(whisper_prompt)}자)")
    print(f"  whisper tokens: {tokens.get('whisper', '?')} / {WHISPER_MAX_PROMPT_TOKENS}")
    print(f"  tiktoken: {tokens.get('tiktoken_cl100k', '?')}")
    if included:
        print(f"  prompt 포함: {included}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Whisper 도메인 사전 생성")
    parser.add_argument(
        "--prompt-only",
        action="store_true",
        help="domain_vocab.json에서 whisper_prompt.py만 재생성",
    )
    parser.add_argument(
        "--cache",
        action="store_true",
        help="animals_cache.json 사용 (API 공고 재수집 생략)",
    )
    parser.add_argument(
        "--pages",
        type=int,
        default=15,
        help="공고 API 페이지 수 (기본 15)",
    )
    args = parser.parse_args()

    if args.prompt_only:
        vocab = json.loads((ROOT / "domain_vocab.json").read_text(encoding="utf-8"))
        prompt = save_outputs(vocab)
        tokens = vocab["meta"]["whisper_prompt"]["tokens"]
        included = vocab["meta"]["whisper_prompt"]["included_counts"]
        print(f"whisper_prompt.py 재생성 완료 ({len(prompt)}자)")
        print(f"  whisper tokens: {tokens['whisper']} / {WHISPER_MAX_PROMPT_TOKENS}")
        print(f"  tiktoken: {tokens['tiktoken_cl100k']}")
        print(f"  prompt 포함: {included}")
    else:
        main(use_cache=args.cache, max_pages=args.pages)
