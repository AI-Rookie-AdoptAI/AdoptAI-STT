"""domain_vocab 정제: 코드/문장형 제거, 동의어 통일, 카테고리 분류."""

import re
from collections import Counter

DATE_CODE_RE = re.compile(
    r"\d{2,4}-\d+|"
    r"\d{4}-\d{3,}|"
    r"개체관리번호|"
    r"^\d+-\d+\s|"
    r"^\d+번|"
    r"^\d{2,4}\s*-\s*\d+|"
    r"공고번호\s*\d+"
)

ABBREVIATIONS = frozenset({
    "TNR", "DHPPL", "FVRCP", "DHPP", "Rabies", "KC", "FIP",
})

SENTENCE_MARKERS = re.compile(
    r"있다|있음|했다|함$|필요|모니터링|지켜봐야|상태|편이고|"
    r"으로\s|당시|있다고|보임|심한건지|쓰러져|사료됨|"
    r"귀여운|예쁘|형제|함께\s*입소|마리\s|두\s|주령\s*이유|"
    r"하고|많은편|없이|동시|구조견|호더"
)

# Whisper에 부적합한 단독 짧은 토큰 (복합형이 있으면 제외)
VAGUE_SHELTER_TERMS = frozenset({"겁", "칩", "보호", "인계", "어미", "단미"})

MEDICAL_CANONICAL: dict[str, str] = {
    "기력매우저하": "기력 저하",
    "기력저하": "기력 저하",
    "기력매우 저하": "기력 저하",
    "기력 매우 저하": "기력 저하",
    "기력없음": "기력 저하",
    "활력저하": "기력 저하",
    "기립불가": "기립 불가",
    "기립불능": "기립 불가",
    "기립 불능": "기립 불가",
    "하반신마비": "하반신 마비",
    "교통사고추정": "교통사고",
    "교통사고 추정": "교통사고",
    "예후불량": "예후 불량",
    "예후매우불량": "예후 매우 불량",
    "예후는불량함": "예후 불량",
    "인공수유": "인공 수유",
    "인공수유거부": "인공 수유",
    "저체온증": "저체온",
    "호흡미약": "호흡 미약",
    "호흡기심함": "호흡기 질환",
    "호흡기증상": "호흡기 질환",
    "호흡기질환": "호흡기 질환",
    "진드기오염": "진드기",
    "진드기감염": "진드기",
    "구더기많음": "구더기",
    "구더기오염": "구더기",
    "외부기생충감염": "외부 기생충",
    "외부기생충": "외부 기생충",
    "내외부기생충": "내부 기생충",
    "심장사상충양성": "심장사상충 양성",
    "심장사상충약": "심장사상충",
    "피부질환": "피부병",
    "좌골골절": "좌골 골절",
    "좌측좌골골절": "좌골 골절",
    "후구골절": "골절",
    "골반골절": "골반 골절",
    "척추골절": "골절",
    "허피스감염": "허피스",
    "설사심함": "설사",
    "설사증": "설사",
    "매우야윔": "야윔",
    "많이야윔": "야윔",
    "다소야윔": "야윔",
}

SHELTER_CANONICAL: dict[str, str] = {
    "겁많음": "겁 많음",
    "겁있음": "겁 많음",
    "겁이많음": "겁 많음",
    "겁이 많음": "겁 많음",
    "칩있음": "칩 있음",
    "칩없음": "칩 없음",
    "내장칩있음": "내장칩",
    "내장칩 있음": "내장칩",
    "온순함": "온순",
    "경계심": "경계",
    "경계심함": "경계",
    "경계심이많음": "경계",
    "약간경계심": "경계",
    "몸통미용됨": "몸통 미용",
    "꼬리단미": "꼬리 단미",
    "꼬리단미안됨": "꼬리 단미",
    "중성화o": "중성화 O",
    "중성화x": "중성화 X",
    "2개월추정": "2개월 추정",
    "2개월령추정": "2개월 추정",
    "3개월추정": "3개월 추정",
}

ATOMIC_MEDICAL = frozenset({
    "슬개골 탈구", "심장사상충", "심장사상충 음성", "심장사상충 양성",
    "내부 기생충", "외부 기생충", "진드기", "벼룩", "구내염", "치주염",
    "결막염", "각막 궤양", "피부병", "곰팡이성 피부병", "귓병",
    "외이염", "중이염", "탈장", "항문 탈장", "골절", "골반 골절",
    "좌골 골절", "교통사고", "하반신 마비", "기립 불가", "개구호흡",
    "저체온", "탈수", "구토", "설사", "구더기", "기생충", "허피스",
    "예후 불량", "예후 매우 불량", "인공 수유", "호흡 미약",
    "호흡기 질환", "심잡음", "내출혈", "임신", "중성화 수술",
    "거상", "절개", "백신 접종", "종합 백신", "광견병",
    "혈액 검사", "방사선", "마비", "부종", "탈모", "폐사", "쇠약",
    "야윔", "기력 저하", "호흡",
})

MEDICAL_SPLIT_MAP: dict[str, str] = {
    "슬개골": "슬개골 탈구",
    "탈구": "슬개골 탈구",
    "심장사상충": "심장사상충",
    "구내염": "구내염",
    "결막염": "결막염",
    "피부병": "피부병",
    "곰팡이": "곰팡이성 피부병",
    "구더기": "구더기",
    "진드기": "진드기",
    "벼룩": "벼룩",
    "기생충": "기생충",
    "허피스": "허피스",
    "외이염": "외이염",
    "중이염": "중이염",
    "골절": "골절",
    "좌골": "좌골 골절",
    "마비": "하반신 마비",
    "교통사고": "교통사고",
    "저체온": "저체온",
    "설사": "설사",
    "구토": "구토",
    "탈장": "탈장",
    "항문": "항문 탈장",
    "심잡음": "심잡음",
    "임신": "임신",
    "폐사": "폐사",
    "쇠약": "쇠약",
    "야윔": "야윔",
    "기력": "기력 저하",
    "기력저하": "기력 저하",
    "기력없음": "기력 저하",
    "활력저하": "기력 저하",
    "호흡": "호흡 미약",
    "개구호흡": "개구호흡",
    "치주염": "치주염",
    "귓병": "귓병",
    "탈수": "탈수",
    "부종": "부종",
    "내출혈": "내출혈",
    "예후": "예후 불량",
}


def normalize_key(text: str) -> str:
    return re.sub(r"\s+", "", text.strip().lower())


def canonicalize(text: str, mapping: dict[str, str]) -> str:
    key = normalize_key(text)
    if key in mapping:
        return mapping[key]
    for alias, canonical in mapping.items():
        if normalize_key(alias) == key:
            return canonical
    return text.strip()


def has_date_or_code(text: str) -> bool:
    if DATE_CODE_RE.search(text):
        return True
    if re.search(r"^\d", text.strip()):
        return True
    if re.fullmatch(r"[\d\-/\.]+", text.strip()):
        return True
    return False


def is_sentence_like(text: str) -> bool:
    if len(text) > 18 and SENTENCE_MARKERS.search(text):
        return True
    if len(text) > 24:
        return True
    if text.count(" ") >= 4:
        return True
    return False


def is_valid_medical_term(term: str) -> bool:
    if term in ATOMIC_MEDICAL:
        return True
    if term.upper() in ABBREVIATIONS:
        return False
    if len(term) <= 14 and not is_sentence_like(term):
        for atomic in ATOMIC_MEDICAL:
            if term == atomic or (len(term) >= 3 and atomic.startswith(term)):
                return True
    return False


def split_medical_compound(term: str) -> list[str]:
    if has_date_or_code(term):
        term = DATE_CODE_RE.sub("", term).strip()
        term = re.sub(r"^[\d\s\-]+", "", term).strip()

    canonical = canonicalize(term, MEDICAL_CANONICAL)
    if is_valid_medical_term(canonical) and not is_sentence_like(canonical):
        return [canonical]

    parts: list[str] = []
    for token in re.split(r"[\s/]+", term):
        token = re.sub(r"[^\w가-힣]", "", token)
        if not token or has_date_or_code(token):
            continue
        key = normalize_key(token)
        matched = False
        for kw, std in MEDICAL_SPLIT_MAP.items():
            if key == normalize_key(kw) or kw in token:
                parts.append(std)
                matched = True
                break
        if not matched:
            c = canonicalize(token, MEDICAL_CANONICAL)
            if is_valid_medical_term(c):
                parts.append(c)
    return list(dict.fromkeys(parts))


def refine_medical_counter(raw: Counter) -> Counter:
    refined: Counter[str] = Counter()
    for term, count in raw.items():
        if has_date_or_code(term) or "개체관리번호" in term:
            continue
        if term.upper() in ABBREVIATIONS:
            continue

        canonical = canonicalize(term, MEDICAL_CANONICAL)
        if is_valid_medical_term(canonical) and not is_sentence_like(term):
            # 단독 "호흡"은 "호흡 미약"으로 통일
            if canonical == "호흡":
                canonical = "호흡 미약"
            # "마비"는 "하반신 마비"와 중복 시 후者 우선 (빈도 합산)
            if canonical == "마비":
                canonical = "하반신 마비"
            refined[canonical] += count
            continue

        if is_sentence_like(term):
            for part in split_medical_compound(term):
                refined[part] += count
            continue

        split = split_medical_compound(term)
        if split:
            for part in split:
                refined[part] += count
        elif is_valid_medical_term(canonical):
            refined[canonical] += count
    return refined


def refine_shelter_counter(raw: Counter) -> Counter:
    refined: Counter[str] = Counter()
    for term, count in raw.items():
        if has_date_or_code(term) or "개체관리번호" in term:
            continue
        if term.upper() in ABBREVIATIONS or term.strip() in ABBREVIATIONS:
            continue
        if is_sentence_like(term):
            continue
        if len(term) > 10:
            continue
        if re.match(r"^\d", term.strip()):
            continue
        canonical = canonicalize(term, SHELTER_CANONICAL)
        if has_date_or_code(canonical):
            continue
        if canonical in VAGUE_SHELTER_TERMS:
            continue
        if SENTENCE_MARKERS.search(canonical):
            continue
        refined[canonical] += count
    return refined


def refine_abbreviation_counter(
    medical_raw: Counter,
    shelter_raw: Counter,
) -> Counter:
    abbr: Counter[str] = Counter()
    for counter in (medical_raw, shelter_raw):
        for term, count in counter.items():
            stripped = term.strip()
            upper = stripped.upper()
            if upper in ABBREVIATIONS:
                abbr[upper] += count
            elif stripped in ABBREVIATIONS:
                abbr[stripped] += count
    for seed in ("TNR", "DHPPL", "FVRCP"):
        abbr.setdefault(seed, 1)
    return abbr


def top_n(counter: Counter, n: int = 35) -> list[str]:
    return [term for term, _ in counter.most_common(n)]


def top_n_with_seeds(counter: Counter, seeds: list[str], n: int = 35) -> list[str]:
    """시드 용어 우선, 이후 빈도순으로 채움."""
    result: list[str] = []
    for seed in seeds:
        if seed in counter and seed not in result:
            result.append(seed)
    for term, _ in counter.most_common():
        if term not in result:
            result.append(term)
        if len(result) >= n:
            break
    return result[:n]
