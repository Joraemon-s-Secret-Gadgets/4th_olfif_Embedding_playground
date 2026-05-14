"""
image_to_fragrance_mapper.py
----------------------------
이미지 시각 키워드를 향수 도메인 키워드로 변환한다.

역할:
1. 이미지 키워드 colors / objects / scene / mood / raw_keywords를 수집
2. 시각 키워드를 향수 family / sub / component / descriptor로 점수화
3. 패션/봄/오후/여성적 이미지에서는 Fresh/Floral 쪽을 보정
4. black 단독으로 Leather/Oud/Incense가 과하게 올라가지 않도록 보정
5. 최종 query_text를 생성해 RAG 검색 질의로 사용

중요:
- query_text는 RAG 검색용이며 prefix를 붙인다.
  예: visual_color:green / fragrance_sub:Green
- readable_query_text는 사람이 보기 좋은 디버깅용이다.
- query_sections는 나중에 가중치 조정/로그 분석용으로 사용한다.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from typing import Any

from .aliases import normalize_note_keyword, to_korean_note
from .rules import VISUAL_TO_FRAGRANCE_RULES, KOREAN_VISUAL_TRIGGERS


def _collect_source_keywords(image_keywords: dict[str, Any]) -> list[str]:
    source: list[str] = []

    for key in ["colors", "objects", "scene", "mood", "season", "time", "raw_keywords"]:
        values = image_keywords.get(key, [])

        if isinstance(values, list):
            source.extend([str(v).strip().lower() for v in values if str(v).strip()])
        elif isinstance(values, str) and values.strip():
            source.append(values.strip().lower())

    summary = str(image_keywords.get("visual_summary", "")).strip().lower()
    if summary:
        source.append(summary)

    return source


def _detect_triggers(source_keywords: list[str]) -> list[str]:
    joined = " ".join(source_keywords).lower()
    detected: list[str] = []

    for trigger in VISUAL_TO_FRAGRANCE_RULES:
        if trigger in joined:
            detected.append(trigger)

    for ko_trigger, en_trigger in KOREAN_VISUAL_TRIGGERS.items():
        if ko_trigger in joined:
            detected.append(en_trigger)

    return detected


def _add_scores(
    target: defaultdict[str, float],
    score_map: dict[str, float],
    multiplier: float = 1.0,
    normalize_component: bool = False,
) -> None:
    for key, score in score_map.items():
        normalized_key = normalize_note_keyword(key) if normalize_component else key
        if not normalized_key:
            continue
        target[normalized_key] += score * multiplier


def _subtract_score(
    target: defaultdict[str, float],
    key: str,
    amount: float,
    normalize_component: bool = False,
) -> None:
    normalized_key = normalize_note_keyword(key) if normalize_component else key
    if not normalized_key:
        return
    target[normalized_key] = max(0.0, target.get(normalized_key, 0.0) - amount)


def _build_component_ko_scores(component_scores: dict[str, float]) -> dict[str, float]:
    result: dict[str, float] = {}

    for component, score in component_scores.items():
        kor = to_korean_note(component)
        result[kor] = result.get(kor, 0.0) + score

    return result


def _rank_scores(
    score_dict: dict[str, float],
    top_n: int | None = None,
) -> list[dict[str, float | str]]:
    ranked = sorted(score_dict.items(), key=lambda x: x[1], reverse=True)

    if top_n:
        ranked = ranked[:top_n]

    return [
        {
            "name": name,
            "score": round(score, 3),
        }
        for name, score in ranked
        if score > 0
    ]


def _names_only(ranked_items: list[dict[str, float | str]]) -> list[str]:
    return [str(item["name"]) for item in ranked_items]


def _terms_for_query(
    ranked_items: list[dict[str, float | str]],
) -> list[str]:
    """
    query_text에는 각 키워드를 한 번씩만 넣는다.
    점수 정보는 scores 필드에 따로 보관한다.
    """
    return [
        str(item["name"]).strip()
        for item in ranked_items
        if str(item.get("name", "")).strip()
    ]


def _dedupe_preserve_order(items: list[str]) -> list[str]:
    seen = set()
    result = []

    for item in items:
        cleaned = str(item).strip()
        if not cleaned:
            continue

        if cleaned in seen:
            continue

        seen.add(cleaned)
        result.append(cleaned)

    return result


def _dedupe_query_parts(parts: list[str]) -> list[str]:
    """
    query_text 내부 중복 제거.

    prefix가 붙어 있기 때문에:
    - visual_color:green
    - fragrance_sub:Green

    위 둘은 서로 다른 의미로 유지된다.
    """

    seen = set()
    deduped = []

    for part in parts:
        cleaned = str(part).strip()
        if not cleaned:
            continue

        key = cleaned.lower()
        if key in seen:
            continue

        seen.add(key)
        deduped.append(cleaned)

    return deduped


def _add_prefixed_terms(
    parts: list[str],
    prefix: str,
    values: list[str] | str | None,
) -> None:
    if values is None:
        return

    if isinstance(values, str):
        values = [values]

    if not isinstance(values, list):
        return

    for value in values:
        cleaned = str(value).strip()
        if cleaned:
            parts.append(f"{prefix}:{cleaned}")


def _has_any(source_keywords: list[str], candidates: list[str]) -> bool:
    joined = " ".join(source_keywords).lower()
    return any(candidate.lower() in joined for candidate in candidates)


def _apply_context_adjustments(
    source_keywords: list[str],
    matched_triggers: list[str],
    family_scores: defaultdict[str, float],
    sub_scores: defaultdict[str, float],
    component_scores: defaultdict[str, float],
    descriptor_scores: defaultdict[str, float],
) -> None:
    """
    단순 trigger 매핑 이후, 이미지 전체 문맥에 따라 점수를 보정한다.

    핵심:
    - black 단독은 무거운 향으로 과도하게 해석하지 않는다.
    - black + dark/night/bar/leather 조합이면 그때 Dry Woods / Leather / Incense를 강화한다.
    - fashion/feminine/elegant/spring/afternoon 문맥이면 Fresh/Floral을 강화하고 무거운 노트를 낮춘다.
    """

    fashion_context = _has_any(
        source_keywords,
        [
            "fashion",
            "style",
            "feminine",
            "elegant",
            "contemporary",
            "dress",
            "handbag",
            "necklace",
            "spring",
            "afternoon",
            "modern",
            "패션",
            "여성",
            "우아",
            "드레스",
            "봄",
            "오후",
        ],
    )

    dark_context = _has_any(
        source_keywords,
        [
            "dark",
            "night",
            "bar",
            "leather",
            "black leather",
            "smoke",
            "candle",
            "어두",
            "밤",
            "가죽",
            "술집",
            "스모키",
        ],
    )

    if "black" in matched_triggers and not dark_context:
        _subtract_score(component_scores, "Leather", 0.6, normalize_component=True)
        _subtract_score(component_scores, "Incense", 0.5, normalize_component=True)
        _subtract_score(component_scores, "Oud", 0.5, normalize_component=True)
        _subtract_score(sub_scores, "Dry Woods", 0.5)
        _subtract_score(descriptor_scores, "스모키한", 0.5)
        _subtract_score(descriptor_scores, "묵직한", 0.4)

        descriptor_scores["세련된"] += 0.8
        descriptor_scores["차분한"] += 0.4
        component_scores[normalize_note_keyword("Musk")] += 0.5

    if "black" in matched_triggers and dark_context:
        family_scores["WOODY"] += 0.8
        family_scores["AMBERY"] += 0.6
        sub_scores["Dry Woods"] += 0.9
        component_scores[normalize_note_keyword("Leather")] += 1.0
        component_scores[normalize_note_keyword("Incense")] += 0.8
        component_scores[normalize_note_keyword("Oud")] += 0.8
        descriptor_scores["스모키한"] += 0.9
        descriptor_scores["묵직한"] += 0.8
        descriptor_scores["깊은"] += 0.8

    if fashion_context:
        family_scores["FRESH"] += 1.2
        family_scores["FLORAL"] += 1.3

        sub_scores["Soft Floral"] += 1.0
        sub_scores["Floral"] += 0.8
        sub_scores["Green"] += 0.7
        sub_scores["Citrus"] += 0.5

        component_scores[normalize_note_keyword("Musk")] += 1.0
        component_scores[normalize_note_keyword("Iris")] += 0.9
        component_scores[normalize_note_keyword("Peony")] += 0.9
        component_scores[normalize_note_keyword("Absolute Rose")] += 0.8
        component_scores[normalize_note_keyword("Bergamot")] += 0.7
        component_scores[normalize_note_keyword("Green Note")] += 0.6

        descriptor_scores["우아한"] += 1.2
        descriptor_scores["세련된"] += 1.1
        descriptor_scores["부드러운"] += 0.9
        descriptor_scores["밝은"] += 0.8
        descriptor_scores["상쾌한"] += 0.7

        if not dark_context:
            _subtract_score(component_scores, "Leather", 0.5, normalize_component=True)
            _subtract_score(component_scores, "Incense", 0.5, normalize_component=True)
            _subtract_score(component_scores, "Oud", 0.5, normalize_component=True)
            _subtract_score(sub_scores, "Dry Woods", 0.5)
            _subtract_score(descriptor_scores, "스모키한", 0.5)
            _subtract_score(descriptor_scores, "묵직한", 0.4)


def _build_query_sections(
    image_keywords: dict[str, Any],
    fragrance_keywords: dict[str, Any],
) -> dict[str, list[str] | str]:
    scores = fragrance_keywords.get("scores", {})

    visual_summary = image_keywords.get("visual_summary", "")
    if not isinstance(visual_summary, str):
        visual_summary = str(visual_summary)

    query_sections: dict[str, list[str] | str] = {
        "visual_summary": visual_summary.strip(),
        "visual_colors": _dedupe_preserve_order(
            [str(v).strip() for v in image_keywords.get("colors", []) if str(v).strip()]
        ),
        "visual_objects": _dedupe_preserve_order(
            [str(v).strip() for v in image_keywords.get("objects", []) if str(v).strip()]
        ),
        "visual_scene": _dedupe_preserve_order(
            [str(v).strip() for v in image_keywords.get("scene", []) if str(v).strip()]
        ),
        "visual_mood": _dedupe_preserve_order(
            [str(v).strip() for v in image_keywords.get("mood", []) if str(v).strip()]
        ),
        "visual_season": _dedupe_preserve_order(
            [str(v).strip() for v in image_keywords.get("season", []) if str(v).strip()]
        ),
        "visual_time": _dedupe_preserve_order(
            [str(v).strip() for v in image_keywords.get("time", []) if str(v).strip()]
        ),
        "visual_raw_keywords": _dedupe_preserve_order(
            [str(v).strip() for v in image_keywords.get("raw_keywords", []) if str(v).strip()]
        ),

        "fragrance_families": _terms_for_query(scores.get("families", [])),
        "fragrance_subs": _terms_for_query(scores.get("subs", [])),
        "fragrance_components": _terms_for_query(scores.get("components", [])),
        "fragrance_components_ko": _terms_for_query(scores.get("components_ko", [])),
        "fragrance_descriptors": _terms_for_query(scores.get("descriptors", [])),
    }

    return query_sections


def build_image_query_text(
    image_keywords: dict[str, Any],
    fragrance_keywords: dict[str, Any],
) -> str:
    """
    RAG 검색에 사용할 query_text를 생성한다.

    핵심:
    - visual_color:green
    - fragrance_sub:Green

    같은 단어라도 의미 영역이 다르면 둘 다 유지한다.
    """

    sections = _build_query_sections(image_keywords, fragrance_keywords)
    parts: list[str] = []

    visual_summary = sections.get("visual_summary", "")
    if isinstance(visual_summary, str) and visual_summary.strip():
        parts.append(f"visual_summary:{visual_summary.strip()}")

    _add_prefixed_terms(parts, "visual_color", sections.get("visual_colors", []))
    _add_prefixed_terms(parts, "visual_object", sections.get("visual_objects", []))
    _add_prefixed_terms(parts, "visual_scene", sections.get("visual_scene", []))
    _add_prefixed_terms(parts, "visual_mood", sections.get("visual_mood", []))
    _add_prefixed_terms(parts, "visual_season", sections.get("visual_season", []))
    _add_prefixed_terms(parts, "visual_time", sections.get("visual_time", []))
    _add_prefixed_terms(parts, "visual_keyword", sections.get("visual_raw_keywords", []))

    _add_prefixed_terms(parts, "fragrance_family", sections.get("fragrance_families", []))
    _add_prefixed_terms(parts, "fragrance_sub", sections.get("fragrance_subs", []))
    _add_prefixed_terms(parts, "fragrance_note", sections.get("fragrance_components", []))
    _add_prefixed_terms(parts, "fragrance_note_ko", sections.get("fragrance_components_ko", []))
    _add_prefixed_terms(parts, "fragrance_descriptor", sections.get("fragrance_descriptors", []))

    return " ".join(_dedupe_query_parts(parts))


def _build_readable_query_text(
    image_keywords: dict[str, Any],
    fragrance_keywords: dict[str, Any],
) -> str:
    """
    사람이 읽기 좋은 확인용 query_text.

    RAG 검색에는 prefix가 붙은 query_text를 쓰고,
    화면 표시나 디버깅에는 readable_query_text를 쓰면 된다.
    """

    sections = _build_query_sections(image_keywords, fragrance_keywords)
    parts: list[str] = []

    visual_summary = sections.get("visual_summary", "")
    if isinstance(visual_summary, str) and visual_summary.strip():
        parts.append(visual_summary.strip())

    for key in [
        "visual_colors",
        "visual_objects",
        "visual_scene",
        "visual_mood",
        "visual_season",
        "visual_time",
        "visual_raw_keywords",
        "fragrance_families",
        "fragrance_subs",
        "fragrance_components",
        "fragrance_components_ko",
        "fragrance_descriptors",
    ]:
        values = sections.get(key, [])
        if isinstance(values, list):
            parts.extend(values)

    return " ".join(_dedupe_query_parts(parts))


def map_image_to_fragrance_keywords(image_keywords: dict[str, Any]) -> dict[str, Any]:
    source_keywords = _collect_source_keywords(image_keywords)
    matched_triggers = _detect_triggers(source_keywords)

    family_scores: defaultdict[str, float] = defaultdict(float)
    sub_scores: defaultdict[str, float] = defaultdict(float)
    component_scores: defaultdict[str, float] = defaultdict(float)
    descriptor_scores: defaultdict[str, float] = defaultdict(float)

    trigger_counter = Counter(matched_triggers)

    for trigger, count in trigger_counter.items():
        mapping = VISUAL_TO_FRAGRANCE_RULES.get(trigger)
        if not mapping:
            continue

        multiplier = min(1.0 + (count - 1) * 0.25, 1.5)

        _add_scores(family_scores, mapping.get("families", {}), multiplier)
        _add_scores(sub_scores, mapping.get("subs", {}), multiplier)
        _add_scores(
            component_scores,
            mapping.get("components", {}),
            multiplier,
            normalize_component=True,
        )
        _add_scores(descriptor_scores, mapping.get("descriptors", {}), multiplier)

    _apply_context_adjustments(
        source_keywords=source_keywords,
        matched_triggers=matched_triggers,
        family_scores=family_scores,
        sub_scores=sub_scores,
        component_scores=component_scores,
        descriptor_scores=descriptor_scores,
    )

    component_ko_scores = _build_component_ko_scores(component_scores)

    ranked_families = _rank_scores(family_scores, top_n=3)
    ranked_subs = _rank_scores(sub_scores, top_n=6)
    ranked_components = _rank_scores(component_scores, top_n=10)
    ranked_components_ko = _rank_scores(component_ko_scores, top_n=10)
    ranked_descriptors = _rank_scores(descriptor_scores, top_n=10)

    result: dict[str, Any] = {
        "matched_triggers": _dedupe_preserve_order(matched_triggers),

        "scores": {
            "families": ranked_families,
            "subs": ranked_subs,
            "components": ranked_components,
            "components_ko": ranked_components_ko,
            "descriptors": ranked_descriptors,
        },

        "fragrance_families": _names_only(ranked_families),
        "fragrance_subs": _names_only(ranked_subs),
        "components": _names_only(ranked_components),
        "components_ko": _names_only(ranked_components_ko),
        "descriptors": _names_only(ranked_descriptors),
    }

    result["query_sections"] = _build_query_sections(image_keywords, result)
    result["query_text"] = build_image_query_text(image_keywords, result)
    result["readable_query_text"] = _build_readable_query_text(image_keywords, result)

    return result


if __name__ == "__main__":
    import json

    sample = {
        "visual_summary": "청록색과 검은색 체크무늬 드레스를 입은 여성이 실내에서 포즈를 취하고 있습니다.",
        "colors": ["black", "green", "blue", "pink", "red"],
        "objects": ["handbag", "dress", "necklace"],
        "scene": ["indoor"],
        "mood": ["soft", "romantic"],
        "season": ["spring"],
        "time": ["afternoon"],
        "raw_keywords": ["체크무늬", "드레스", "여성", "실내", "포즈", "손가방", "목걸이"],
    }

    result = map_image_to_fragrance_keywords(sample)
    print(json.dumps(result, ensure_ascii=False, indent=2))