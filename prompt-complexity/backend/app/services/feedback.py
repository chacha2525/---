from __future__ import annotations

import re

from app.models.schemas import FeedbackItem
from app.services.features import (
    OUTPUT_BOOSTERS,
    PromptFeatures,
    REDUNDANCY_THRESHOLD,
    TASK_SCORE_THRESHOLD,
)


def generate_feedback(
    prompt: str,
    features: PromptFeatures,
    expected_output_tokens: int,
) -> tuple[list[FeedbackItem], str | None]:
    items: list[FeedbackItem] = []
    text = prompt.strip()
    lower = text.lower()

    if features.semantic_redundancy >= REDUNDANCY_THRESHOLD:
        savings = int(expected_output_tokens * 0.12)
        items.append(
            FeedbackItem(
                severity="warning",
                message="비슷한 말을 여러 번 반복하고 있어요.",
                suggestion="아래 개선 문장처럼 핵심만 남겨 보세요.",
                estimated_token_savings=savings,
            )
        )
    elif features.redundancy_ratio >= REDUNDANCY_THRESHOLD:
        savings = int(expected_output_tokens * 0.1)
        items.append(
            FeedbackItem(
                severity="warning",
                message="같은 단어를 자주 반복하고 있어요.",
                suggestion="아래 개선 문장처럼 핵심만 남겨 보세요.",
                estimated_token_savings=savings,
            )
        )

    if features.output_booster_count >= 2:
        savings = int(expected_output_tokens * 0.25)
        items.append(
            FeedbackItem(
                severity="warning",
                message="'자세히', '단계별', '전체'처럼 길게 답해 달라는 표현이 많아요.",
                suggestion="아래처럼 원하는 분량을 숫자로 적어 보세요.",
                estimated_token_savings=savings,
            )
        )

    if (
        features.task_explain >= TASK_SCORE_THRESHOLD
        and features.task_compare >= TASK_SCORE_THRESHOLD
    ) or (_has_compare_intent(text, features) and any(
        k in text for k in ("설명", "알려", "가르쳐")
    )):
        savings = int(expected_output_tokens * 0.35)
        items.append(
            FeedbackItem(
                severity="info",
                message="설명과 비교를 동시에 요청하고 있어요.",
                suggestion="아래 개선 문장처럼 비교에 집중해 보세요.",
                estimated_token_savings=savings,
            )
        )

    if features.task_diversity >= 0.65:
        savings = int(expected_output_tokens * 0.2)
        items.append(
            FeedbackItem(
                severity="info",
                message="한 번에 여러 가지를 부탁하고 있어요.",
                suggestion="아래처럼 요청을 하나로 정리해 보세요.",
                estimated_token_savings=savings,
            )
        )

    if features.char_len > 1200:
        savings = int(expected_output_tokens * 0.18)
        items.append(
            FeedbackItem(
                severity="warning",
                message="질문이 꽤 깁니다.",
                suggestion="아래 개선 문장처럼 짧게 줄여 보세요.",
                estimated_token_savings=savings,
            )
        )

    if features.has_attachment_mention and "요약" not in lower:
        items.append(
            FeedbackItem(
                severity="info",
                message="파일이나 논문 분석을 요청하면 답변이 길어지기 쉬워요.",
                suggestion="아래처럼 요약부터 요청해 보세요.",
                estimated_token_savings=int(expected_output_tokens * 0.3),
            )
        )

    if features.task_code >= TASK_SCORE_THRESHOLD and features.output_booster_count >= 1:
        items.append(
            FeedbackItem(
                severity="info",
                message="코드 작성과 자세한 설명을 함께 요청하고 있어요.",
                suggestion="아래처럼 코드 범위를 줄여 보세요.",
                estimated_token_savings=int(expected_output_tokens * 0.2),
            )
        )

    if features.semantic_complexity() > 60:
        items.append(
            FeedbackItem(
                severity="info",
                message="요청이 전체적으로 복잡해 보여요.",
                suggestion="아래 개선 문장을 참고해 보세요.",
                estimated_token_savings=int(expected_output_tokens * 0.15),
            )
        )

    if not items:
        items.append(
            FeedbackItem(
                severity="success",
                message="질문이 비교적 깔끔하게 정리되어 있어요.",
                suggestion="아래 문장을 그대로 써도 좋고, 답변 형식만 더 적어 주면 더 좋아요.",
            )
        )

    optimized = rewrite_prompt(text, features)
    return items, optimized


def rewrite_prompt(text: str, f: PromptFeatures) -> str:
    body = text.strip()
    if not body:
        return body

    if f.semantic_redundancy >= REDUNDANCY_THRESHOLD or f.redundancy_ratio >= REDUNDANCY_THRESHOLD:
        body = _dedupe_sentences(body)

    compare_intent = _has_compare_intent(body, f)
    explain_intent = f.task_explain >= TASK_SCORE_THRESHOLD or any(
        k in body for k in ("설명", "알려", "가르쳐")
    )

    if compare_intent and explain_intent:
        body = _focus_compare(body)
        return _append_instruction(body, "핵심 차이 5가지만 각 1문장으로, 표 형식으로 비교해 줘.")

    if f.output_booster_count >= 1:
        body = _strip_boosters(body)
        body = _trim_trailing_requests(body)

    if f.char_len > 1200:
        parts = _split_sentences(body)
        body = " ".join(parts[:2]).strip()

    scores = f._task_scores_dict()
    primary = max(scores, key=lambda k: scores[k])
    instruction = _instruction_for(features=f, primary=primary, body=body)

    if instruction.lower() in body.lower():
        return body

    return _append_instruction(body, instruction)


def _has_compare_intent(text: str, f: PromptFeatures) -> bool:
    lower = text.lower()
    return f.task_compare >= TASK_SCORE_THRESHOLD or any(
        k in lower for k in ("비교", "차이", "대조", "vs", "versus")
    )


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?。])\s+|[\n\r]+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def _dedupe_sentences(text: str) -> str:
    seen: set[str] = set()
    kept: list[str] = []
    for sentence in _split_sentences(text):
        key = re.sub(r"\s+", " ", sentence.lower())
        if key not in seen:
            seen.add(key)
            kept.append(sentence)
    if not kept:
        return text.strip()
    if len(kept) == 1:
        return kept[0]
    return " ".join(kept)


def _strip_boosters(text: str) -> str:
    result = text
    for booster in OUTPUT_BOOSTERS:
        result = re.sub(re.escape(booster), "", result, flags=re.IGNORECASE)
    result = re.sub(r"\s+", " ", result)
    result = re.sub(r"\s*([,，])\s*", r"\1 ", result)
    result = re.sub(r"[,，]\s*([.!?。])", r"\1", result)
    return result.strip(" ,.")


def _focus_compare(text: str) -> str:
    body = _dedupe_sentences(text)
    body = re.sub(r"[.。]?\s*차이점을.*$", "", body, flags=re.IGNORECASE)
    body = re.sub(r"[.。]?\s*자세히.*$", "", body, flags=re.IGNORECASE)
    body = re.sub(r"[.。]?\s*상세히.*$", "", body, flags=re.IGNORECASE)
    return body.strip(" .")


def _trim_trailing_requests(text: str) -> str:
    body = text
    body = re.sub(r"[.。]?\s*전체\s*코드.*$", "", body, flags=re.IGNORECASE)
    body = re.sub(r"[.。]?\s*코드를\s*작성.*$", "", body, flags=re.IGNORECASE)
    body = re.sub(r"[.。]?\s*step by step.*$", "", body, flags=re.IGNORECASE)
    return body.strip(" .")


def _instruction_for(features: PromptFeatures, primary: str, body: str) -> str:
    lower = body.lower()
    scores = features._task_scores_dict()
    ranked = sorted(scores.items(), key=lambda item: item[1], reverse=True)
    top_task, top_score = ranked[0]
    second_score = ranked[1][1] if len(ranked) > 1 else 0.0
    clear_primary = top_score >= TASK_SCORE_THRESHOLD and (top_score - second_score) >= 0.1

    if features.has_attachment_mention and "요약" not in lower:
        return "먼저 3단락으로 요약해 주고, 필요하면 한계 2가지만 짧게 적어 줘."

    instructions = {
        "compare": "핵심 차이 5가지만 각 1문장으로, 표 형식으로 비교해 줘.",
        "explain": "핵심 개념 3가지와 예시 1개를 포함해, 총 200자 이내로 설명해 줘.",
        "code": "핵심 기능만 구현한 코드를 작성하고, 설명은 3문장 이내로 해 줘.",
        "analyze": "3단락으로 요약한 뒤, 한계 2가지만 짧게 적어 줘.",
        "summarize": "5문장 이내로 요약해 줘.",
        "create": "핵심 결과물만 만들고, 설명은 짧게 해 줘.",
    }

    if clear_primary and top_task in instructions:
        return instructions[top_task]

    if any(k in lower for k in ("코드", "프로그램", "구현", "python", "파이썬", "함수")):
        return instructions["code"]

    if _has_compare_intent(body, features):
        return instructions["compare"]

    if any(k in lower for k in ("설명", "알려", "가르쳐", "개념")):
        return instructions["explain"]

    if any(k in lower for k in ("분석", "비판", "검토", "논문")):
        return instructions["analyze"]

    if any(k in lower for k in ("요약", "정리")):
        return instructions["summarize"]

    if any(k in lower for k in ("만들", "작성", "생성", "디자인")):
        return instructions["create"]

    if features.output_booster_count >= 2:
        return "5문장 이내로 답해 줘."

    if features.task_diversity >= 0.78:
        return "가장 중요한 요청 하나만 골라 간결하게 답해 줘."

    if top_task in instructions and top_score >= 0.35:
        return instructions[top_task]

    return "핵심만 간결하게 정리해 줘."


def _append_instruction(body: str, instruction: str) -> str:
    body = re.sub(r"\.+$", "", body.strip())
    if not body:
        return instruction
    return f"{body}. {instruction}"
