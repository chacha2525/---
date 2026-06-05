from app.models.schemas import FeedbackItem
from app.services.features import PromptFeatures, REDUNDANCY_THRESHOLD


def generate_feedback(
    prompt: str,
    features: PromptFeatures,
    expected_output_tokens: int,
) -> tuple[list[FeedbackItem], str | None]:
    items: list[FeedbackItem] = []
    text = prompt.strip()
    lower = text.lower()

    if features.redundancy_ratio >= REDUNDANCY_THRESHOLD:
        savings = int(expected_output_tokens * 0.12)
        items.append(
            FeedbackItem(
                severity="warning",
                message="중복 표현이 많습니다. 같은 지시를 반복하면 입력·출력 토큰이 늘어납니다.",
                suggestion="핵심 요구사항 한 줄 + 출력 형식만 남기세요.",
                estimated_token_savings=savings,
            )
        )

    if features.output_booster_count >= 2:
        savings = int(expected_output_tokens * 0.25)
        items.append(
            FeedbackItem(
                severity="warning",
                message="출력 길이를 늘리는 표현(자세히, 단계별, 전체 등)이 여러 개 있습니다.",
                suggestion="원하는 분량을 숫자로 지정하세요. 예: '5문장 이내로 요약'.",
                estimated_token_savings=savings,
            )
        )

    if features.task_explain and features.task_compare:
        savings = int(expected_output_tokens * 0.35)
        items.append(
            FeedbackItem(
                severity="info",
                message="설명 요청과 비교 요청이 동시에 포함되어 있습니다.",
                suggestion="'핵심 차이 5가지만 표로 비교'처럼 출력 범위를 제한하세요.",
                estimated_token_savings=savings,
            )
        )

    if features.char_len > 1200:
        savings = int(expected_output_tokens * 0.18)
        items.append(
            FeedbackItem(
                severity="warning",
                message="프롬프트가 불필요하게 깁니다.",
                suggestion="배경은 2~3문장으로 줄이고, 할 일만 bullet으로 적으세요.",
                estimated_token_savings=savings,
            )
        )

    if features.has_attachment_mention and "요약" not in lower:
        items.append(
            FeedbackItem(
                severity="info",
                message="첨부·논문 분석은 장문 응답을 유도합니다.",
                suggestion="먼저 '3단락 요약'을 요청한 뒤 필요 시 비판을 추가하세요.",
                estimated_token_savings=int(expected_output_tokens * 0.3),
            )
        )

    if features.task_code and features.output_booster_count >= 1:
        items.append(
            FeedbackItem(
                severity="info",
                message="코드 생성 + 상세 설명 조합은 연산·출력 토큰을 크게 늘립니다.",
                suggestion="'핵심 함수만 작성, 주석 최소'로 범위를 제한하세요.",
                estimated_token_savings=int(expected_output_tokens * 0.2),
            )
        )

    if features.semantic_complexity() > 60:
        items.append(
            FeedbackItem(
                severity="info",
                message="의미·구조 복잡도가 높습니다. 여러 태스크가 겹쳐 있을 수 있습니다.",
                suggestion="하나의 명확한 태스크로 분리하면 연산 부담이 줄어듭니다.",
                estimated_token_savings=int(expected_output_tokens * 0.15),
            )
        )

    if not items:
        items.append(
            FeedbackItem(
                severity="success",
                message="프롬프트 구조가 비교적 효율적입니다.",
                suggestion="출력 형식(길이·목록 개수)을 명시하면 예측 정확도가 더 좋아집니다.",
            )
        )

    hint = _build_optimized_hint(text, features)
    return items, hint


def _build_optimized_hint(text: str, f: PromptFeatures) -> str | None:
    parts = ["다음 형식으로 요청을 압축해 보세요:", ""]
    if f.task_compare:
        parts.append("• 비교 대상: [A] vs [B]")
        parts.append("• 출력: 핵심 차이 5가지, 각 1문장, 표 형식")
    elif f.task_explain:
        parts.append("• 주제: [한 줄]")
        parts.append("• 출력: 핵심 개념 3개 + 예시 1개, 총 200자 이내")
    elif f.task_code:
        parts.append("• 목표: [기능 한 줄]")
        parts.append("• 출력: 핵심 코드만, 설명 3문장 이내")
    elif f.task_analyze:
        parts.append("• 대상: [문서/논문]")
        parts.append("• 출력: 요약 3단락 → 한계 2가지")
    else:
        parts.append("• 목표: [한 줄]")
        parts.append("• 출력 형식·길이: [예: bullet 5개]")

    if f.output_booster_count:
        parts.append("• '자세히' 대신 구체 개수·분량을 숫자로 지정")

    return "\n".join(parts)
