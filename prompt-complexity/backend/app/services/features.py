"""관측 가능한 프롬프트 feature + SBERT 의도 벡터 — 딥러닝 입력."""

from __future__ import annotations

import math
import re
import zlib
from dataclasses import dataclass

import numpy as np
import tiktoken

from app.services.embedding_service import TASK_KEYWORDS, get_embedding_service

OUTPUT_BOOSTERS = [
    "자세히", "상세히", "step by step", "단계별", "전체", "모든",
    "표로", "json", "예시", "코드 포함",
]

REDUNDANCY_THRESHOLD = 0.35
TASK_SCORE_THRESHOLD = 0.45

FEATURE_DIM = 22


@dataclass
class PromptFeatures:
    char_len: int
    word_count: int
    sentence_count: int
    input_tokens: int
    char_entropy: float
    compression_ratio: float
    question_marks: int
    has_code_block: bool
    has_attachment_mention: bool
    task_explain: float
    task_compare: float
    task_code: float
    task_analyze: float
    task_summarize: float
    task_create: float
    output_booster_count: int
    redundancy_ratio: float
    avg_word_len: float
    korean_ratio: float
    intent_clarity: float
    task_diversity: float
    semantic_redundancy: float
    sbert_used: bool

    def to_vector(self) -> np.ndarray:
        return np.array(
            [
                self.char_len,
                self.word_count,
                self.sentence_count,
                self.input_tokens,
                self.char_entropy,
                self.compression_ratio,
                self.question_marks,
                float(self.has_code_block),
                float(self.has_attachment_mention),
                self.task_explain,
                self.task_compare,
                self.task_code,
                self.task_analyze,
                self.task_summarize,
                self.task_create,
                self.output_booster_count,
                self.redundancy_ratio,
                self.avg_word_len,
                self.korean_ratio,
                self.intent_clarity,
                self.task_diversity,
                self.semantic_redundancy,
            ],
            dtype=np.float32,
        )

    @staticmethod
    def feature_names() -> list[str]:
        return [
            "char_len", "word_count", "sentence_count", "input_tokens",
            "char_entropy", "compression_ratio", "question_marks",
            "has_code_block", "has_attachment_mention",
            "task_explain", "task_compare", "task_code", "task_analyze",
            "task_summarize", "task_create", "output_booster_count",
            "redundancy_ratio", "avg_word_len", "korean_ratio",
            "intent_clarity", "task_diversity", "semantic_redundancy",
        ]

    def semantic_complexity(self) -> float:
        emb = get_embedding_service()
        return emb.semantic_complexity(
            self._task_scores_dict(),
            self.output_booster_count,
            self.char_entropy,
            self.semantic_redundancy,
        )

    def _task_scores_dict(self) -> dict[str, float]:
        return {
            "explain": self.task_explain,
            "compare": self.task_compare,
            "code": self.task_code,
            "analyze": self.task_analyze,
            "summarize": self.task_summarize,
            "create": self.task_create,
        }

    def complexity_breakdown(self) -> list[tuple[str, float]]:
        return [
            ("설명해 달라는 요청", self.task_explain * 100),
            ("비교해 달라는 요청", self.task_compare * 100),
            ("코드를 짜 달라는 요청", self.task_code * 100),
            ("분석해 달라는 요청", self.task_analyze * 100),
            ("요약해 달라는 요청", self.task_summarize * 100),
            ("만들어 달라는 요청", self.task_create * 100),
            ("요청이 얼마나 분명한지", self.intent_clarity * 100),
            ("여러 가지를 한꺼번에 부탁", self.task_diversity * 100),
            ("비슷한 말 반복", min(100, self.semantic_redundancy * 100)),
        ]

    def to_insights(self) -> list[tuple[str, float | str | bool, str]]:
        intent_source = "문장 뜻 분석" if self.sbert_used else "단어 기반 추정"
        return [
            ("질문 길이", self.input_tokens, "AI가 읽는 질문 분량 (토큰)"),
            ("분석 방식", intent_source, "질문의 뜻을 어떻게 파악했는지"),
            ("요청이 분명한 정도", round(self.intent_clarity, 3), "0에 가까우면 애매함, 1에 가까우면 분명함"),
            ("한꺼번에 여러 요청", round(self.task_diversity, 3), "높을수록 여러 일을 동시에 부탁한 것"),
            ("정보가 얼마나 다양한지", round(self.char_entropy, 3), "글자 종류가 다양할수록 높음"),
            ("반복되는 패턴", round(self.compression_ratio, 3), "낮을수록 비슷한 표현이 많음"),
            ("비슷한 문장 반복", round(self.semantic_redundancy, 3), "같은 말을 다시 쓴 정도"),
            ("같은 단어 반복", round(self.redundancy_ratio, 3), "똑같은 단어를 여러 번 쓴 정도"),
            ("요청 복잡도", round(self.semantic_complexity(), 1), "전체적으로 얼마나 복잡한 요청인지"),
            ("길게 답해 달라는 표현", self.output_booster_count, "'자세히', '단계별' 같은 표현 수"),
            ("코드가 포함됨", self.has_code_block, "코드 블록이 있으면 답변이 길어지기 쉬움"),
            ("파일·문서 언급", self.has_attachment_mention, "첨부·논문 등을 언급하면 분석이 길어짐"),
        ]


def _char_entropy(text: str) -> float:
    if not text:
        return 0.0
    counts: dict[str, int] = {}
    for ch in text:
        counts[ch] = counts.get(ch, 0) + 1
    total = len(text)
    entropy = 0.0
    for c in counts.values():
        p = c / total
        entropy -= p * math.log2(p)
    return entropy


def _compression_ratio(text: str) -> float:
    if not text:
        return 1.0
    raw = text.encode("utf-8")
    compressed = zlib.compress(raw)
    return len(compressed) / max(len(raw), 1)


def _redundancy_ratio(text: str) -> float:
    words = re.findall(r"[\w가-힣]+", text.lower())
    if len(words) < 4:
        return 0.0
    unique = len(set(words))
    return 1.0 - (unique / len(words))


def _korean_ratio(text: str) -> float:
    if not text:
        return 0.0
    hangul = len(re.findall(r"[가-힣]", text))
    return hangul / len(text)


def extract_features(prompt: str, encoding_name: str = "cl100k_base") -> PromptFeatures:
    text = prompt.strip()
    text_lower = text.lower()
    words = re.findall(r"[\w가-힣]+", text)
    sentences = re.split(r"[.!?。\n]+", text)
    sentence_count = max(1, len([s for s in sentences if s.strip()]))

    try:
        enc = tiktoken.get_encoding(encoding_name)
        input_tokens = len(enc.encode(text))
    except Exception:
        input_tokens = max(1, len(text) // 4)

    booster_count = sum(1 for b in OUTPUT_BOOSTERS if b in text_lower)

    emb = get_embedding_service()
    task_scores = emb.task_scores(text)
    semantic_red = emb.semantic_redundancy(text)

    return PromptFeatures(
        char_len=len(text),
        word_count=len(words),
        sentence_count=sentence_count,
        input_tokens=input_tokens,
        char_entropy=_char_entropy(text),
        compression_ratio=_compression_ratio(text),
        question_marks=text.count("?") + text.count("？"),
        has_code_block="```" in text,
        has_attachment_mention=any(
            k in text_lower for k in ["첨부", "파일", "pdf", "논문", "문서", "upload"]
        ),
        task_explain=task_scores["explain"],
        task_compare=task_scores["compare"],
        task_code=task_scores["code"],
        task_analyze=task_scores["analyze"],
        task_summarize=task_scores["summarize"],
        task_create=task_scores["create"],
        output_booster_count=booster_count,
        redundancy_ratio=_redundancy_ratio(text),
        avg_word_len=(sum(len(w) for w in words) / len(words)) if words else 0.0,
        korean_ratio=_korean_ratio(text),
        intent_clarity=emb.intent_clarity(task_scores),
        task_diversity=emb.task_diversity(task_scores),
        semantic_redundancy=semantic_red,
        sbert_used=emb.ready,
    )


TASK_PATTERNS = TASK_KEYWORDS
