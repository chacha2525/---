"""관측 가능한 프롬프트 feature — API 수집 없이 딥러닝 입력으로 사용."""

from __future__ import annotations

import math
import re
import zlib
from dataclasses import dataclass

import numpy as np
import tiktoken

TASK_PATTERNS: dict[str, list[str]] = {
    "explain": ["설명", "알려", "가르쳐", "개념", "explain", "describe"],
    "compare": ["비교", "차이", "대조", "compare", "versus", "vs"],
    "code": ["코드", "프로그램", "구현", "python", "javascript", "함수"],
    "analyze": ["분석", "비판", "검토", "리뷰", "analyze", "critique"],
    "summarize": ["요약", "정리", "summarize", "brief"],
    "create": ["만들", "작성", "생성", "디자인", "create", "build"],
}

OUTPUT_BOOSTERS = [
    "자세히", "상세히", "step by step", "단계별", "전체", "모든",
    "표로", "json", "예시", "코드 포함",
]

REDUNDANCY_THRESHOLD = 0.35

FEATURE_DIM = 19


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
    task_explain: int
    task_compare: int
    task_code: int
    task_analyze: int
    task_summarize: int
    task_create: int
    output_booster_count: int
    redundancy_ratio: float
    avg_word_len: float
    korean_ratio: float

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
        ]

    def semantic_complexity(self) -> float:
        """의미·구조 복잡도 (0~100) — 딥러닝 해석용."""
        return float(
            min(
                100,
                self.task_explain * 12
                + self.task_compare * 18
                + self.task_code * 25
                + self.task_analyze * 20
                + self.task_create * 15
                + self.output_booster_count * 8
                + self.char_entropy * 4
                + self.redundancy_ratio * 30,
            )
        )

    def complexity_breakdown(self) -> list[tuple[str, float]]:
        return [
            ("설명 요청", self.task_explain * 100),
            ("비교 요청", self.task_compare * 100),
            ("코드 요청", self.task_code * 100),
            ("분석 요청", self.task_analyze * 100),
            ("정보 밀도", min(100, self.char_entropy * 15)),
            ("출력 확장", min(100, self.output_booster_count * 25)),
            ("중복 표현", min(100, self.redundancy_ratio * 100)),
        ]

    def to_insights(self) -> list[tuple[str, float | str | bool, str]]:
        return [
            ("입력 토큰 (tiktoken)", self.input_tokens, "프롬프트 토큰 수 (관측값)"),
            ("문자 엔트로피", round(self.char_entropy, 3), "정보 밀도·다양성 (Shannon)"),
            ("압축률", round(self.compression_ratio, 3), "낮을수록 반복·구조적 패턴"),
            ("중복 표현률", round(self.redundancy_ratio, 3), "높을수록 토큰 낭비 가능"),
            ("의미 복잡도", round(self.semantic_complexity(), 1), "태스크·정보량 종합 지표"),
            ("출력 확장 키워드", self.output_booster_count, "상세·단계별 등 장문 유도"),
            ("코드 블록 포함", self.has_code_block, "구현·디버깅 부하 증가"),
            ("첨부/문서 언급", self.has_attachment_mention, "분석·장문 응답 유도"),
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


def _count_task_flags(text_lower: str, keywords: list[str]) -> int:
    return int(any(k in text_lower for k in keywords))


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
        task_explain=_count_task_flags(text_lower, TASK_PATTERNS["explain"]),
        task_compare=_count_task_flags(text_lower, TASK_PATTERNS["compare"]),
        task_code=_count_task_flags(text_lower, TASK_PATTERNS["code"]),
        task_analyze=_count_task_flags(text_lower, TASK_PATTERNS["analyze"]),
        task_summarize=_count_task_flags(text_lower, TASK_PATTERNS["summarize"]),
        task_create=_count_task_flags(text_lower, TASK_PATTERNS["create"]),
        output_booster_count=booster_count,
        redundancy_ratio=_redundancy_ratio(text),
        avg_word_len=(sum(len(w) for w in words) / len(words)) if words else 0.0,
        korean_ratio=_korean_ratio(text),
    )
