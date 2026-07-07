"""SBERT 문장 임베딩 — 키워드 없이 프롬프트 의도를 벡터로 이해."""

from __future__ import annotations

import logging
import math
import re
from functools import lru_cache

import numpy as np

from app.core.config import settings

logger = logging.getLogger(__name__)

TASK_PROTOTYPES: dict[str, str] = {
    "explain": "이 주제의 개념과 원리를 설명해 주세요",
    "compare": "두 가지를 비교하고 차이점과 공통점을 분석해 주세요",
    "code": "프로그램 코드를 작성하고 구현해 주세요",
    "analyze": "내용을 분석하고 비판적으로 검토해 주세요",
    "summarize": "핵심 내용을 간결하게 요약해 주세요",
    "create": "새로운 것을 만들고 생성해 주세요",
}

TASK_KEYWORDS: dict[str, list[str]] = {
    "explain": ["설명", "알려", "가르쳐", "개념", "explain", "describe"],
    "compare": ["비교", "차이", "대조", "compare", "versus", "vs"],
    "code": ["코드", "프로그램", "구현", "python", "javascript", "함수"],
    "analyze": ["분석", "비판", "검토", "리뷰", "analyze", "critique"],
    "summarize": ["요약", "정리", "summarize", "brief"],
    "create": ["만들", "작성", "생성", "디자인", "create", "build"],
}

TASK_DIFFICULTY_WEIGHTS: dict[str, float] = {
    "explain": 12.0,
    "compare": 18.0,
    "code": 25.0,
    "analyze": 20.0,
    "summarize": 8.0,
    "create": 15.0,
}


def _cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom < 1e-9:
        return 0.0
    return float(np.dot(a, b) / denom)


def _keyword_task_scores(text_lower: str) -> dict[str, float]:
    return {
        task: float(any(k in text_lower for k in keywords))
        for task, keywords in TASK_KEYWORDS.items()
    }


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"[.!?。\n]+", text)
    return [p.strip() for p in parts if len(p.strip()) >= 4]


class EmbeddingService:
    def __init__(self) -> None:
        self._model = None
        self._prototype_embeddings: dict[str, np.ndarray] | None = None
        self._load_error: str | None = None

    @property
    def ready(self) -> bool:
        return self._model is not None and self._prototype_embeddings is not None

    @property
    def model_name(self) -> str:
        return settings.sbert_model_name if self.ready else "keyword-fallback"

    def _ensure_loaded(self) -> bool:
        if self.ready:
            return True
        if self._load_error is not None:
            return False
        if not settings.use_sbert:
            self._load_error = "disabled"
            return False

        try:
            from sentence_transformers import SentenceTransformer

            logger.info("Loading SBERT model: %s", settings.sbert_model_name)
            self._model = SentenceTransformer(settings.sbert_model_name)
            proto_texts = list(TASK_PROTOTYPES.values())
            proto_keys = list(TASK_PROTOTYPES.keys())
            embeddings = self._model.encode(proto_texts, normalize_embeddings=True)
            self._prototype_embeddings = {
                key: np.asarray(vec, dtype=np.float32)
                for key, vec in zip(proto_keys, embeddings, strict=True)
            }
            logger.info("SBERT ready with %d task prototypes", len(proto_keys))
            return True
        except Exception as exc:
            self._load_error = str(exc)
            logger.warning("SBERT unavailable, using keyword fallback: %s", exc)
            return False

    def warmup(self) -> bool:
        return self._ensure_loaded()

    def encode(self, text: str) -> np.ndarray | None:
        if not self._ensure_loaded():
            return None
        assert self._model is not None
        vec = self._model.encode(text.strip() or " ", normalize_embeddings=True)
        return np.asarray(vec, dtype=np.float32)

    def task_scores(self, text: str) -> dict[str, float]:
        text_lower = text.lower()
        if not self._ensure_loaded():
            return _keyword_task_scores(text_lower)

        embedding = self.encode(text)
        assert embedding is not None and self._prototype_embeddings is not None
        return {
            task: float(np.clip(_cosine_similarity(embedding, proto), 0.0, 1.0))
            for task, proto in self._prototype_embeddings.items()
        }

    def intent_clarity(self, scores: dict[str, float]) -> float:
        if not scores:
            return 0.0
        return float(max(scores.values()))

    def task_diversity(self, scores: dict[str, float]) -> float:
        if not scores:
            return 0.0
        arr = np.array(list(scores.values()), dtype=np.float64)
        total = arr.sum()
        if total < 1e-9:
            return 0.0
        probs = arr / total
        entropy = -float(np.sum(probs * np.log(probs + 1e-12)))
        max_entropy = math.log(len(arr)) if len(arr) > 1 else 1.0
        return float(entropy / max_entropy)

    def semantic_redundancy(self, text: str) -> float:
        sentences = _split_sentences(text)
        if len(sentences) < 2:
            return 0.0

        if not self._ensure_loaded():
            words = re.findall(r"[\w가-힣]+", text.lower())
            if len(words) < 4:
                return 0.0
            return 1.0 - (len(set(words)) / len(words))

        assert self._model is not None
        embeddings = self._model.encode(sentences, normalize_embeddings=True)
        sims = [
            _cosine_similarity(np.asarray(embeddings[i]), np.asarray(embeddings[i + 1]))
            for i in range(len(embeddings) - 1)
        ]
        return float(np.clip(np.mean(sims), 0.0, 1.0))

    def semantic_complexity(
        self,
        scores: dict[str, float],
        output_booster_count: int,
        char_entropy: float,
        semantic_redundancy: float,
    ) -> float:
        task_load = sum(
            scores.get(task, 0.0) * weight
            for task, weight in TASK_DIFFICULTY_WEIGHTS.items()
        )
        return float(
            min(
                100.0,
                task_load
                + output_booster_count * 8.0
                + char_entropy * 4.0
                + semantic_redundancy * 30.0,
            )
        )


@lru_cache(maxsize=1)
def get_embedding_service() -> EmbeddingService:
    return EmbeddingService()
