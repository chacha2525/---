"""scikit-learn MLP + SBERT feature 기반 토큰·난이도 예측."""

from __future__ import annotations

import logging

import numpy as np
from sklearn.neural_network import MLPRegressor

from app.core.config import settings
from app.models.schemas import ComplexityBreakdown, MetricPrediction
from app.services.embedding_service import get_embedding_service
from app.services.features import FEATURE_DIM, PromptFeatures, extract_features
from app.services.pricing import MODELS, USD_TO_KRW, estimate_cost_usd
from app.services.regression_head import MODEL_FILE, load_model

logger = logging.getLogger(__name__)


class ComplexityPredictor:
    def __init__(self) -> None:
        self._model: MLPRegressor | None = None
        self._checkpoint: dict = {}
        self._load()

    @property
    def ready(self) -> bool:
        return self._model is not None

    @property
    def architecture(self) -> str:
        if self._model is not None:
            return self._checkpoint.get("architecture", "MLP")
        return "heuristic"

    @property
    def sbert_ready(self) -> bool:
        return get_embedding_service().ready

    @property
    def embedding_model(self) -> str:
        return get_embedding_service().model_name

    def reload(self) -> bool:
        self._load()
        return self.ready

    def _load(self) -> None:
        path = settings.models_dir / MODEL_FILE
        if path.exists():
            try:
                model, checkpoint = load_model(path)
                expected_dim = checkpoint.get("input_dim")
                if expected_dim != FEATURE_DIM:
                    logger.warning(
                        "Model input_dim %s != current %s — retrain required",
                        expected_dim,
                        FEATURE_DIM,
                    )
                    self._model = None
                    self._checkpoint = {}
                    return
                self._model = model
                self._checkpoint = checkpoint
                logger.info("Loaded MLP from %s", path)
            except Exception as e:
                logger.warning("Failed to load model: %s", e)
                self._model = None
                self._checkpoint = {}
        else:
            self._model = None
            self._checkpoint = {}

    def _heuristic_predict(
        self, f: PromptFeatures, model_id: str, max_output_tokens: int
    ) -> tuple[int, float, float, float]:
        base_out = 180.0
        base_out += f.input_tokens * 8.0
        base_out += f.task_explain * 220
        base_out += f.task_compare * 380
        base_out += f.task_code * 520
        base_out += f.task_analyze * 450
        base_out += f.task_summarize * -80
        base_out += f.task_create * 400
        base_out += f.output_booster_count * 150
        base_out += f.has_code_block * 200
        base_out += f.has_attachment_mention * 350
        base_out += f.semantic_redundancy * 400
        base_out += f.redundancy_ratio * 200
        base_out += f.char_entropy * 40
        base_out += f.task_diversity * 180

        output_tokens = int(np.clip(base_out, 80, max_output_tokens))
        pricing = MODELS.get(model_id, MODELS["gpt-4o-mini"])
        latency = (
            0.8
            + output_tokens * 0.0045 * pricing.latency_factor
            + f.task_code * 1.2
            + f.has_attachment_mention * 0.8
            + f.task_diversity * 0.5
        )
        difficulty = float(
            np.clip(
                1.5
                + f.task_code * 1.1
                + f.task_compare * 0.7
                + f.task_analyze * 0.9
                + f.output_booster_count * 0.25
                + f.task_diversity * 0.8
                + min(f.input_tokens / 80.0, 2.0),
                1.0,
                5.0,
            )
        )
        chars_per_token = 2.8 if f.korean_ratio > 0.3 else 4.0
        return output_tokens, latency, difficulty, chars_per_token

    def _ml_predict(
        self, f: PromptFeatures, model_id: str, max_output_tokens: int
    ) -> tuple[int, float, float, float]:
        assert self._model is not None
        x = f.to_vector().reshape(1, -1)
        pred = self._model.predict(x)[0]

        log_out, latency, difficulty, chars_per_token = pred
        output_tokens = int(np.clip(np.expm1(log_out), 50, max_output_tokens))
        difficulty = float(np.clip(difficulty, 1.0, 5.0))
        latency = float(max(0.5, latency))

        pricing = MODELS.get(model_id, MODELS["gpt-4o-mini"])
        latency *= pricing.latency_factor

        return output_tokens, latency, difficulty, float(chars_per_token)

    def predict(
        self,
        prompt: str,
        model_id: str,
        human_difficulty: float | None,
        max_output_tokens: int,
    ) -> tuple[MetricPrediction, PromptFeatures, ComplexityBreakdown]:
        f = extract_features(prompt)

        if self._model is not None:
            out_tokens, latency, ai_diff, cpt = self._ml_predict(
                f, model_id, max_output_tokens
            )
            confidence = "high-ml" if f.sbert_used else "medium-ml"
        else:
            out_tokens, latency, ai_diff, cpt = self._heuristic_predict(
                f, model_id, max_output_tokens
            )
            confidence = "medium-heuristic" if f.sbert_used else "low-heuristic"

        input_tokens = f.input_tokens
        total = input_tokens + out_tokens
        cost_usd = estimate_cost_usd(model_id, input_tokens, out_tokens)
        response_chars = int(out_tokens * cpt)

        gap = None
        if human_difficulty is not None:
            gap = round(human_difficulty - ai_diff, 2)

        metric = MetricPrediction(
            expected_input_tokens=input_tokens,
            expected_output_tokens=out_tokens,
            expected_total_tokens=total,
            expected_response_chars=response_chars,
            expected_cost_usd=round(cost_usd, 6),
            expected_cost_krw=round(cost_usd * USD_TO_KRW, 2),
            expected_latency_sec=round(latency, 2),
            ai_difficulty=round(ai_diff, 2),
            human_ai_difficulty_gap=gap,
            confidence=confidence,
        )

        breakdown_labels, breakdown_scores = zip(*f.complexity_breakdown())
        breakdown = ComplexityBreakdown(
            labels=list(breakdown_labels),
            scores=[round(s, 1) for s in breakdown_scores],
            semantic_complexity=round(f.semantic_complexity(), 1),
        )
        return metric, f, breakdown


predictor = ComplexityPredictor()
