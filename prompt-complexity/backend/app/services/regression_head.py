"""scikit-learn MLP (다층 퍼셉트론) — 딥러닝 회귀 헤드."""

from __future__ import annotations

from pathlib import Path

import joblib
import numpy as np
from sklearn.neural_network import MLPRegressor

MODEL_FILE = "complexity_mlp.joblib"
TARGET_NAMES = ["log_output_tokens", "latency_sec", "ai_difficulty", "chars_per_token"]


def build_mlp() -> MLPRegressor:
    return MLPRegressor(
        hidden_layer_sizes=(128, 64, 32),
        activation="relu",
        solver="adam",
        learning_rate_init=0.001,
        max_iter=500,
        early_stopping=True,
        validation_fraction=0.15,
        n_iter_no_change=20,
        random_state=42,
    )


def save_model(
    model: MLPRegressor,
    path: Path,
    input_dim: int,
    metrics: dict | None = None,
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "input_dim": input_dim,
            "target_names": TARGET_NAMES,
            "metrics": metrics or {},
            "architecture": "MLP-128-64-32",
        },
        path,
    )
    return path


def load_model(path: Path) -> tuple[MLPRegressor, dict]:
    checkpoint = joblib.load(path)
    return checkpoint["model"], checkpoint
