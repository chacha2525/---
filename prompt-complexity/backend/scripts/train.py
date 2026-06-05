"""
scikit-learn MLP 학습 — 자동 생성 데이터 (API 수집 불필요).
Run: python scripts/generate_sample_data.py && python scripts/train.py
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.core.config import settings  # noqa: E402
from app.services.features import FEATURE_DIM, extract_features  # noqa: E402
from app.services.regression_head import MODEL_FILE, build_mlp, save_model  # noqa: E402


def load_records(path: Path) -> list[dict]:
    records = []
    with path.open(encoding="utf-8") as fp:
        for line in fp:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def main() -> None:
    data_path = ROOT / "data" / "sample_records.jsonl"
    if not data_path.exists():
        print("데이터 없음 - generate_sample_data.py 먼저 실행")
        sys.exit(1)

    records = load_records(data_path)
    X = np.vstack([extract_features(r["prompt"]).to_vector() for r in records])
    y = np.array([
        [np.log1p(r["output_tokens"]), r["latency_sec"], r["ai_difficulty"], r["chars_per_token"]]
        for r in records
    ], dtype=np.float32)

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    print(f"학습 데이터: {len(records)}건 | 입력 차원: {FEATURE_DIM}")
    model = build_mlp()
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    metrics = {
        "output_mae": float(mean_absolute_error(np.expm1(y_test[:, 0]), np.expm1(y_pred[:, 0]))),
        "log_output_r2": float(r2_score(y_test[:, 0], y_pred[:, 0])),
        "latency_mae": float(mean_absolute_error(y_test[:, 1], y_pred[:, 1])),
        "difficulty_mae": float(mean_absolute_error(y_test[:, 2], y_pred[:, 2])),
    }

    print(f"Output tokens MAE: {metrics['output_mae']:.1f}")
    print(f"Log-output R2: {metrics['log_output_r2']:.3f}")
    print(f"Latency MAE: {metrics['latency_mae']:.2f}s")
    print(f"Difficulty MAE: {metrics['difficulty_mae']:.2f}")

    path = save_model(model, settings.models_dir / MODEL_FILE, input_dim=FEATURE_DIM, metrics=metrics)
    print(f"Saved: {path}")


if __name__ == "__main__":
    main()
