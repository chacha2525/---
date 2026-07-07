"""
Synthetic labeled dataset for training the complexity regressor.
Replace with real API logs (input_tokens, output_tokens, latency_ms) for production.
"""
from __future__ import annotations

import json
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "backend"))

from app.services.features import extract_features  # noqa: E402

TEMPLATES = [
    "{topic}의 기본 개념을 설명해줘",
    "{topic}와 {topic2}를 비교해줘. 차이점을 자세히 설명해줘",
    "첨부한 논문을 분석하고 비판해줘",
    "파이썬으로 {topic} 분석 프로그램을 만들어줘. step by step으로 전체 코드를 작성해줘",
    "{topic}를 3문장으로 요약해줘",
    "{topic}에 대해 핵심만 bullet 5개로 정리해줘",
    "{topic}의 역사, 원리, 응용을 모두 자세히 설명해줘",
    "JSON 형식으로 {topic} 데이터 스키마를 설계해줘",
]

TOPICS = [
    "미적분",
    "양자역학",
    "일반상대성이론",
    "머신러닝",
    "SNS 감성 분석",
    "DNA 복제",
    "기후 변화",
    "블록체인",
]


def _synthetic_labels(prompt: str) -> dict:
    f = extract_features(prompt)
    out = (
        120
        + f.input_tokens * 7
        + f.task_explain * 200
        + f.task_compare * 350
        + f.task_code * 500
        + f.task_analyze * 420
        + f.task_create * 380
        + f.output_booster_count * 140
        + f.has_code_block * 180
        + f.has_attachment_mention * 320
        + f.semantic_redundancy * 350
        + f.redundancy_ratio * 150
        + f.char_entropy * 35
        + f.task_diversity * 160
        + random.gauss(0, 40)
    )
    out = int(max(80, min(4000, out)))
    latency = (
        0.7
        + out * 0.004
        + f.task_code * 1.0
        + f.has_attachment_mention * 0.6
        + f.task_diversity * 0.4
        + random.gauss(0, 0.15)
    )
    difficulty = min(
        5.0,
        max(
            1.0,
            1.4
            + f.task_code * 1.0
            + f.task_compare * 0.6
            + f.task_analyze * 0.8
            + f.output_booster_count * 0.2
            + f.task_diversity * 0.7
            + f.input_tokens / 100
            + random.gauss(0, 0.2),
        ),
    )
    cpt = 2.6 + f.korean_ratio * 0.8 + random.gauss(0, 0.15)
    return {
        "output_tokens": out,
        "latency_sec": round(latency, 3),
        "ai_difficulty": round(difficulty, 2),
        "chars_per_token": round(cpt, 3),
    }


def main() -> None:
    random.seed(42)
    out_path = ROOT / "data" / "sample_records.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    records = []
    for _ in range(400):
        tpl = random.choice(TEMPLATES)
        t1 = random.choice(TOPICS)
        t2 = random.choice(TOPICS)
        while t2 == t1:
            t2 = random.choice(TOPICS)
        prompt = tpl.format(topic=t1, topic2=t2)
        if random.random() < 0.15:
            prompt = prompt + " " + prompt
        labels = _synthetic_labels(prompt)
        f = extract_features(prompt)
        records.append(
            {
                "prompt": prompt,
                "input_tokens": f.input_tokens,
                **labels,
                "model_id": random.choice(
                    ["gpt-4o-mini", "gpt-4o", "claude-3-5-haiku", "gemini-1.5-flash"]
                ),
            }
        )

    with out_path.open("w", encoding="utf-8") as fp:
        for r in records:
            fp.write(json.dumps(r, ensure_ascii=False) + "\n")

    print(f"Wrote {len(records)} records to {out_path}")


if __name__ == "__main__":
    main()
