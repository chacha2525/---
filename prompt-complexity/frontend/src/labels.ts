export function formatConfidence(code: string): string {
  const map: Record<string, string> = {
    "high-ml": "높음 — 학습된 모델 + 의미 분석",
    "medium-ml": "보통 — 학습된 모델",
    "medium-heuristic": "보통 — 기본 추정",
    "low-heuristic": "낮음 — 대략적인 추정",
  };
  return map[code] ?? code;
}

export function difficultyLabel(score: number): string {
  if (score <= 2) return "쉬움";
  if (score <= 3.5) return "보통";
  return "어려움";
}

export function complexityLabel(score: number): string {
  if (score <= 35) return "단순한 요청";
  if (score <= 60) return "보통 수준";
  return "복잡한 요청";
}
