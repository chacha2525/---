import type { AnalyzeResponse, HealthResponse, ModelInfo } from "./types";

export async function fetchModels(): Promise<ModelInfo[]> {
  const res = await fetch("/api/models");
  if (!res.ok) throw new Error("모델 목록을 불러오지 못했습니다.");
  return res.json();
}

export async function analyzePrompt(body: {
  prompt: string;
  model_id: string;
  human_difficulty: number | null;
  max_output_tokens: number;
}): Promise<AnalyzeResponse> {
  const res = await fetch("/api/analyze", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    throw new Error(err.detail ?? "분석 요청에 실패했습니다.");
  }
  return res.json();
}

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch("/api/health");
  if (!res.ok) throw new Error("API 연결 실패");
  return res.json();
}
