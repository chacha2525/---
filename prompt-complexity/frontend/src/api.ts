import type { AnalyzeResponse, HealthResponse } from "./types";

export async function analyzePrompt(body: {
  prompt: string;
  human_difficulty: number | null;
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
