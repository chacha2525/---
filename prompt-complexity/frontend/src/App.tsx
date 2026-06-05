import { useEffect, useState } from "react";
import { analyzePrompt, fetchHealth, fetchModels } from "./api";
import type { AnalyzeResponse, ModelInfo } from "./types";
import "./App.css";

const EXAMPLES = [
  "미적분의 기본 개념을 설명해줘",
  "양자역학과 일반상대성이론을 비교해줘. 차이점을 자세히 설명해줘",
  "첨부한 논문을 분석하고 비판해줘",
  "파이썬으로 SNS 분석 프로그램을 만들어줘. step by step으로 전체 코드를 작성해줘",
];

function severityClass(s: string) {
  if (s === "warning") return "fb-warn";
  if (s === "success") return "fb-ok";
  return "fb-info";
}

export default function App() {
  const [prompt, setPrompt] = useState(EXAMPLES[0]);
  const [models, setModels] = useState<ModelInfo[]>([]);
  const [modelId, setModelId] = useState("gpt-4o-mini");
  const [humanDiff, setHumanDiff] = useState(3);
  const [useHumanDiff, setUseHumanDiff] = useState(true);
  const [maxOut, setMaxOut] = useState(1024);
  const [result, setResult] = useState<AnalyzeResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [mlReady, setMlReady] = useState(false);
  const [architecture, setArchitecture] = useState("");

  useEffect(() => {
    fetchModels().then(setModels).catch(() => {});
    fetchHealth()
      .then((h) => {
        setMlReady(h.predictor_ready);
        setArchitecture(h.model_architecture);
      })
      .catch(() => {});
  }, []);

  async function onAnalyze() {
    setLoading(true);
    setError(null);
    try {
      const data = await analyzePrompt({
        prompt,
        model_id: modelId,
        human_difficulty: useHumanDiff ? humanDiff : null,
        max_output_tokens: maxOut,
      });
      setResult(data);
      fetchHealth().then((h) => setMlReady(h.predictor_ready));
    } catch (e) {
      setError(e instanceof Error ? e.message : "오류가 발생했습니다.");
    } finally {
      setLoading(false);
    }
  }

  const p = result?.prediction;
  const bd = result?.breakdown;

  return (
    <div className="app">
      <header className="header">
        <div>
          <p className="eyebrow">관측 가능한 프롬프트 → 딥러닝 분석 → 숨겨진 연산 추론</p>
          <h1>Prompt Complexity Explorer</h1>
          <p className="subtitle">
            프롬프트 feature를 PyTorch MLP가 학습·분석하여 예상 토큰·비용·난이도를
            추정합니다. API 데이터 수집 없이 바로 시작할 수 있습니다.
          </p>
        </div>
        <div className="badges">
          <span className={`badge ${mlReady ? "badge-ml" : "badge-heuristic"}`}>
            {mlReady ? "딥러닝 MLP 학습됨" : "휴리스틱 모드"}
          </span>
          {architecture && (
            <span className="badge badge-tfm">{architecture}</span>
          )}
        </div>
      </header>

      <main className="grid">
        <section className="panel input-panel">
          <h2>프롬프트 입력</h2>
          <textarea
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            rows={8}
            placeholder="생성형 AI에 보낼 프롬프트를 입력하세요…"
          />
          <div className="examples">
            {EXAMPLES.map((ex) => (
              <button key={ex} type="button" className="chip" onClick={() => setPrompt(ex)}>
                {ex.slice(0, 18)}…
              </button>
            ))}
          </div>

          <div className="controls">
            <label>
              API 모델
              <select value={modelId} onChange={(e) => setModelId(e.target.value)}>
                {models.map((m) => (
                  <option key={m.id} value={m.id}>{m.label}</option>
                ))}
                {!models.length && <option value="gpt-4o-mini">GPT-4o mini</option>}
              </select>
            </label>
            <label>
              최대 출력 토큰
              <input type="number" min={64} max={8192} value={maxOut}
                onChange={(e) => setMaxOut(Number(e.target.value))} />
            </label>
          </div>

          <div className="human-diff">
            <label className="check">
              <input type="checkbox" checked={useHumanDiff}
                onChange={(e) => setUseHumanDiff(e.target.checked)} />
              인간 난이도 포함 (1~5)
            </label>
            {useHumanDiff && (
              <input type="range" min={1} max={5} step={0.5} value={humanDiff}
                onChange={(e) => setHumanDiff(Number(e.target.value))} />
            )}
            {useHumanDiff && <span className="mono">{humanDiff.toFixed(1)}</span>}
          </div>

          <button type="button" className="primary" onClick={onAnalyze}
            disabled={loading || !prompt.trim()}>
            {loading ? "딥러닝 분석 중…" : "연산 복잡도 분석"}
          </button>
          {error && <p className="error">{error}</p>}
        </section>

        <section className="panel results-panel">
          <h2>예측 결과</h2>
          {!p && <p className="placeholder">프롬프트를 입력하고 분석 버튼을 누르세요.</p>}
          {p && (
            <>
              <div className="metrics">
                <MetricCard label="입력 토큰" value={p.expected_input_tokens} />
                <MetricCard label="출력 토큰" value={p.expected_output_tokens} highlight />
                <MetricCard label="총 토큰" value={p.expected_total_tokens} />
                <MetricCard label="예상 응답 길이"
                  value={`${p.expected_response_chars.toLocaleString()}자`} />
                <MetricCard label="예상 비용"
                  value={`₩${p.expected_cost_krw.toLocaleString()} ($${p.expected_cost_usd})`} />
                <MetricCard label="예상 응답 시간" value={`${p.expected_latency_sec}초`} />
                <MetricCard label="AI 난이도" value={`${p.ai_difficulty} / 5`} />
                <MetricCard label="연산 복잡도" value={`${p.compute_complexity}`} suffix="/ 100" />
                {p.human_ai_difficulty_gap != null && (
                  <MetricCard label="인간−AI 난이도 차" value={p.human_ai_difficulty_gap}
                    hint={p.human_ai_difficulty_gap > 0.5 ? "인간은 더 어렵게 느낌"
                      : p.human_ai_difficulty_gap < -0.5 ? "AI가 더 부담 큰 작업" : "비슷한 수준"} />
                )}
                <MetricCard label="효율성 점수" value={`${p.efficiency_score}`} suffix="/ 100" />
              </div>
              <p className="confidence mono">신뢰도: {p.confidence}</p>
              <div className="bars">
                <Bar label="출력 토큰 비중"
                  pct={Math.min(100, (p.expected_output_tokens / p.expected_total_tokens) * 100)}
                  color="var(--accent)" />
                <Bar label="효율성" pct={p.efficiency_score} color="var(--accent2)" />
                <Bar label="연산 복잡도" pct={p.compute_complexity} color="var(--warn)" />
              </div>
            </>
          )}
        </section>

        {result && (
          <>
            <section className="panel">
              <h2>피드백 · 최적화</h2>
              <ul className="feedback-list">
                {result.feedback.map((fb, i) => (
                  <li key={i} className={severityClass(fb.severity)}>
                    <strong>{fb.message}</strong>
                    {fb.suggestion && <p>{fb.suggestion}</p>}
                    {fb.estimated_token_savings != null && (
                      <span className="savings mono">
                        예상 절감 토큰: {fb.estimated_token_savings.toLocaleString()}
                      </span>
                    )}
                  </li>
                ))}
              </ul>
              {result.optimized_prompt_hint && (
                <pre className="hint">{result.optimized_prompt_hint}</pre>
              )}
            </section>

            <section className="panel">
              <h2>딥러닝 입력 Feature</h2>
              {bd && (
                <div className="attention-section">
                  <p className="attn-entropy mono">
                    의미 복잡도: {bd.semantic_complexity} / 100
                    <span className="attn-hint">
                      {bd.semantic_complexity > 60 ? " (복잡한 프롬프트)" : " (단순한 프롬프트)"}
                    </span>
                  </p>
                  <div className="attn-bars">
                    {bd.labels.map((label, i) => (
                      <div key={label} className="attn-row">
                        <span className="attn-token">{label}</span>
                        <div className="attn-track">
                          <div className="attn-fill"
                            style={{ width: `${Math.min(100, bd.scores[i])}%` }} />
                        </div>
                        <span className="mono attn-pct">{bd.scores[i].toFixed(0)}</span>
                      </div>
                    ))}
                  </div>
                </div>
              )}
              <table className="feat-table">
                <thead>
                  <tr><th>이름</th><th>값</th><th>설명</th></tr>
                </thead>
                <tbody>
                  {result.features.map((f) => (
                    <tr key={f.name}>
                      <td>{f.name}</td>
                      <td className="mono">{String(f.value)}</td>
                      <td>{f.description}</td>
                    </tr>
                  ))}
                </tbody>
              </table>
            </section>
          </>
        )}
      </main>

      <footer className="footer">
        <p>
          탐구 핵심: 관측 가능한 프롬프트 feature → PyTorch MLP 딥러닝 → 숨겨진 연산 특성 추론.
          학습 데이터는 <code>generate_sample_data.py</code>로 자동 생성됩니다 (API 수집 불필요).
        </p>
      </footer>
    </div>
  );
}

function MetricCard({ label, value, suffix, highlight, hint }: {
  label: string; value: string | number; suffix?: string; highlight?: boolean; hint?: string;
}) {
  return (
    <div className={`metric-card ${highlight ? "highlight" : ""}`}>
      <span className="metric-label">{label}</span>
      <span className="metric-value mono">
        {typeof value === "number" ? value.toLocaleString() : value}
        {suffix && <small>{suffix}</small>}
      </span>
      {hint && <span className="metric-hint">{hint}</span>}
    </div>
  );
}

function Bar({ label, pct, color }: { label: string; pct: number; color: string }) {
  return (
    <div className="bar-row">
      <span>{label}</span>
      <div className="bar-track">
        <div className="bar-fill" style={{ width: `${pct}%`, background: color }} />
      </div>
      <span className="mono">{pct.toFixed(0)}%</span>
    </div>
  );
}
