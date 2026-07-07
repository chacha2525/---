import { useEffect, useState } from "react";
import { analyzePrompt, fetchHealth } from "./api";
import type { AnalyzeResponse } from "./types";
import { complexityLabel, difficultyLabel, formatConfidence } from "./labels";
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
  const [humanDiff, setHumanDiff] = useState(3);
  const [useHumanDiff, setUseHumanDiff] = useState(true);
  const [result, setResult] = useState<AnalyzeResponse | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [mlReady, setMlReady] = useState(false);
  const [sbertReady, setSbertReady] = useState(false);
  const [showDetails, setShowDetails] = useState(false);

  useEffect(() => {
    fetchHealth()
      .then((h) => {
        setMlReady(h.predictor_ready);
        setSbertReady(h.sbert_ready);
      })
      .catch(() => {});
  }, []);

  async function onAnalyze() {
    setLoading(true);
    setError(null);
    try {
      const data = await analyzePrompt({
        prompt,
        human_difficulty: useHumanDiff ? humanDiff : null,
      });
      setResult(data);
      setShowDetails(false);
      fetchHealth().then((h) => {
        setMlReady(h.predictor_ready);
        setSbertReady(h.sbert_ready);
      });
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
          <p className="eyebrow">AI에게 보낼 말을 미리 점검해 보세요</p>
          <h1>프롬프트 연산 예측기</h1>
          <p className="subtitle">
            질문을 입력하면 예상 답변 길이, 비용, 난이도를 알려줍니다.
            어려운 말 없이 &ldquo;이 요청이 인공지능에게 얼마나 막연한지&rdquo;를 쉽게 확인할 수 있어요.
          </p>
        </div>
        <div className="badges">
          <span className={`badge ${sbertReady ? "badge-ml" : "badge-heuristic"}`}>
            {sbertReady ? "의미 이해 준비됨" : "의미 분석 준비 중"}
          </span>
          <span className={`badge ${mlReady ? "badge-ml" : "badge-heuristic"}`}>
            {mlReady ? "예측 모델 준비됨" : "기본 추정 모드"}
          </span>
        </div>
      </header>

      <main className="grid">
        <section className="panel input-panel">
          <h2>질문 입력</h2>
          <p className="panel-hint">보낼 문장을 그대로 적어 주세요.</p>
          <textarea
            value={prompt}
            onChange={(e) => setPrompt(e.target.value)}
            rows={8}
            placeholder="예: 미적분의 기본 개념을 쉽게 설명해줘"
          />
          <div className="examples">
            <span className="examples-label">예시:</span>
            {EXAMPLES.map((ex) => (
              <button key={ex} type="button" className="chip" onClick={() => setPrompt(ex)}>
                {ex.slice(0, 18)}…
              </button>
            ))}
          </div>

          <div className="human-diff">
            <label className="check">
              <input type="checkbox" checked={useHumanDiff}
                onChange={(e) => setUseHumanDiff(e.target.checked)} />
              내가 느끼는 난이도도 함께 비교 (1=쉬움, 5=어려움)
            </label>
            {useHumanDiff && (
              <input type="range" min={1} max={5} step={0.5} value={humanDiff}
                onChange={(e) => setHumanDiff(Number(e.target.value))} />
            )}
            {useHumanDiff && <span className="mono">{humanDiff.toFixed(1)}</span>}
          </div>

          <button type="button" className="primary" onClick={onAnalyze}
            disabled={loading || !prompt.trim()}>
            {loading ? "분석 중…" : "분석하기"}
          </button>
          {error && <p className="error">{error}</p>}
        </section>

        <section className="panel results-panel">
          <h2>분석 결과</h2>
          {!p && <p className="placeholder">질문을 입력하고 분석하기를 눌러 주세요.</p>}
          {p && bd && (
            <>
              <div className="summary-card">
                <p className="summary-lead">한 줄 요약</p>
                <p className="summary-text">
                  AI는 약 <strong>{p.expected_response_chars.toLocaleString()}자</strong> 정도 답할 것으로 보이며,
                  비용은 약 <strong>₩{p.expected_cost_krw.toLocaleString()}</strong>,
                  난이도는 <strong>{difficultyLabel(p.ai_difficulty)}</strong>입니다.
                </p>
                <p className="summary-sub">
                  {complexityLabel(bd.semantic_complexity)} · 예상 응답 시간 약 {p.expected_latency_sec}초
                </p>
              </div>

              <div className="metrics">
                <MetricCard label="질문 길이" value={p.expected_input_tokens}
                  hint="AI가 읽는 질문 분량 (토큰)" />
                <MetricCard label="예상 답변 길이" value={p.expected_output_tokens} highlight
                  hint="AI가 쓸 답변 분량 (토큰)" />
                <MetricCard label="예상 글자 수"
                  value={`${p.expected_response_chars.toLocaleString()}자`}
                  hint="답변이 대략 몇 글자일지" />
                <MetricCard label="예상 비용"
                  value={`₩${p.expected_cost_krw.toLocaleString()}`}
                  hint={`약 $${p.expected_cost_usd}`} />
                <MetricCard label="예상 대기 시간" value={`${p.expected_latency_sec}초`}
                  hint="답변이 나올 때까지 걸리는 시간" />
                <MetricCard label="AI 난이도" value={difficultyLabel(p.ai_difficulty)}
                  hint={`점수 ${p.ai_difficulty} / 5`} />
                {p.human_ai_difficulty_gap != null && (
                  <MetricCard label="내 느낌과 비교"
                    value={
                      p.human_ai_difficulty_gap > 0.5 ? "나는 더 어렵게 느낌"
                        : p.human_ai_difficulty_gap < -0.5 ? "AI가 더 힘들어할 요청"
                          : "비슷한 수준"
                    }
                  />
                )}
              </div>

              <p className="token-note">
                토큰은 AI가 글을 나누는 작은 단위예요. 한글은 대략 1~2글자가 1토큰 정도입니다.
              </p>
              <p className="confidence">예측 신뢰도: {formatConfidence(p.confidence)}</p>

              <div className="bars">
                <Bar label="답변이 차지하는 비중"
                  pct={Math.min(100, (p.expected_output_tokens / p.expected_total_tokens) * 100)}
                  color="var(--accent)" />
                <Bar label="AI 난이도" pct={(p.ai_difficulty / 5) * 100}
                  color="var(--warn)" />
              </div>
            </>
          )}
        </section>

        {result && (
          <>
            <section className="panel">
              <h2>개선 제안</h2>
              <p className="panel-hint">질문을 조금 바꾸면 비용과 답변 길이를 줄일 수 있어요.</p>
              <ul className="feedback-list">
                {result.feedback.map((fb, i) => (
                  <li key={i} className={severityClass(fb.severity)}>
                    <strong>{fb.message}</strong>
                    {fb.suggestion && <p>{fb.suggestion}</p>}
                    {fb.estimated_token_savings != null && (
                      <span className="savings">
                        줄이면 약 {fb.estimated_token_savings.toLocaleString()}토큰 절약 가능
                      </span>
                    )}
                  </li>
                ))}
              </ul>
              {result.optimized_prompt && (
                <div className="optimized-prompt-box">
                  <p className="hint-label">이렇게 바꿔 써 보세요</p>
                  <pre className="hint optimized-prompt">{result.optimized_prompt}</pre>
                  <div className="optimized-actions">
                    <button type="button" className="secondary"
                      onClick={() => setPrompt(result.optimized_prompt!)}>
                      이 문장으로 바꾸기
                    </button>
                    <button type="button" className="secondary"
                      onClick={() => navigator.clipboard.writeText(result.optimized_prompt!)}>
                      복사하기
                    </button>
                  </div>
                </div>
              )}
            </section>

            <section className="panel">
              <h2>요청이 어떤 종류인가요?</h2>
              <p className="panel-hint">
                AI가 질문의 뜻을 읽어, 설명·비교·코드 작성 등 어떤 요청인지 추정합니다.
              </p>
              {bd && (
                <div className="semantic-section">
                  <p className="semantic-score">
                    요청 복잡도: <strong>{complexityLabel(bd.semantic_complexity)}</strong>
                    <span className="semantic-hint">
                      {" "}({bd.semantic_complexity}점 / 100점)
                    </span>
                  </p>
                  <div className="semantic-bars">
                    {bd.labels.map((label, i) => (
                      <div key={label} className="semantic-row">
                        <span className="semantic-label">{label}</span>
                        <div className="semantic-track">
                          <div className="semantic-fill"
                            style={{ width: `${Math.min(100, bd.scores[i])}%` }} />
                        </div>
                        <span className="semantic-pct">{scoreLabel(bd.scores[i])}</span>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              <button type="button" className="details-toggle"
                onClick={() => setShowDetails((v) => !v)}>
                {showDetails ? "자세한 수치 숨기기" : "자세한 수치 보기"}
              </button>

              {showDetails && (
                <table className="feat-table">
                  <thead>
                    <tr><th>항목</th><th>값</th><th>설명</th></tr>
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
              )}
            </section>
          </>
        )}
      </main>

      <footer className="footer">
        <p>
          실제 AI 사용 전에 질문을 미리 점검하는 도구입니다. 표시되는 비용·길이·난이도는
          추정치이며, 실제 결과와 조금 다를 수 있습니다.
        </p>
      </footer>
    </div>
  );
}

function scoreLabel(score: number): string {
  if (score >= 70) return "높음";
  if (score >= 40) return "보통";
  if (score >= 15) return "낮음";
  return "거의 없음";
}

function MetricCard({ label, value, suffix, highlight, hint }: {
  label: string; value: string | number; suffix?: string; highlight?: boolean; hint?: string;
}) {
  return (
    <div className={`metric-card ${highlight ? "highlight" : ""}`}>
      <span className="metric-label">{label}</span>
      <span className="metric-value">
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
      <span>{pct.toFixed(0)}%</span>
    </div>
  );
}
