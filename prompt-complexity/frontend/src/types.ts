export interface MetricPrediction {
  expected_input_tokens: number;
  expected_output_tokens: number;
  expected_total_tokens: number;
  expected_response_chars: number;
  expected_cost_usd: number;
  expected_cost_krw: number;
  expected_latency_sec: number;
  ai_difficulty: number;
  compute_complexity: number;
  human_ai_difficulty_gap: number | null;
  efficiency_score: number;
  confidence: string;
}

export interface FeatureInsight {
  name: string;
  value: number | string | boolean;
  description: string;
}

export interface FeedbackItem {
  severity: string;
  message: string;
  suggestion: string | null;
  estimated_token_savings: number | null;
}

export interface ComplexityBreakdown {
  labels: string[];
  scores: number[];
  semantic_complexity: number;
}

export interface AnalyzeResponse {
  prediction: MetricPrediction;
  features: FeatureInsight[];
  feedback: FeedbackItem[];
  optimized_prompt_hint: string | null;
  breakdown: ComplexityBreakdown | null;
}

export interface ModelInfo {
  id: string;
  label: string;
  input_price_per_1m: number;
  output_price_per_1m: number;
}

export interface HealthResponse {
  status: string;
  predictor_ready: boolean;
  model_architecture: string;
}
