from pydantic import BaseModel, Field


class AnalyzeRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=8000)
    model_id: str = "gpt-4o-mini"
    human_difficulty: float | None = Field(None, ge=1, le=5)
    max_output_tokens: int = Field(1024, ge=64, le=8192)


class MetricPrediction(BaseModel):
    expected_input_tokens: int
    expected_output_tokens: int
    expected_total_tokens: int
    expected_response_chars: int
    expected_cost_usd: float
    expected_cost_krw: float
    expected_latency_sec: float
    ai_difficulty: float
    compute_complexity: float
    human_ai_difficulty_gap: float | None
    efficiency_score: float
    confidence: str


class FeatureInsight(BaseModel):
    name: str
    value: float | str | bool
    description: str


class FeedbackItem(BaseModel):
    severity: str
    message: str
    suggestion: str | None = None
    estimated_token_savings: int | None = None


class ComplexityBreakdown(BaseModel):
    labels: list[str]
    scores: list[float]
    semantic_complexity: float


class AnalyzeResponse(BaseModel):
    prediction: MetricPrediction
    features: list[FeatureInsight]
    feedback: list[FeedbackItem]
    optimized_prompt_hint: str | None = None
    breakdown: ComplexityBreakdown | None = None


class ModelInfo(BaseModel):
    id: str
    label: str
    input_price_per_1m: float
    output_price_per_1m: float


class HealthResponse(BaseModel):
    status: str
    predictor_ready: bool
    model_architecture: str
