from fastapi import APIRouter, HTTPException

from app.models.schemas import (
    AnalyzeRequest,
    AnalyzeResponse,
    FeatureInsight,
    HealthResponse,
    ModelInfo,
)
from app.services.feedback import generate_feedback
from app.services.predictor import predictor
from app.services.pricing import MODELS

router = APIRouter()


@router.get("/health", response_model=HealthResponse)
def health() -> HealthResponse:
    return HealthResponse(
        status="ok",
        predictor_ready=predictor.ready,
        model_architecture=predictor.architecture,
    )


@router.post("/reload-model", response_model=HealthResponse)
def reload_model() -> HealthResponse:
    predictor.reload()
    return HealthResponse(
        status="ok",
        predictor_ready=predictor.ready,
        model_architecture=predictor.architecture,
    )


@router.get("/models", response_model=list[ModelInfo])
def list_models() -> list[ModelInfo]:
    return [
        ModelInfo(
            id=m.id,
            label=m.label,
            input_price_per_1m=m.input_price_per_1m,
            output_price_per_1m=m.output_price_per_1m,
        )
        for m in MODELS.values()
    ]


@router.post("/analyze", response_model=AnalyzeResponse)
def analyze(body: AnalyzeRequest) -> AnalyzeResponse:
    prompt = body.prompt.strip()
    if not prompt:
        raise HTTPException(status_code=400, detail="프롬프트가 비어 있습니다.")

    prediction, feat, breakdown = predictor.predict(
        prompt=prompt,
        model_id=body.model_id,
        human_difficulty=body.human_difficulty,
        max_output_tokens=body.max_output_tokens,
    )

    insights = [
        FeatureInsight(name=n, value=v, description=d)
        for n, v, d in feat.to_insights()
    ]

    feedback, hint = generate_feedback(
        prompt, feat, prediction.expected_output_tokens
    )

    return AnalyzeResponse(
        prediction=prediction,
        features=insights,
        feedback=feedback,
        optimized_prompt_hint=hint,
        breakdown=breakdown,
    )
