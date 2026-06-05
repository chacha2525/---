from dataclasses import dataclass

USD_TO_KRW = 1350.0


@dataclass(frozen=True)
class ModelPricing:
    id: str
    label: str
    input_price_per_1m: float
    output_price_per_1m: float
    latency_factor: float = 1.0


MODELS: dict[str, ModelPricing] = {
    "gpt-4o-mini": ModelPricing(
        "gpt-4o-mini",
        "GPT-4o mini",
        0.15,
        0.60,
        1.0,
    ),
    "gpt-4o": ModelPricing(
        "gpt-4o",
        "GPT-4o",
        2.50,
        10.00,
        1.4,
    ),
    "claude-3-5-haiku": ModelPricing(
        "claude-3-5-haiku",
        "Claude 3.5 Haiku",
        0.25,
        1.25,
        1.1,
    ),
    "gemini-1.5-flash": ModelPricing(
        "gemini-1.5-flash",
        "Gemini 1.5 Flash",
        0.075,
        0.30,
        0.9,
    ),
}


def estimate_cost_usd(model_id: str, input_tokens: int, output_tokens: int) -> float:
    pricing = MODELS.get(model_id, MODELS["gpt-4o-mini"])
    return (
        input_tokens * pricing.input_price_per_1m / 1_000_000
        + output_tokens * pricing.output_price_per_1m / 1_000_000
    )
