from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="PCX_", extra="ignore")

    app_name: str = "프롬프트 연산 예측기"
    cors_origins: list[str] = ["http://localhost:5173", "http://127.0.0.1:5173"]
    data_dir: Path = Path(__file__).resolve().parents[3] / "data"
    models_dir: Path = Path(__file__).resolve().parents[2] / "models"
    default_model_id: str = "gpt-4o-mini"
    default_encoding: str = "cl100k_base"
    use_sbert: bool = True
    sbert_model_name: str = "paraphrase-multilingual-MiniLM-L12-v2"
    default_max_output_tokens: int = 4096


settings = Settings()
settings.models_dir.mkdir(parents=True, exist_ok=True)
