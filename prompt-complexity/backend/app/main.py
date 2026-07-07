from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router
from app.core.config import settings
from app.services.embedding_service import get_embedding_service

app = FastAPI(title=settings.app_name, version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.cors_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(router, prefix="/api")


@app.on_event("startup")
def preload_sbert() -> None:
    if settings.use_sbert:
        get_embedding_service().warmup()


@app.get("/")
def root() -> dict[str, str]:
    return {"message": "Prompt Complexity API", "docs": "/docs"}
