from contextlib import asynccontextmanager
from typing import AsyncIterator

from fastapi import FastAPI, Depends
from fastapi.middleware.cors import CORSMiddleware

from app.core.config import Settings, get_settings
from app.knowledge.loader import KnowledgeLoader, KnowledgeError
from app.providers.errors import ProviderConfigurationError
from app.schemas.knowledge import KnowledgeStatus
from app.services.chat import build_chat_service
from app.api.routes.chat import router as chat_router


@asynccontextmanager
async def lifespan(app: FastAPI) -> AsyncIterator[None]:
    settings: Settings = get_settings()
    try:
        loader = KnowledgeLoader(
            knowledge_file=settings.knowledge_path,
            faq_file=settings.faq_path,
        )
        app.state.knowledge_loader = loader
        app.state.chat_service = build_chat_service(loader, settings)
    except (KnowledgeError, ProviderConfigurationError) as exc:
        raise RuntimeError(str(exc)) from exc
    yield


settings: Settings = get_settings()

app = FastAPI(
    title="Eastern Sands Motel Chatbot API",
    description="AI-powered chatbot backend for Eastern Sands Motel",
    version="0.1.0",
    lifespan=lifespan,
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=settings.allowed_origins_list,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

app.include_router(chat_router)


def get_knowledge_loader() -> KnowledgeLoader:
    """Provide the shared knowledge loader for dependency injection."""
    return app.state.knowledge_loader


@app.get("/health")
async def health_check() -> dict[str, str]:
    """Return API health status."""
    return {"status": "healthy"}


@app.get("/api/v1/knowledge/status", response_model=KnowledgeStatus)
async def knowledge_status(
    loader: KnowledgeLoader = Depends(get_knowledge_loader),
) -> KnowledgeStatus:
    """Return minimal public knowledge status (does not expose the knowledge file)."""
    return loader.status()
