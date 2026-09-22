from fastapi import APIRouter, Depends

from app.core.config import Settings, get_settings
from app.providers.errors import ProviderError
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.chat import ChatService, build_chat_service
from app.knowledge.loader import KnowledgeLoader

router = APIRouter(prefix="/api/v1", tags=["chat"])


def get_knowledge_loader() -> KnowledgeLoader:
    from app.main import app

    return app.state.knowledge_loader


def get_chat_service() -> ChatService:
    from app.main import app

    service = getattr(app.state, "chat_service", None)
    if service is None:
        loader: KnowledgeLoader = app.state.knowledge_loader
        service = build_chat_service(loader, get_settings())
    return service


@router.post("/chat", response_model=ChatResponse)
async def chat(
    request: ChatRequest,
    service: ChatService = Depends(get_chat_service),
) -> ChatResponse:
    """Return an answer to a guest message based on motel knowledge."""
    try:
        return await service.generate(request)
    except ProviderError:
        return ChatResponse(
            answer=(
                "I'm sorry, but I can't reach my assistant service right now. "
                "Please contact Eastern Sands Motel on 03 5221 5577."
            ),
            source="llm_error",
            requires_staff_contact=True,
        )
