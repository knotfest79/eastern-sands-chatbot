from app.core.config import Settings
from app.knowledge.loader import KnowledgeLoader
from app.providers.anthropic import AnthropicProvider
from app.providers.base import ChatProvider
from app.providers.errors import ProviderConfigurationError
from app.providers.local import LocalKnowledgeResponder
from app.providers.openai import OpenAIProvider
from app.schemas.chat import ChatRequest, ChatResponse
from app.services.conversation import ConversationService


class ChatService:
    """Coordinates conversational responses and the chat provider."""

    def __init__(self, provider: ChatProvider) -> None:
        self._provider = provider
        self._conversation = ConversationService()

    async def generate(self, request: ChatRequest) -> ChatResponse:
        # Handle standalone greetings and general conversation.
        answer = self._conversation.get_response(request.message)

        if answer is not None:
            return ChatResponse(
                answer=answer,
                source=getattr(
                    self._provider,
                    "SOURCE",
                    "eastern_sands_knowledge",
                ),
                requires_staff_contact=False,
                booking_url=None,
            )

        # Preserve existing chatbot behaviour for motel enquiries.
        return await self._provider.generate(request)


def _validate_llm_config(settings: Settings) -> None:
    provider = settings.llm_provider.lower()
    if provider not in ("openai", "anthropic"):
        raise ProviderConfigurationError(
            f"Unsupported LLM_PROVIDER '{settings.llm_provider}'. "
            "Use 'openai' or 'anthropic'."
        )
    if provider == "openai" and not settings.openai_api_key:
        raise ProviderConfigurationError(
            "OPENAI_API_KEY is required when LLM_PROVIDER=openai and CHAT_MODE=llm."
        )
    if provider == "anthropic" and not settings.anthropic_api_key:
        raise ProviderConfigurationError(
            "ANTHROPIC_API_KEY is required when LLM_PROVIDER=anthropic and CHAT_MODE=llm."
        )


def _build_llm_provider(loader: KnowledgeLoader, settings: Settings) -> ChatProvider:
    _validate_llm_config(settings)
    knowledge = loader.knowledge()
    faq = loader.faq()
    if settings.llm_provider.lower() == "openai":
        return OpenAIProvider(
            knowledge=knowledge,
            faq=faq,
            api_key=settings.openai_api_key or "",
            model=settings.openai_model,
            timeout_seconds=settings.llm_timeout_seconds,
        )
    return AnthropicProvider(
        knowledge=knowledge,
        faq=faq,
        api_key=settings.anthropic_api_key or "",
        model=settings.anthropic_model,
        timeout_seconds=settings.llm_timeout_seconds,
    )


def build_chat_service(loader: KnowledgeLoader, settings: Settings) -> ChatService:
    """Build a chat service based on the configured chat mode."""
    if settings.chat_mode.lower() == "local":
        return ChatService(LocalKnowledgeResponder(loader))
    if settings.chat_mode.lower() == "llm":
        return ChatService(_build_llm_provider(loader, settings))
    raise ProviderConfigurationError(
        f"Unsupported CHAT_MODE '{settings.chat_mode}'. Use 'local' or 'llm'."
    )
