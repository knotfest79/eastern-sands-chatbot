from abc import ABC, abstractmethod

from app.schemas.chat import ChatRequest, ChatResponse


class ChatProvider(ABC):
    """Interface that any chat backend (local, OpenAI, Anthropic) must implement."""

    @abstractmethod
    async def generate(self, request: ChatRequest) -> ChatResponse:
        """Generate a chat response for the given request."""
        raise NotImplementedError
