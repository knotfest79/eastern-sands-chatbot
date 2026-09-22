from typing import Any, Optional, Sequence

import httpx

from app.providers.base import ChatProvider
from app.providers.errors import (
    ProviderRateLimitError,
    ProviderResponseError,
    ProviderServiceError,
    ProviderTimeoutError,
)
from app.schemas.chat import ChatRequest, ChatResponse
from app.schemas.knowledge import FAQEntry, MotelKnowledge
from app.providers.prompt import build_system_prompt


class LlmChatProvider(ChatProvider):
    """Shared base for HTTP-based LLM chat providers."""

    SOURCE = "llm"

    def __init__(
        self,
        knowledge: MotelKnowledge,
        api_key: str,
        model: str,
        timeout_seconds: float,
        faq: Optional[Sequence[FAQEntry]] = None,
    ) -> None:
        self._knowledge = knowledge
        self._faq = faq or []
        self._api_key = api_key
        self._model = model
        self._timeout = timeout_seconds

    async def generate(self, request: ChatRequest) -> ChatResponse:
        system_prompt = build_system_prompt(self._knowledge, faq=self._faq)
        messages = self._build_messages(request)
        try:
            answer = await self._chat(system_prompt, messages)
        except ProviderRateLimitError as exc:
            raise ProviderRateLimitError("LLM provider is rate-limited.") from exc
        return ChatResponse(
            answer=answer,
            source=self.SOURCE,
            requires_staff_contact=False,
            booking_url=self._knowledge.property.booking_url,
        )

    def _build_messages(self, request: ChatRequest) -> list[dict[str, str]]:
        messages = [
            {"role": m.role, "content": m.content} for m in request.conversation_history
        ]
        messages.append({"role": "user", "content": request.message})
        return messages

    async def _post(
        self, url: str, headers: dict[str, str], payload: dict[str, Any]
    ) -> dict[str, Any]:
        try:
            async with httpx.AsyncClient(timeout=self._timeout) as client:
                response = await client.post(url, headers=headers, json=payload)
        except httpx.TimeoutException as exc:
            raise ProviderTimeoutError("LLM provider request timed out.") from exc
        except httpx.RequestError as exc:
            raise ProviderServiceError("LLM provider could not be reached.") from exc

        try:
            response.raise_for_status()
        except httpx.HTTPStatusError as exc:
            self._raise_for_status(response.status_code)
        try:
            return response.json()
        except ValueError as exc:
            raise ProviderResponseError("LLM provider returned a malformed response.") from exc

    def _raise_for_status(self, status_code: int) -> None:
        if status_code == 429:
            raise ProviderRateLimitError("LLM provider is rate-limited.")
        if status_code >= 500:
            raise ProviderServiceError("LLM provider returned a service error.")
        raise ProviderResponseError("LLM provider returned an error response.")

    async def _chat(
        self, system_prompt: str, messages: list[dict[str, str]]
    ) -> str:
        raise NotImplementedError
