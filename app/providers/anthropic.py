from app.providers.errors import ProviderResponseError
from app.providers.llm_base import LlmChatProvider

ANTHROPIC_CHAT_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"


class AnthropicProvider(LlmChatProvider):
    """Anthropic chat provider using the Messages API."""

    async def _chat(self, system_prompt: str, messages: list[dict[str, str]]) -> str:
        payload = {
            "model": self._model,
            "system": system_prompt,
            "max_tokens": 500,
            "messages": messages,
        }
        headers = {
            "x-api-key": self._api_key,
            "anthropic-version": ANTHROPIC_VERSION,
            "Content-Type": "application/json",
        }
        data = await self._post(ANTHROPIC_CHAT_URL, headers, payload)
        try:
            return data["content"][0]["text"].strip()
        except (KeyError, IndexError, TypeError, AttributeError) as exc:
            raise ProviderResponseError(
                "Anthropic returned an unexpected response."
            ) from exc
