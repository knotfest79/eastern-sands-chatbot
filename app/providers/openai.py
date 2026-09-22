from app.providers.errors import ProviderResponseError
from app.providers.llm_base import LlmChatProvider

OPENAI_CHAT_URL = "https://api.openai.com/v1/chat/completions"


class OpenAIProvider(LlmChatProvider):
    """OpenAI chat provider using the Chat Completions API."""

    async def _chat(self, system_prompt: str, messages: list[dict[str, str]]) -> str:
        payload = {
            "model": self._model,
            "messages": [{"role": "system", "content": system_prompt}, *messages],
            "max_tokens": 500,
        }
        headers = {
            "Authorization": f"Bearer {self._api_key}",
            "Content-Type": "application/json",
        }
        data = await self._post(OPENAI_CHAT_URL, headers, payload)
        try:
            return data["choices"][0]["message"]["content"].strip()
        except (KeyError, IndexError, TypeError, AttributeError) as exc:
            raise ProviderResponseError(
                "OpenAI returned an unexpected response."
            ) from exc
