from unittest.mock import AsyncMock, patch

import httpx
import pytest

from app.core.config import Settings
from app.knowledge.loader import KnowledgeLoader
from app.providers.anthropic import AnthropicProvider
from app.providers.errors import (
    ProviderConfigurationError,
    ProviderRateLimitError,
    ProviderResponseError,
    ProviderServiceError,
    ProviderTimeoutError,
)
from app.providers.openai import OpenAIProvider
from app.providers.prompt import build_system_prompt
from app.services.chat import build_chat_service
from app.schemas.chat import ChatRequest, ChatResponse
from tests.test_knowledge import VALID_KNOWLEDGE


@pytest.fixture
def loader(tmp_path):
    path = tmp_path / "knowledge.json"
    path.write_text(__import__("json").dumps(VALID_KNOWLEDGE), encoding="utf-8")
    return KnowledgeLoader(path)


def _openai_response(text):
    return httpx.Response(
        200,
        json={"choices": [{"message": {"content": text}}]},
        request=httpx.Request("POST", "https://api.openai.com/v1/chat/completions"),
    )


def _anthropic_response(text):
    return httpx.Response(
        200,
        json={"content": [{"type": "text", "text": text}]},
        request=httpx.Request("POST", "https://api.anthropic.com/v1/messages"),
    )


def _error_response(status_code):
    return httpx.Response(
        status_code,
        json={"error": {"message": "boom"}},
        request=httpx.Request("POST", "https://example.com/"),
    )


def _make_openai(loader, api_key="sk-test"):
    return OpenAIProvider(
        knowledge=loader.knowledge(), api_key=api_key, model="gpt-4o-mini", timeout_seconds=10
    )


def _make_anthropic(loader, api_key="sk-test"):
    return AnthropicProvider(
        knowledge=loader.knowledge(), api_key=api_key, model="claude-3-5-haiku-20241022", timeout_seconds=10
    )


@pytest.mark.asyncio
async def test_openai_success(loader):
    request = ChatRequest(message="What rooms do you have?")
    with patch.object(httpx.AsyncClient, "post", AsyncMock(return_value=_openai_response("We have Standard and Deluxe rooms."))):
        response = await _make_openai(loader).generate(request)
    assert isinstance(response, ChatResponse)
    assert "Standard" in response.answer
    assert response.booking_url


@pytest.mark.asyncio
async def test_anthropic_success(loader):
    request = ChatRequest(message="What time is check-in?")
    with patch.object(httpx.AsyncClient, "post", AsyncMock(return_value=_anthropic_response("Check-in is from 14:00."))):
        response = await _make_anthropic(loader).generate(request)
    assert isinstance(response, ChatResponse)
    assert "14:00" in response.answer


@pytest.mark.asyncio
async def test_openai_rate_limit(loader):
    request = ChatRequest(message="hello")
    with patch.object(httpx.AsyncClient, "post", AsyncMock(return_value=_error_response(429))):
        with pytest.raises(ProviderRateLimitError):
            await _make_openai(loader).generate(request)


@pytest.mark.asyncio
async def test_anthropic_timeout(loader):
    request = ChatRequest(message="hello")
    with patch.object(httpx.AsyncClient, "post", AsyncMock(side_effect=httpx.ReadTimeout("slow"))):
        with pytest.raises(ProviderTimeoutError):
            await _make_anthropic(loader).generate(request)


@pytest.mark.asyncio
async def test_openai_malformed_response(loader):
    request = ChatRequest(message="hello")
    with patch.object(
        httpx.AsyncClient,
        "post",
        AsyncMock(return_value=httpx.Response(200, json={}, request=httpx.Request("POST", "https://example.com/"))),
    ):
        with pytest.raises(ProviderResponseError):
            await _make_openai(loader).generate(request)


@pytest.mark.asyncio
async def test_anthropic_service_error(loader):
    request = ChatRequest(message="hello")
    with patch.object(httpx.AsyncClient, "post", AsyncMock(return_value=_error_response(500))):
        with pytest.raises(ProviderServiceError):
            await _make_anthropic(loader).generate(request)


@pytest.mark.asyncio
async def test_openai_connection_error(loader):
    request = ChatRequest(message="hello")
    with patch.object(httpx.AsyncClient, "post", AsyncMock(side_effect=httpx.ConnectError("down"))):
        with pytest.raises(ProviderServiceError):
            await _make_openai(loader).generate(request)


def test_build_system_prompt_contains_rules(loader):
    prompt = build_system_prompt(loader.knowledge())
    assert "Eastern Sands Motel" in prompt
    assert "booking" in prompt.lower()
    assert "03 5221 5577" in prompt
    assert "bookus.direct" in prompt


def test_build_chat_service_local_mode(loader):
    settings = Settings(chat_mode="local")
    service = build_chat_service(loader, settings)
    from app.providers.local import LocalKnowledgeResponder

    assert isinstance(service._provider, LocalKnowledgeResponder)


def test_build_chat_service_llm_openai(loader):
    settings = Settings(chat_mode="llm", llm_provider="openai", openai_api_key="sk-test")
    service = build_chat_service(loader, settings)
    assert isinstance(service._provider, OpenAIProvider)


def test_build_chat_service_llm_anthropic(loader):
    settings = Settings(chat_mode="llm", llm_provider="anthropic", anthropic_api_key="sk-test")
    service = build_chat_service(loader, settings)
    assert isinstance(service._provider, AnthropicProvider)


def test_llm_mode_missing_openai_key(loader):
    settings = Settings(chat_mode="llm", llm_provider="openai", openai_api_key=None)
    with pytest.raises(ProviderConfigurationError):
        build_chat_service(loader, settings)


def test_llm_mode_missing_anthropic_key(loader):
    settings = Settings(chat_mode="llm", llm_provider="anthropic", anthropic_api_key=None)
    with pytest.raises(ProviderConfigurationError):
        build_chat_service(loader, settings)


def test_invalid_llm_provider(loader):
    settings = Settings(chat_mode="llm", llm_provider="gemini", openai_api_key="sk-test")
    with pytest.raises(ProviderConfigurationError):
        build_chat_service(loader, settings)


def test_invalid_chat_mode(loader):
    settings = Settings(chat_mode="hybrid")
    with pytest.raises(ProviderConfigurationError):
        build_chat_service(loader, settings)
