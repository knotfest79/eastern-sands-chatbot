import pytest
from httpx import ASGITransport, AsyncClient

from app.main import app
from app.core.config import get_settings


@pytest.mark.asyncio
async def test_cors_allows_configured_origin():
    settings = get_settings()
    allowed = settings.allowed_origins_list[0]
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/health", headers={"Origin": allowed})
    assert response.headers.get("access-control-allow-origin") == allowed


@pytest.mark.asyncio
async def test_cors_allows_localhost_variant():
    settings = get_settings()
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/health", headers={"Origin": "http://localhost:5500"})
    assert response.headers.get("access-control-allow-origin") == "http://localhost:5500"


@pytest.mark.asyncio
async def test_cors_does_not_allow_disallowed_origin():
    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/health", headers={"Origin": "http://evil.example.com"})
    assert response.headers.get("access-control-allow-origin") is None


@pytest.mark.asyncio
async def test_cors_default_origins_are_local_only():
    settings = get_settings()
    assert "http://127.0.0.1:5500" in settings.allowed_origins_list
    assert "http://localhost:5500" in settings.allowed_origins_list
