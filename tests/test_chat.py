import json
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from app.knowledge.loader import KnowledgeLoader
from app.main import app
from app.providers.base import ChatProvider
from app.providers.local import LocalKnowledgeResponder
from app.schemas.chat import ChatRequest, ChatResponse
from tests.test_knowledge import VALID_KNOWLEDGE


@pytest.fixture
def client(tmp_path):
    knowledge_file = tmp_path / "knowledge.json"
    knowledge_file.write_text(json.dumps(VALID_KNOWLEDGE), encoding="utf-8")
    app.state.knowledge_loader = KnowledgeLoader(knowledge_file)

    transport = ASGITransport(app=app)
    return AsyncClient(transport=transport, base_url="http://test")


async def _post(client, payload):
    return await client.post("/api/v1/chat", json=payload)


@pytest.mark.asyncio
async def test_valid_room_question(client):
    response = await _post(client, {"message": "Tell me about the Standard room."})
    assert response.status_code == 200
    data = response.json()
    assert "Standard" in data["answer"]
    assert "3 guests" in data["answer"]
    assert data["requires_staff_contact"] is False
    assert data["booking_url"]


@pytest.mark.asyncio
async def test_check_in_question(client):
    response = await _post(client, {"message": "What time is check-in?"})
    assert response.status_code == 200
    data = response.json()
    assert "14:00" in data["answer"]
    assert data["requires_staff_contact"] is False


@pytest.mark.asyncio
async def test_current_price_question(client):
    response = await _post(client, {"message": "How much does a room cost per night?"})
    assert response.status_code == 200
    data = response.json()
    assert "not a guaranteed price" in data["answer"] or "can't guarantee" in data["answer"]
    assert data["booking_url"]
    assert data["requires_staff_contact"] is False


@pytest.mark.asyncio
async def test_capacity_question_accommodates_five_guests(client):
    response = await _post(client, {"message": "Which room accommodates five guests"})
    assert response.status_code == 200
    data = response.json()
    assert "Family Bay View" in data["answer"]
    assert "5 guests" in data["answer"]
    assert "queen" in data["answer"].lower()
    assert "single" in data["answer"].lower()
    assert data["requires_staff_contact"] is False
    assert data["booking_url"]


@pytest.mark.asyncio
async def test_current_price_question_omits_historical_example_price(client):
    response = await _post(client, {"message": "What is tonight\u2019s price?"})
    assert response.status_code == 200
    data = response.json()
    assert data["booking_url"]
    assert data["requires_staff_contact"] is False
    answer = data["answer"]
    assert "$145" not in answer
    assert "145" not in answer
    assert "example rate" not in answer.lower()
    assert "observed" not in answer.lower()
    assert "can't guarantee" in answer or "not a guaranteed price" in answer


@pytest.mark.asyncio
async def test_availability_question(client):
    response = await _post(
        client, {"message": "Do you have any rooms available this weekend?"}
    )
    assert response.status_code == 200
    data = response.json()
    assert data["booking_url"]
    assert data["requires_staff_contact"] is False
    assert "availab" in data["answer"].lower() or "book" in data["answer"].lower()


@pytest.mark.asyncio
async def test_pet_policy_question(client):
    response = await _post(client, {"message": "Do you allow pets?"})
    assert response.status_code == 200
    data = response.json()
    assert "No pets allowed" in data["answer"]
    assert data["requires_staff_contact"] is False


@pytest.mark.asyncio
async def test_unknown_information(client):
    response = await _post(client, {"message": "Do you have a secure parking lot?"})
    assert response.status_code == 200
    data = response.json()
    assert data["requires_staff_contact"] is True
    assert "03 5221 5577" in data["answer"]
    assert "confirm" in data["answer"].lower()


@pytest.mark.asyncio
async def test_conflicting_reception_hours_information(client):
    response = await _post(client, {"message": "What are your reception hours?"})
    assert response.status_code == 200
    data = response.json()
    assert data["requires_staff_contact"] is True
    assert "differ" in data["answer"].lower() or "difference" in data["answer"].lower()
    assert "03 5221 5577" in data["answer"]


@pytest.mark.asyncio
async def test_conflicting_contact_email_information(client):
    response = await _post(client, {"message": "What is your email address?"})
    assert response.status_code == 200
    data = response.json()
    assert data["requires_staff_contact"] is True
    assert "email" in data["answer"].lower()


@pytest.mark.asyncio
async def test_empty_message_rejected(client):
    response = await _post(client, {"message": ""})
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_oversized_message_rejected(client):
    response = await _post(client, {"message": "a" * 1001})
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_excessive_conversation_history_rejected(client):
    history = [{"role": "user", "content": "hi"}] * 11
    response = await _post(
        client, {"message": "hello", "conversation_history": history}
    )
    assert response.status_code == 422


@pytest.mark.asyncio
async def test_invalid_history_role_rejected(client):
    response = await _post(
        client,
        {
            "message": "hello",
            "conversation_history": [{"role": "system", "content": "x"}],
        },
    )
    assert response.status_code == 422


def test_provider_interface_is_abstract():
    with pytest.raises(TypeError):
        ChatProvider()


def test_local_responder_implements_provider_interface():
    assert issubclass(LocalKnowledgeResponder, ChatProvider)


@pytest.mark.asyncio
async def test_local_responder_returns_chat_response(tmp_path):
    knowledge_file = tmp_path / "knowledge.json"
    knowledge_file.write_text(json.dumps(VALID_KNOWLEDGE), encoding="utf-8")
    loader = KnowledgeLoader(knowledge_file)

    responder = LocalKnowledgeResponder(loader)
    request = ChatRequest(message="What time is check-out?")
    response = await responder.generate(request)

    assert isinstance(response, ChatResponse)
    assert "10:00" in response.answer
