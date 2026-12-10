import json
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from app.knowledge.loader import KnowledgeLoader, KnowledgeError
from app.providers.local import LocalKnowledgeResponder
from app.providers.prompt import build_system_prompt
from app.schemas.chat import ChatRequest
from app.schemas.knowledge import FAQEntry
from app.services.chat import build_chat_service
from app.core.config import Settings
from app.main import app
from tests.test_knowledge import VALID_KNOWLEDGE

REPO_ROOT = Path(__file__).resolve().parents[1]

VALID_FAQ = [
    {"question": "Does the motel have a lift?", "answer": "No lift; stairs only."},
    {"question": "Is parking available for guests?", "answer": "Free on-site parking, 1 spot per room."},
    {"question": "Can I check-in early?", "answer": "Early check-in on request, subject to availability."},
    {"question": "How much is the bond?", "answer": "A $200 refundable security bond is required at check-in."},
    {"question": "What rooms are available on the ground floor?", "answer": "Only deluxe bay-view rooms."},
]


def _write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data), encoding="utf-8")


def _make_loader(tmp_path, faq_data=None, faq_file: Path | None = None):
    knowledge_file = tmp_path / "knowledge.json"
    _write_json(knowledge_file, VALID_KNOWLEDGE)
    if faq_file is None:
        faq_file = tmp_path / "faq.json"
        _write_json(faq_file, faq_data if faq_data is not None else VALID_FAQ)
    return KnowledgeLoader(knowledge_file, faq_file=faq_file)


def test_real_faq_file_loads_successfully():
    loader = KnowledgeLoader(
        knowledge_file=REPO_ROOT / "app/knowledge/eastern_sands.json",
        faq_file=REPO_ROOT / "app/knowledge/ES_FAQ_Database.json",
    )
    faq = loader.faq()
    assert len(faq) == 22
    assert all(entry.question and entry.answer for entry in faq)
    assert all(isinstance(entry, FAQEntry) for entry in faq)


def test_existing_eastern_sands_knowledge_still_loads_with_faq(tmp_path):
    loader = _make_loader(tmp_path, VALID_FAQ)
    knowledge = loader.knowledge()
    assert knowledge.property.name == "Eastern Sands Motel"
    assert knowledge.knowledge_version == "1.1.0"
    assert len(loader.faq()) == len(VALID_FAQ)


def test_real_eastern_sands_file_still_loads_with_faq():
    loader = KnowledgeLoader(
        knowledge_file=REPO_ROOT / "app/knowledge/eastern_sands.json",
        faq_file=REPO_ROOT / "app/knowledge/ES_FAQ_Database.json",
    )
    assert loader.knowledge().property.name == "Eastern Sands Motel"
    assert loader.knowledge().property.phone == "03 5221 5577"


def test_faq_available_to_local_responder(tmp_path):
    loader = _make_loader(tmp_path, VALID_FAQ)
    responder = LocalKnowledgeResponder(loader)
    assert len(responder._faq) == len(VALID_FAQ)


@pytest.mark.asyncio
async def test_paraphrased_faq_question_gets_faq_answer(tmp_path):
    loader = _make_loader(tmp_path, VALID_FAQ)
    responder = LocalKnowledgeResponder(loader)

    response = await responder.generate(
        ChatRequest(message="Do you have a lift?")
    )
    assert "No lift" in response.answer

    response = await responder.generate(
        ChatRequest(message="Is parking available?")
    )
    assert "Free on-site parking" in response.answer

    response = await responder.generate(
        ChatRequest(message="Can I check in early?")
    )
    assert "Early check-in" in response.answer


@pytest.mark.asyncio
async def test_faq_rules_answered_when_json_is_authoritative_for_live_data(tmp_path):
    loader = _make_loader(tmp_path, VALID_FAQ)
    responder = LocalKnowledgeResponder(loader)

    response = await responder.generate(
        ChatRequest(message="Do you have any rooms available this weekend?")
    )
    assert "can't guarantee" in response.answer or "not a guaranteed" in response.answer


def test_missing_faq_file_handled_safely(tmp_path):
    loader = _make_loader(tmp_path, faq_file=tmp_path / "missing_faq.json")
    assert loader.faq() == []
    assert loader.knowledge().property.name == "Eastern Sands Motel"


def test_invalid_json_faq_handled_safely(tmp_path):
    faq_file = tmp_path / "faq.json"
    faq_file.write_text("{ this is not valid json", encoding="utf-8")
    loader = _make_loader(tmp_path, faq_file=faq_file)
    assert loader.faq() == []
    assert loader.knowledge().property.name == "Eastern Sands Motel"


def test_non_array_faq_handled_safely(tmp_path):
    faq_file = tmp_path / "faq.json"
    _write_json(faq_file, {"not": "an array"})
    loader = _make_loader(tmp_path, faq_file=faq_file)
    assert loader.faq() == []
    assert loader.knowledge().property.name == "Eastern Sands Motel"


def test_malformed_faq_entries_are_skipped(tmp_path):
    mixed = [
        {"question": "Valid one?", "answer": "A valid answer."},
        {"question": "Missing answer"},
        {"answer": "Missing question"},
        {"question": "", "answer": "Empty question"},
        "not an object",
        {"question": 123, "answer": "Non-string question"},
    ]
    faq_file = tmp_path / "faq.json"
    _write_json(faq_file, mixed)
    loader = _make_loader(tmp_path, faq_file=faq_file)
    assert len(loader.faq()) == 1
    assert loader.faq()[0].question == "Valid one?"
    assert loader.knowledge().property.name == "Eastern Sands Motel"


@pytest.mark.asyncio
async def test_faq_matching_from_verified_file_not_hardcoded(tmp_path):
    faq_file = tmp_path / "faq.json"
    _write_json(
        faq_file,
        [{"question": "Unique topic XYZ?", "answer": "Verified unique answer ABC."}],
    )
    loader = _make_loader(tmp_path, faq_file=faq_file)
    responder = LocalKnowledgeResponder(loader)

    response = await responder.generate(
        ChatRequest(message="Tell me about topic xyz")
    )
    assert "Verified unique answer ABC" in response.answer
    assert "XYZ" not in ("DOI NOT HARDCODE",)


@pytest.mark.asyncio
async def test_api_chat_uses_faq_knowledge(tmp_path):
    knowledge_file = tmp_path / "knowledge.json"
    _write_json(knowledge_file, VALID_KNOWLEDGE)
    faq_file = tmp_path / "faq.json"
    _write_json(faq_file, VALID_FAQ)
    app.state.knowledge_loader = KnowledgeLoader(
        knowledge_file, faq_file=faq_file
    )

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.post(
            "/api/v1/chat",
            json={"message": "Do you have a lift?"},
        )

    assert response.status_code == 200
    data = response.json()
    assert "No lift" in data["answer"]
    assert data["requires_staff_contact"] is False


def test_llm_prompt_contains_faq_section(tmp_path):
    loader = _make_loader(tmp_path, VALID_FAQ)
    prompt = build_system_prompt(loader.knowledge(), faq=loader.faq())
    assert "VERIFIED FAQ ANSWERS" in prompt
    assert "Does the motel have a lift?" in prompt
    assert "No lift; stairs only." in prompt


def test_llm_provider_receives_faq_from_loader(tmp_path):
    loader = _make_loader(tmp_path, VALID_FAQ)
    settings = Settings(chat_mode="llm", llm_provider="openai", openai_api_key="sk-test")
    service = build_chat_service(loader, settings)
    assert len(service._provider._faq) == len(VALID_FAQ)


def test_faq_prompt_keeps_knowledge_priority_rules(tmp_path):
    loader = _make_loader(tmp_path, VALID_FAQ)
    faq_prompt = build_system_prompt(loader.knowledge(), faq=loader.faq())
    assert "03 5221 5577" in faq_prompt
    assert "bookus.direct" in faq_prompt
    assert faq_prompt.index("APPROVED MOTEL INFORMATION") < faq_prompt.index(
        "VERIFIED FAQ ANSWERS"
    )
    assert faq_prompt.index("VERIFIED FAQ ANSWERS") < faq_prompt.index("RULES")
    assert "takes priority" in faq_prompt
