import json
from pathlib import Path

import pytest
from httpx import ASGITransport, AsyncClient

from app.knowledge.loader import KnowledgeLoader, KnowledgeError
from app.schemas.knowledge import MotelKnowledge, KnowledgeStatus
from app.main import app


VALID_KNOWLEDGE = {
    "knowledge_version": "1.1.0",
    "last_updated": "2026-08-31",
    "property": {
        "name": "Eastern Sands Motel",
        "address": {
            "street": "1 Bellerine Street",
            "city": "Geelong",
            "state": "Victoria",
            "postcode": "3220",
            "country": "Australia",
        },
        "phone": "03 5221 5577",
        "email": "info@easternsandsmotel.com.au",
        "additional_contact_emails": ["easternsands1@gmail.com"],
        "website": "https://easternsandsmotel.com.au/",
        "booking_url": "https://easternsandsmotel.bookus.direct/",
        "description": "Eastern Sands Motel is located in central Geelong.",
        "room_count": 25,
        "general_room_categories": ["Standard", "Deluxe"],
        "verified_room_facilities": ["Air conditioning"],
        "room_options": ["Non-smoking rooms are available"],
    },
    "stay_information": {
        "check_in_from": "14:00",
        "check_out_before": "10:00",
        "reception_hours": [
            {"period": "morning", "opens": "10:00", "closes": "11:30"},
            {"period": "afternoon", "opens": "14:00", "closes": "20:30"},
        ],
        "guest_address_required_for_booking": False,
        "guest_phone_required_for_booking": True,
        "minimum_age_limit": None,
        "children_policy": "Children of all ages are allowed.",
        "children_rates": "Children aged 2 years and under can stay for free.",
        "pet_policy": "No pets allowed.",
        "official_website_opening_hours": "10:00 to 21:00",
        "hours_conflict_note": "The official contact page and booking page differ.",
    },
    "property_amenities_and_services": {
        "confirmed_from_official_website": ["Restaurant"],
        "listed_but_confirmation_recommended": ["Babysitting service"],
        "restaurant": {
            "name": "Malt Shovel Taphouse Geelong",
            "website_description_summary": "The on-site venue serves dinner.",
            "current_operation_requires_confirmation": True,
        },
    },
    "location_and_nearby": {
        "location_summary": "The property is in central Geelong.",
        "website_distance_claims": [
            {"place": "Shopping centres", "approximate_distance_metres": 100}
        ],
        "nearby_attractions": ["Eastern Beach Reserve"],
        "nearby_activities": ["Fishing"],
        "transport_information": ["Local bus routes serve central Geelong"],
    },
    "rooms": [
        {
            "id": "standard",
            "name": "Standard",
            "maximum_guests": 3,
            "beds": [
                {"type": "single", "quantity": 1},
                {"type": "queen", "quantity": 1},
            ],
            "verified_features": ["Cable TV"],
            "pricing": {
                "dynamic": True,
                "currency": "AUD",
                "observed_from_per_night": 145.0,
                "observed_for": {
                    "check_in": "2026-08-31",
                    "check_out": "2026-09-01",
                    "rooms": 1,
                    "adults": 1,
                    "children": 0,
                },
            },
        },
        {
            "id": "family-bay-view",
            "name": "Family Bay View",
            "maximum_guests": 5,
            "beds": [
                {"type": "single", "quantity": 3},
                {"type": "queen", "quantity": 1},
            ],
            "verified_features": ["Bay view", "Cable TV"],
            "pricing": {
                "dynamic": True,
                "currency": "AUD",
                "observed_from_per_night": 250.0,
                "observed_for": {
                    "check_in": "2026-08-31",
                    "check_out": "2026-09-01",
                    "rooms": 1,
                    "adults": 5,
                    "children": 0,
                },
            },
        }
    ],
    "rate_information": {
        "prices_are_dynamic": True,
        "availability_is_dynamic": True,
        "currency": "AUD",
        "booking_instruction": "Direct guests to the official booking URL.",
        "observed_cancellation_summary": "Free cancellation up to 1 day before arrival.",
        "cancellation_warning": "Cancellation conditions can vary by rate.",
    },
    "unconfirmed_information": ["Parking arrangements and charges"],
    "chatbot_rules": {
        "do_not_guarantee_availability": True,
        "do_not_guarantee_observed_prices": True,
        "do_not_complete_bookings": True,
        "current_booking_information_url": "https://easternsandsmotel.bookus.direct/",
        "unknown_information_response": "This information has not been confirmed.",
        "conflicting_information_response": "Please call the motel to confirm.",
    },
    "source_metadata": {
        "primary_source": "https://easternsandsmotel.bookus.direct/",
        "retrieved_on": "2026-08-31",
        "source_type": "public direct-booking page and official property website",
        "sources": [
            {
                "url": "https://easternsandsmotel.bookus.direct/",
                "used_for": ["Room names", "Booking policies"],
            }
        ],
        "known_conflicts": [
            "The booking page lists a different email to the official website."
        ],
        "notes": "Room prices are observed examples and are not permanent rates.",
    },
}


def _write_json(path: Path, data) -> None:
    path.write_text(json.dumps(data), encoding="utf-8")


def test_successful_loading(tmp_path):
    knowledge_file = tmp_path / "knowledge.json"
    _write_json(knowledge_file, VALID_KNOWLEDGE)

    loader = KnowledgeLoader(knowledge_file)
    knowledge = loader.knowledge()

    assert isinstance(knowledge, MotelKnowledge)
    assert knowledge.property.name == "Eastern Sands Motel"
    assert knowledge.knowledge_version == "1.1.0"
    assert knowledge.last_updated == "2026-08-31"


def test_missing_file_raises_clear_error(tmp_path):
    knowledge_file = tmp_path / "does_not_exist.json"

    with pytest.raises(KnowledgeError) as exc:
        KnowledgeLoader(knowledge_file)

    assert "not found" in str(exc.value)


def test_invalid_json_raises_clear_error(tmp_path):
    knowledge_file = tmp_path / "knowledge.json"
    knowledge_file.write_text("{ this is not valid json }", encoding="utf-8")

    with pytest.raises(KnowledgeError) as exc:
        KnowledgeLoader(knowledge_file)

    assert "invalid JSON" in str(exc.value)


def test_schema_validation_failure_raises_clear_error(tmp_path):
    knowledge_file = tmp_path / "knowledge.json"
    invalid = json.loads(json.dumps(VALID_KNOWLEDGE))
    del invalid["property"]

    _write_json(knowledge_file, invalid)

    with pytest.raises(KnowledgeError) as exc:
        KnowledgeLoader(knowledge_file)

    assert "failed schema validation" in str(exc.value)


def test_unknown_fields_are_not_silently_discarded(tmp_path):
    knowledge_file = tmp_path / "knowledge.json"
    with_extra = json.loads(json.dumps(VALID_KNOWLEDGE))
    with_extra["made_up_field"] = "should be rejected"

    _write_json(knowledge_file, with_extra)

    with pytest.raises(KnowledgeError) as exc:
        KnowledgeLoader(knowledge_file)

    assert "failed schema validation" in str(exc.value)


def test_status_returns_minimal_public_summary(tmp_path):
    knowledge_file = tmp_path / "knowledge.json"
    _write_json(knowledge_file, VALID_KNOWLEDGE)

    loader = KnowledgeLoader(knowledge_file)
    status = loader.status()

    assert isinstance(status, KnowledgeStatus)
    assert status.loaded is True
    assert status.motel_name == "Eastern Sands Motel"
    assert status.knowledge_version == "1.1.0"
    assert status.last_updated == "2026-08-31"


@pytest.mark.asyncio
async def test_knowledge_status_endpoint_reveals_only_summary(tmp_path):
    knowledge_file = tmp_path / "knowledge.json"
    _write_json(knowledge_file, VALID_KNOWLEDGE)

    loader = KnowledgeLoader(knowledge_file)
    app.state.knowledge_loader = loader

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/api/v1/knowledge/status")

    assert response.status_code == 200
    data = response.json()
    assert set(data.keys()) == {
        "loaded",
        "motel_name",
        "knowledge_version",
        "last_updated",
    }
    assert data["loaded"] is True
    assert data["motel_name"] == "Eastern Sands Motel"
    assert data["knowledge_version"] == "1.1.0"
    assert data["last_updated"] == "2026-08-31"


@pytest.mark.asyncio
async def test_knowledge_status_endpoint_does_not_leak_full_knowledge(tmp_path):
    knowledge_file = tmp_path / "knowledge.json"
    _write_json(knowledge_file, VALID_KNOWLEDGE)

    loader = KnowledgeLoader(knowledge_file)
    app.state.knowledge_loader = loader

    transport = ASGITransport(app=app)
    async with AsyncClient(transport=transport, base_url="http://test") as client:
        response = await client.get("/api/v1/knowledge/status")

    assert "rooms" not in response.text
    assert "email" not in response.text
    assert "unconfirmed_information" not in response.text
