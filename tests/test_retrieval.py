"""End-to-end semantic retrieval tests against the real knowledge files.

These tests prove the local responder answers natural-language paraphrases
(not just hardcoded questions) from the motel knowledge and the
client-confirmed FAQ, and that only genuinely unsupported questions fall back
to the "contact the motel to confirm" response.
"""

from pathlib import Path

import pytest

from app.knowledge.loader import KnowledgeLoader
from app.providers.local import LocalKnowledgeResponder
from app.schemas.chat import ChatRequest

REPO_ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def responder() -> LocalKnowledgeResponder:
    loader = KnowledgeLoader(
        knowledge_file=REPO_ROOT / "app/knowledge/eastern_sands.json",
        faq_file=REPO_ROOT / "app/knowledge/ES_FAQ_Database.json",
    )
    return LocalKnowledgeResponder(loader)


async def _ask(responder: LocalKnowledgeResponder, message: str) -> str:
    response = await responder.generate(
        ChatRequest(message=message, )
    )
    return response.answer


@pytest.mark.parametrize(
    "question",
    [
        "Where are you?",
        "What is the motel address?",
        "Where is Eastern Sands?",
        "Where is the motel located?",
        "Where are you located?",
        "What is your location?",
        "Can you tell me where the motel is?",
        "What address should I put in my GPS?",
    ],
)
@pytest.mark.asyncio
async def test_location_paraphrases(responder, question):
    answer = await _ask(responder, question)
    assert "Bellerine" in answer


@pytest.mark.parametrize(
    "question",
    [
        "Do you have parking?",
        "Is parking available?",
        "Where can I park my car?",
        "Is there free parking?",
        "Can I park my car at the motel?",
    ],
)
@pytest.mark.asyncio
async def test_parking_paraphrases(responder, question):
    answer = await _ask(responder, question)
    assert "parking" in answer.lower()


@pytest.mark.parametrize(
    "question",
    [
        "Do I need to leave a deposit?",
        "Is there a bond?",
        "Do you hold security money?",
        "Is there a damage deposit?",
        "What is the bond amount?",
    ],
)
@pytest.mark.asyncio
async def test_bond_paraphrases(responder, question):
    answer = await _ask(responder, question)
    assert "$200" in answer


@pytest.mark.parametrize(
    "question",
    ["When is check-in?", "What time is check-in?", "When can we check in?"],
)
@pytest.mark.asyncio
async def test_check_in_time_paraphrases(responder, question):
    answer = await _ask(responder, question)
    assert "2:00" in answer


@pytest.mark.asyncio
async def test_check_out_time(responder):
    assert "10:00" in (await _ask(responder, "What time do we have to leave?")) or "10 am" in (
        await _ask(responder, "What time do we have to leave?")
    )


@pytest.mark.parametrize("question", ["Is wifi free?", "Do you have wifi?"])
@pytest.mark.asyncio
async def test_wifi_paraphrases(responder, question):
    answer = (await _ask(responder, question)).lower()
    assert "wifi" in answer or "wi-fi" in answer


@pytest.mark.asyncio
async def test_internet_connectivity(responder):
    assert "internet" in (await _ask(responder, "Can I get internet in my room?")).lower()


@pytest.mark.asyncio
async def test_smart_tv(responder):
    assert "smart" in (await _ask(responder, "Do you have smart TVs?")).lower()


@pytest.mark.parametrize("question", ["What amenities are in the rooms?", "Is there a microwave?"])
@pytest.mark.asyncio
async def test_room_amenities(responder, question):
    assert "mini fridge" in (await _ask(responder, question)).lower()


@pytest.mark.parametrize(
    "question",
    ["Can I bring my dog?", "Are animals allowed?", "Is the motel pet friendly?"],
)
@pytest.mark.asyncio
async def test_pet_policy_paraphrases(responder, question):
    assert "pet" in (await _ask(responder, question)).lower()
    assert "no" in (await _ask(responder, question)).lower()


@pytest.mark.parametrize(
    "question",
    [
        "Do you have wheelchair access?",
        "Are rooms accessible for disabled guests?",
        "Do you have disability access?",
    ],
)
@pytest.mark.asyncio
async def test_accessibility_paraphrases(responder, question):
    assert "disability-accessible" in (await _ask(responder, question)).lower()


@pytest.mark.asyncio
async def test_phone_number(responder):
    assert "5221 5577" in await _ask(responder, "What is your phone number?")


@pytest.mark.parametrize("question", ["What's your email?", "Can I email the motel?"])
@pytest.mark.asyncio
async def test_email_paraphrases(responder, question):
    assert "easternsands1@gmail.com" in (await _ask(responder, question)).lower()


@pytest.mark.parametrize(
    "question",
    [
        "How do I book a room?",
        "Can I reserve a room?",
        "Can I book a room online?",
    ],
)
@pytest.mark.asyncio
async def test_booking_paraphrases(responder, question):
    assert "book online" in (await _ask(responder, question)).lower()


@pytest.mark.parametrize(
    "question", ["Can I cancel my booking?", "What is your cancellation policy?"]
)
@pytest.mark.asyncio
async def test_cancellation_paraphrases(responder, question):
    assert "72 hours" in (await _ask(responder, question)).lower()


@pytest.mark.parametrize(
    ("question", "expected_room"),
    [
        ("Which room fits four people?", "Standard Family Room – Queen"),
        ("Which room can hold 4 people?", "Standard Family Room – Queen"),
        ("Which room sleeps five?", "Family Bay View"),
        ("Which room can hold five guests?", "Family Bay View"),
        ("How many people can the deluxe bay view hold?", "Deluxe Bay View"),
        ("Tell me about the Standard room.", "Standard"),
    ],
)
@pytest.mark.asyncio
async def test_room_capacity_questions(responder, question, expected_room):
    answer = await _ask(responder, question)
    assert expected_room in answer


@pytest.mark.parametrize(
    "question",
    [
        "What's near the motel?",
        "Is there anything to do nearby?",
        "What can I do near the motel?",
        "Are there beaches close?",
        "What is close to the motel?",
    ],
)
@pytest.mark.asyncio
async def test_nearby_paraphrases(responder, question):
    assert "Eastern Beach" in (await _ask(responder, question))


@pytest.mark.asyncio
async def test_public_transport(responder):
    assert "bus" in (await _ask(responder, "Is there a bus into town?")).lower()


@pytest.mark.asyncio
async def test_breakfast(responder):
    assert "not available" in (await _ask(responder, "Is breakfast served?")).lower()


@pytest.mark.asyncio
async def test_restaurant(responder):
    assert "walking distance" in (await _ask(responder, "Do you have a restaurant?")).lower()


@pytest.mark.parametrize("question", ["Does the motel have a lift?", "Is there an elevator?"])
@pytest.mark.asyncio
async def test_lift_paraphrases(responder, question):
    answer = await _ask(responder, question)
    assert "does not have a lift" in answer.lower()


@pytest.mark.asyncio
async def test_single_storey_question(responder):
    assert "two-storey" in (await _ask(responder, "Is the motel a single-storey building?")).lower()


@pytest.mark.asyncio
async def test_ground_floor_rooms(responder):
    assert "Deluxe Bay View" in (await _ask(responder, "Which rooms are on the ground floor?"))


@pytest.mark.asyncio
async def test_room_types_match_confirmed_concierge_information(responder):
    answer = await _ask(responder, "What types of rooms do you offer?")
    assert "eight room types" in answer.lower()
    assert "Deluxe Bay View Queen" in answer


@pytest.mark.asyncio
async def test_smoking_policy_matches_confirmed_concierge_information(responder):
    answer = await _ask(responder, "Can I smoke in my room?")
    assert "$100" in answer
    assert "balcony" in answer.lower()


@pytest.mark.asyncio
async def test_visitor_policy_matches_confirmed_concierge_information(responder):
    answer = await _ask(responder, "Can my friend visit my room?")
    assert "registered with Reception" in answer


@pytest.mark.parametrize(
    "question",
    ["Are kids allowed?", "Do you have cots for babies?", "Can we bring our toddler?"],
)
@pytest.mark.asyncio
async def test_children_policy(responder, question):
    assert "Children of all ages" in await _ask(responder, question)


@pytest.mark.asyncio
async def test_room_count(responder):
    assert "25" in await _ask(responder, "How many rooms do you have?")


@pytest.mark.asyncio
async def test_conflicting_reception_hours_require_staff(responder):
    response = await responder.generate(
        ChatRequest(message="What are your reception hours?", )
    )
    assert response.requires_staff_contact is True
    assert "differ" in response.answer.lower()
    assert "03 5221 5577" in response.answer


@pytest.mark.asyncio
async def test_confirmed_check_in_information_matches_concierge_information(responder):
    """The check-in response remains aligned with the confirmed concierge data."""
    answer = await _ask(responder, "When is check-in?")
    assert "2:00 pm" in answer
    assert "9:30 pm" in answer


@pytest.mark.parametrize(
    "question",
    [
        "Is there a casino?",
        "Does the motel have a casino?",
        "Do you have a swimming pool?",
        "Is there a spa?",
        "Do you have a helipad?",
        "Can I book a hot-air balloon ride?",
        "Do you have casino table games?",
        "Do you have luggage storage?",
    ],
)
@pytest.mark.asyncio
async def test_unsupported_questions_fall_back(responder, question):
    response = await responder.generate(
        ChatRequest(message=question, )
    )
    assert response.requires_staff_contact is True
    assert "not been confirmed" in response.answer.lower()
    assert "03 5221 5577" in response.answer


@pytest.mark.asyncio
async def test_live_availability_still_handled_dynamically(responder):
    response = await responder.generate(
        ChatRequest(message="Do you have any rooms available this weekend?")
    )
    assert "availab" in response.answer.lower() or "book" in response.answer.lower()
    assert response.booking_url


@pytest.mark.asyncio
async def test_dynamic_price_still_handled_dynamically(responder):
    response = await responder.generate(
        ChatRequest(message="How much does a room cost per night?", )
    )
    assert "can't guarantee" in response.answer or "not a guaranteed" in response.answer
    assert response.booking_url
