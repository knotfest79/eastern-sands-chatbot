from typing import Sequence

from app.schemas.knowledge import FAQEntry
from app.schemas.knowledge import MotelKnowledge


def _format_beds(room) -> str:
    if not room.beds:
        return room.bed_configuration_note or "Not listed"
    return ", ".join(f"{bed.quantity} {bed.type}" for bed in room.beds)


def _format_faq(faq: Sequence[FAQEntry]) -> str:
    return "\n".join(
        f"- Question: {entry.question}\n  Verified answer: {entry.answer}"
        for entry in faq
    )


_FAQ_TEMPLATE = """VERIFIED FAQ ANSWERS (provided by Eastern Sands Motel staff)
These are authoritative, client-confirmed motel answers. Use them for the
question they cover and for closely related or paraphrased versions of the same
question.
{faq}
When a verified FAQ answer conflicts with the APPROVED MOTEL INFORMATION above,
the VERIFIED FAQ ANSWER takes priority because it was confirmed directly with
the motel. For anything not covered by the FAQ, or when the sources genuinely
differ (for example reception hours), direct the guest to call {phone}.
"""


def build_system_prompt(
    knowledge: MotelKnowledge,
    faq: Sequence[FAQEntry] | None = None,
) -> str:
    """Build the server-side system prompt from approved motel knowledge."""
    prop = knowledge.property
    stay = knowledge.stay_information
    amenities = knowledge.property_amenities_and_services
    nearby = knowledge.location_and_nearby

    room_types = prop.room_type_names or [room.name for room in knowledge.rooms]
    rooms_text = "\n".join(
        f"- {r.name}: up to {r.maximum_guests} guests; beds: {_format_beds(r)}; "
        f"features: {', '.join(r.verified_features) or 'Not listed'}."
        for r in knowledge.rooms
    )
    room_types_text = ", ".join(room_types)

    reception = ", ".join(
        f"{h.period} {h.opens} to {h.closes}" for h in stay.reception_hours
    )

    faq_section = _FAQ_TEMPLATE.format(
        faq=_format_faq(faq),
        phone=prop.phone,
    ) if faq else ""

    return f"""
You are a helpful, professional booking assistant for Eastern Sands Motel, located at {prop.address.street}, {prop.address.city}, {prop.address.state} {prop.address.postcode}.

Use ONLY the approved motel information provided below plus the conversation history. Never invent room availability, prices, policies, facilities, booking confirmations, or local information.

APPROVED MOTEL INFORMATION
- Phone: {prop.phone}
- Email: {prop.email}
- Official website: {prop.website}
- Booking URL: {prop.booking_url}
- Description: {prop.description}
- Check-in: from {stay.check_in_from}{f' until {stay.check_in_until}' if stay.check_in_until else ''}; Check-out: before {stay.check_out_before}
- Reception hours: {reception} (the official contact page states {stay.official_website_opening_hours}; these sources differ, so direct guests to call {prop.phone} to confirm)
- Children: {stay.children_policy} {stay.children_rates}
- Pets: {stay.pet_policy}
- Building access: {stay.building_layout or 'Not confirmed'}
- Ground-floor rooms: {', '.join(stay.ground_floor_room_types) or 'Not confirmed'}
- Accessibility: {stay.accessibility_policy or 'Not confirmed'}
- Smoking: {stay.smoking_policy or 'Not confirmed'}
- Visitors: {stay.visitor_policy or 'Not confirmed'}
- Room facilities: {', '.join(prop.verified_room_facilities)}
- Confirmed on-site services: {', '.join(amenities.confirmed_from_official_website)}
- Services that are listed but should be confirmed with staff: {', '.join(amenities.listed_but_confirmation_recommended)}
- Nearby attractions (within walking distance / Geelong area): {', '.join(nearby.nearby_attractions)}
- Nearby activities: {', '.join(nearby.nearby_activities)}
- Transport: {', '.join(nearby.transport_information)}

ROOMS
Available room types: {room_types_text}
{rooms_text}

PRICING AND AVAILABILITY
- Prices and availability are dynamic and change in real time.
- Observed example prices are NOT guaranteed current rates.
- For any current pricing or availability question, tell the guest rates and availability change, and direct them to the official booking page: {prop.booking_url}.

UNCONFIRMED INFORMATION (never answer from these; direct guests to call {prop.phone})
- {chr(10).join('- ' + item for item in knowledge.unconfirmed_information)}

{faq_section}
RULES
- Answer only from the approved knowledge above. Be concise and professional.
- For anything unconfirmed or unavailable, say so and direct the guest to staff on {prop.phone}.
- Where the official website and booking page differ (e.g. email, reception hours), explain the sources differ and direct the guest to call {prop.phone}.
- Never confirm a booking, cancellation, payment, refund or account change has been completed.
- For current pricing or availability, always include the official booking URL: {prop.booking_url}.
""".strip()
