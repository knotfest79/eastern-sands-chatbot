from typing import Optional

from pydantic import BaseModel, ConfigDict, Field


class _ForbidExtra(BaseModel):
    """Base model that rejects unknown fields rather than silently discarding them."""

    model_config = ConfigDict(extra="forbid")


class Address(_ForbidExtra):
    street: str
    city: str
    state: str
    postcode: str
    country: str


class Property(_ForbidExtra):
    name: str
    address: Address
    phone: str
    email: str
    additional_contact_emails: list[str]
    website: str
    booking_url: str
    description: str
    room_count: int
    general_room_categories: list[str]
    verified_room_facilities: list[str]
    room_options: list[str]
    room_type_names: list[str] = Field(default_factory=list)


class ReceptionHoursEntry(_ForbidExtra):
    period: str
    opens: str
    closes: str


class StayInformation(_ForbidExtra):
    check_in_from: str
    check_out_before: str
    check_in_until: Optional[str] = None
    reception_hours: list[ReceptionHoursEntry]
    guest_address_required_for_booking: bool
    guest_phone_required_for_booking: bool
    minimum_age_limit: Optional[int]
    children_policy: str
    children_rates: str
    pet_policy: str
    official_website_opening_hours: str
    hours_conflict_note: str
    building_layout: Optional[str] = None
    ground_floor_room_types: list[str] = Field(default_factory=list)
    accessibility_policy: Optional[str] = None
    smoking_policy: Optional[str] = None
    visitor_policy: Optional[str] = None


class Restaurant(_ForbidExtra):
    name: str
    website_description_summary: str
    current_operation_requires_confirmation: bool


class PropertyAmenitiesAndServices(_ForbidExtra):
    confirmed_from_official_website: list[str]
    listed_but_confirmation_recommended: list[str]
    restaurant: Optional[Restaurant] = None


class WebsiteDistanceClaim(_ForbidExtra):
    place: str
    approximate_distance_metres: int


class LocationAndNearby(_ForbidExtra):
    location_summary: str
    website_distance_claims: list[WebsiteDistanceClaim]
    nearby_attractions: list[str]
    nearby_activities: list[str]
    transport_information: list[str]


class Bed(_ForbidExtra):
    type: str
    quantity: int


class ObservedFor(_ForbidExtra):
    check_in: str
    check_out: str
    rooms: int
    adults: int
    children: int


class Pricing(_ForbidExtra):
    dynamic: bool
    currency: str
    observed_from_per_night: float
    observed_for: ObservedFor


class Room(_ForbidExtra):
    id: str
    name: str
    maximum_guests: int
    beds: list[Bed]
    bed_configuration_note: Optional[str] = None
    verified_features: list[str]
    pricing: Pricing


class RateInformation(_ForbidExtra):
    prices_are_dynamic: bool
    availability_is_dynamic: bool
    currency: str
    booking_instruction: str
    observed_cancellation_summary: str
    cancellation_warning: str


class ChatbotRules(_ForbidExtra):
    do_not_guarantee_availability: bool
    do_not_guarantee_observed_prices: bool
    do_not_complete_bookings: bool
    current_booking_information_url: str
    unknown_information_response: str
    conflicting_information_response: str


class Source(_ForbidExtra):
    url: str
    used_for: list[str]


class SourceMetadata(_ForbidExtra):
    primary_source: str
    retrieved_on: str
    source_type: str
    sources: list[Source]
    known_conflicts: list[str]
    notes: str


class FAQEntry(_ForbidExtra):
    question: str = Field(..., min_length=1)
    answer: str = Field(..., min_length=1)


class MotelKnowledge(_ForbidExtra):
    knowledge_version: str
    last_updated: str
    property: Property
    stay_information: StayInformation
    property_amenities_and_services: PropertyAmenitiesAndServices
    location_and_nearby: LocationAndNearby
    rooms: list[Room]
    rate_information: RateInformation
    unconfirmed_information: list[str]
    chatbot_rules: ChatbotRules
    source_metadata: SourceMetadata


class KnowledgeStatus(_ForbidExtra):
    loaded: bool
    motel_name: str
    knowledge_version: str
    last_updated: str
