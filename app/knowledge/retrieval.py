"""Meaning-based knowledge retrieval for the Eastern Sands chatbot.

The module converts the nested motel knowledge file and the client-confirmed
FAQ file into a set of searchable natural-language knowledge chunks, then
answers a guest question by ranking every chunk with a small vector-space
retrieval model (weighted term overlap with character-bigram similarity for
spelling tolerance). It works fully offline in the default local chat mode:

  question
    -> normalise / expand vocabulary
    -> semantic search across all knowledge chunks
    -> retrieve the top relevant chunks above a confidence threshold
    -> respond from the retrieved knowledge

Client-confirmed FAQ chunks carry a higher source priority than the older
knowledge file, so the confirmed answer wins when the two sources overlap.
No embedding service or ML model download is required.
"""

from __future__ import annotations

import math
import re
import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from typing import Iterable, Sequence

from app.schemas.knowledge import FAQEntry, MotelKnowledge

PRIORITY_FAQ = 0
PRIORITY_KNOWLEDGE = 1

SOURCE_FAQ = "faq"
SOURCE_KNOWLEDGE = "knowledge"

# Extra score added to client-confirmed FAQ chunks so the verified answer wins
# when it is as relevant as (or almost as relevant as) the older knowledge.
_FAQ_BOOST = 0.04

# A client-confirmed FAQ answer wins when it is nearly as relevant as the best
# general knowledge answer (its raw relevance is within this window). This is
# a priority preference, not a threshold: irrelevant FAQ chunks still lose.
_FAQ_PREFERENCE_WINDOW = 0.05

# Extra score for a chunk when every token of its entity name (for example a
# specific room's name) appears in the question, preferring the specific
# entity chunk over a generic overview of the same subject.
_ENTITY_BOOST = 0.10

# Topic (intent) agreement. A chunk carries topic labels describing what it is
# about; the query is classified into the same topic vocabulary. A chunk that
# covers the detected topic is rewarded, while a chunk that is confidently
# about a different topic is penalised, so incidental word overlap (for example
# "our rooms" inside the Wi-Fi answer) cannot hijack a room-type question.
# The boost is deliberately small: it re-orders genuinely matching chunks but
# cannot lift a weak match over the relevance threshold on its own.
_TOPIC_BOOST = 0.05
_TOPIC_MISMATCH_PENALTY = 0.20

# Preference for the general room overview over a specific room when the
# question is about rooms in general and does not mention the specific room's
# distinguishing attributes. Chunks tagged with these topics describe one room's
# particular attributes rather than rooms as a category.
_SPECIFICITY_PENALTY = 0.08
_ROOM_SPECIFIC_TOPICS = frozenset({"capacity", "family", "features"})

# Relevance threshold: queries scoring below this are treated as not covered
# by the knowledge base and trigger the fallback "unknown" response.
_RETRIEVAL_THRESHOLD = 0.20

# Scoring weights: how much each signal contributes to a chunk's relevance.
# Coverage measures how much of the question the chunk's vocabulary explains;
# cosine adds the vector-space similarity; fuzzy adds tolerance for spelling
# and morphological variants that light stemming does not unify.
_COVERAGE_WEIGHT = 0.55
_COSINE_WEIGHT = 0.35
_FUZZY_WEIGHT = 0.10
_ALIAS_WEIGHT = 0.7
_CUE_WEIGHT = 0.4

_STOPWORDS = frozenset({
    "a", "an", "the", "is", "are", "was", "were", "am", "be", "been", "being",
    "do", "does", "did", "done", "can", "could", "will", "would", "shall",
    "should", "may", "might", "must", "i", "you", "we", "he", "she", "it",
    "they", "me", "us", "my", "your", "our", "their", "his", "her", "its",
    "what", "when", "which", "who", "whom", "whose", "why", "how",
    "where",
    "much", "many", "of", "in", "on", "at", "to", "for", "from", "with", "by",
    "about", "and", "or", "but", "if", "as", "into", "onto", "upon", "until",
    "since", "via", "than", "then", "there", "here", "this", "that",
    "these", "those", "please", "have", "has", "had", "get", "got", "some",
    "any", "all", "too", "also", "very", "just", "only", "even", "well", "oh",
    "yes", "no", "not", "are", "will",
})

_NUMBER_WORDS = {
    "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
    "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
}

# Normalised versions of common compound phrases so "check-in style" wording
# always produces the same tokens whether the guest or the knowledge uses it.
_COMPOUNDS = (
    ("check-in", "check_in"),
    ("check in", "check_in"),
    ("checkin", "check_in"),
    ("check-out", "check_out"),
    ("check out", "check_out"),
    ("checkout", "check_out"),
    ("wi-fi", "wifi"),
    ("wi fi", "wifi"),
    ("smart tv", "smart_tv"),
    ("smart tvs", "smart_tv"),
)

# Small vocabulary bridge for word families that light stemming cannot unify
# (e.g. "cancel" vs "cancellation", "dog" vs "pet", "wifi" vs "internet").
# This is a compact complement to the vector-space ranking, not a lookup table
# of curated questions.
_QUERY_ALIASES: dict[str, tuple[str, ...]] = {
    "cancel": ("cancel", "cancellation", "cancellations"),
    "cancellation": ("cancel", "cancellation", "cancellations"),
    "cancellations": ("cancel", "cancellation", "cancellations"),
    "book": ("book", "booking", "bookings", "reserve", "reservation"),
    "booking": ("book", "booking", "bookings", "reserve", "reservation"),
    "reserve": ("book", "booking", "bookings", "reserve", "reservation"),
    "reservation": ("book", "booking", "bookings", "reserve", "reservation"),
    "arrive": ("arrive", "arrival", "check_in"),
    "arrival": ("arrive", "arrival", "check_in"),
    "depart": ("depart", "departure", "leave", "check_out"),
    "departure": ("depart", "departure", "leave", "check_out"),
    "leave": ("leave", "depart", "departure", "check_out"),
    "wifi": ("wifi", "wireless", "internet"),
    "wireless": ("wifi", "wireless", "internet"),
    "internet": ("wifi", "wireless", "internet"),
    "tv": ("tv", "television", "tvs"),
    "television": ("tv", "television", "tvs"),
    "phone": ("phone", "telephone", "call"),
    "telephone": ("phone", "telephone", "call"),
    "lift": ("lift", "elevator", "stairs"),
    "elevator": ("lift", "elevator", "stairs"),
    "stairs": ("lift", "elevator", "stairs"),
    "refund": ("refund", "refundable"),
    "refundable": ("refund", "refundable"),
    "people": ("people", "person", "guest", "guests"),
    "person": ("people", "person", "guest", "guests"),
    "kid": ("children", "child", "kid", "kids"),
    "kids": ("children", "child", "kid", "kids"),
    "children": ("children", "child", "kid", "kids"),
    "child": ("children", "child", "kid", "kids"),
    "baby": ("baby", "babies", "children", "child", "kid", "kids"),
    "babies": ("baby", "babies", "children", "child", "kid", "kids"),
    "cot": ("cot", "cots", "baby", "babies", "children", "child"),
    "cots": ("cot", "cots", "baby", "babies", "children", "child"),
    "toddler": ("toddler", "toddlers", "children", "child", "baby", "babies"),
    "toddlers": ("toddler", "toddlers", "children", "child", "baby", "babies"),
    "near": ("near", "nearby", "close"),
    "nearby": ("near", "nearby", "close"),
    "close": ("near", "nearby", "close"),
    "around": ("near", "nearby", "close"),
    "car": ("car", "park", "parking"),
    "deposit": ("deposit", "bond", "security"),
    "bond": ("deposit", "bond", "security"),
    "security": ("deposit", "bond", "security"),
    "money": ("deposit", "bond", "security"),
    "wheelchair": (
        "wheelchair", "accessible", "accessibility", "disabled", "disability",
    ),
    "accessible": (
        "wheelchair", "accessible", "accessibility", "disabled", "disability",
    ),
    "accessibility": (
        "wheelchair", "accessible", "accessibility", "disabled", "disability",
    ),
    "disabled": (
        "wheelchair", "accessible", "accessibility", "disabled", "disability",
    ),
    "disability": (
        "wheelchair", "accessible", "accessibility", "disabled", "disability",
    ),
}

# Wh-word cues expand an otherwise empty query into knowledge vocabulary.
# The expansion terms are deliberately weighted lower than the real words so a
# "where is the beach?" question still favours the beach knowledge chunk.
# When the query is made up of cue words alone ("where are you?"), the cue
# terms are the whole question and carry full weight.
_CUE_EXPANSION: dict[str, tuple[str, ...]] = {
    "where": ("address", "location", "located", "place"),
    "when": ("time",),
    "many": ("count", "number", "total"),
}

# Topic vocabulary shared by query classification and chunk labelling. Each
# topic is a group of stemmed cue words that signal the subject of a question.
# This is a compact, generic bridge between the words a guest uses and the
# subject a chunk is about, not a table of curated questions. A query is
# classified by which cue groups it touches; a chunk is labelled with the
# group(s) it belongs to. Topic agreement then adjusts relevance so that a
# question about room types cannot be answered by a chunk about Wi-Fi merely
# because that chunk contains the words "rooms" and "available".
_TOPIC_CUES: dict[str, tuple[str, ...]] = {
    "room_types": (
        "room", "type", "kind", "categor", "option", "offer", "accommod",
        "availab", "available",
    ),
    "amenities": (
        "amenit", "facilit", "fridge", "microwave", "micro", "toaster",
        "kettle", "iron", "television", "toiletri", "hair", "coffee",
        "smart_tv", "biscuit", "dvd", "hookup",
    ),
    "wifi": ("wifi", "wireless", "internet", "connect"),
    "features": ("balcon", "bay", "view", "feature"),
    "floor": ("ground", "floor", "storey", "stair", "lift", "elevator"),
    "family": ("family", "famili", "kids", "child", "children", "toddler",
               "baby", "babies"),
    "capacity": ("sleep", "fit", "fits", "hold", "person", "people", "guest",
                 "capacity", "accommod"),
    "parking": ("park", "car", "vehicle"),
    "booking": ("book", "reserv", "reservation", "cancel", "cancell"),
    "cancellation": ("cancel", "cancell", "cancellation"),
    "pricing": ("price", "rate", "cost", "tariff", "charge", "cheap",
                "expensive", "pay", "payment", "currency", "per_night"),
    "contact": ("phone", "telephone", "email", "call", "number", "contact"),
    "location": ("address", "located", "location", "street", "city",
                 "postcode", "gps", "where"),
    "policy": ("deposit", "bond", "security", "policy", "pet", "dog", "cat",
               "animal", "smoke", "smoking", "visitor", "visit", "friend", "age", "cot", "cots"),
    "accessibility": ("wheelchair", "accessib", "disabl", "disability"),
    "times": ("checkin", "check_in", "checkout", "check_out", "arriv",
              "depart", "leave", "early", "late", "reception", "hour"),
    "food": ("breakfast", "meal", "lunch", "dinner", "restaurant", "eat",
             "food", "cafe", "caf", "bar"),
    "nearby": ("near", "nearby", "beach", "attraction", "transport",
               "distance", "walk", "close", "bus", "activity", "carousel",
               "museum", "garden"),
    "availability": (
        "tonight", "today", "tomorrow", "weekend", "vacanc", "booked",
        "friday", "saturday", "sunday", "monday", "tuesday", "wednesday",
        "thursday", "date",
    ),
}

# Subject keywords used to label FAQ chunks from their (confirmed) question.
# Unlike the query classifier this picks the single subject each confirmed
# question is really about, so a FAQ question that merely mentions "rooms" is
# not labelled as room-type knowledge.
_FAQ_TOPIC_KEYWORDS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("floor", ("ground floor", "lift", "storey", "stairs")),
    ("parking", ("park",)),
    ("times", ("check-in", "check in", "check-out", "check out", "early", "late")),
    ("food", ("breakfast", "meal")),
    ("wifi", ("wi-fi", "wi fi", "wifi", "internet", "wireless")),
    ("amenities", ("amenit", "smart_tv", "smart tv", "smart", "fridge",
                   "microwave", "toiletri", "iron", "kettle")),
    ("policy", ("bond", "deposit", "security", "pet", "animal", "smok", "visitor", "friend")),
    ("cancellation", ("cancell", "cancel")),
    ("contact", ("email", "phone", "telephone")),
    ("accessibility", ("disability", "accessible", "wheelchair")),
    ("booking", ("book", "reserve")),
)


@dataclass
class KnowledgeChunk:
    """One searchable piece of motel knowledge with the answer it backs."""

    id: str
    text: str
    answer: str
    source: str
    priority: int
    requires_staff_contact: bool = False
    booking_url: str | None = None
    aliases: tuple[str, ...] = ()
    boost_tokens: tuple[str, ...] = ()
    topics: tuple[str, ...] = ()

    def tokens(self) -> set[str]:
        out = _tokens(self.text)
        for alias in self.aliases:
            out |= _tokens(alias)
        return out


@dataclass
class RetrievalHit:
    chunk: KnowledgeChunk
    score: float


# -- Text normalisation -----------------------------------------------------


def _normalise(text: str) -> str:
    text = unicodedata.normalize("NFKC", text)
    text = text.lower()
    text = text.replace("&", " and ")
    for src, dst in _COMPOUNDS:
        text = text.replace(src, " " + dst + " ")
    text = re.sub(r"[^a-z0-9]+", " ", text)
    return text


def _stem(word: str) -> str:
    if len(word) <= 3:
        return word
    if word.endswith("ies") and len(word) > 4:
        return word[:-3] + "y"
    for suffix in ("ing", "ed", "es", "s"):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: -len(suffix)]
    if word.endswith("e") and len(word) >= 5:
        return word[:-1]
    return word


def _tokens(text: str) -> set[str]:
    words = _normalise(text).split()
    tokens: set[str] = set()
    for word in words:
        word = _NUMBER_WORDS.get(word, word)
        if word in _STOPWORDS or (len(word) < 2 and not word.isdigit()):
            continue
        tokens.add(_stem(word))
    return tokens


def _query_weights(text: str) -> dict[str, float]:
    """Return weighted query tokens (real words, aliases, wh-word cues)."""
    words = _normalise(text).split()
    base: set[str] = set()
    for word in words:
        word = _NUMBER_WORDS.get(word, word)
        if word in _STOPWORDS or (len(word) < 2 and not word.isdigit()):
            continue
        base.add(_stem(word))

    weights: dict[str, float] = {token: 1.0 for token in base}

    for word in words:
        for alias in _QUERY_ALIASES.get(word, ()):
            token = _stem(_NUMBER_WORDS.get(alias, alias))
            if token not in weights:
                weights[token] = _ALIAS_WEIGHT

    raw_words: set[str] = set(words)
    cue_weight = _CUE_WEIGHT if base else 1.0
    for cue, targets in _CUE_EXPANSION.items():
        if cue in raw_words:
            for target in targets:
                token = _stem(target)
                if token not in weights:
                    weights[token] = cue_weight

    return weights


def _query_topics(text: str) -> dict[str, float]:
    """Classify a guest question into weighted topic labels.

    Returns a mapping of topic name to the number of distinct cue words the
    question touches. A question about several subjects produces several
    entries, so topic agreement can be partial rather than all-or-nothing.
    """
    words = _normalise(text).split()
    stems: set[str] = set()
    for word in words:
        word = _NUMBER_WORDS.get(word, word)
        if word in _STOPWORDS or (len(word) < 2 and not word.isdigit()):
            continue
        stems.add(_stem(word))
        for alias in _QUERY_ALIASES.get(word, ()):
            token = _stem(_NUMBER_WORDS.get(alias, alias))
            if token not in _STOPWORDS:
                stems.add(token)

    topics: dict[str, float] = {}
    for topic, cues in _TOPIC_CUES.items():
        matched = stems & {_stem(cue) for cue in cues}
        if matched:
            topics[topic] = float(len(matched))
    return topics


def _faq_topics(question: str) -> tuple[str, ...]:
    """Label a confirmed FAQ chunk with the subject of its own question."""
    normalised = _normalise(question)
    topics: list[str] = []
    for topic, keywords in _FAQ_TOPIC_KEYWORDS:
        if any(keyword in normalised for keyword in keywords):
            topics.append(topic)
    return tuple(topics)


def _char_bigrams(tokens: Iterable[str]) -> set[str]:
    bigrams: set[str] = set()
    for token in tokens:
        lower = token.lower()
        for i in range(len(lower) - 1):
            bigrams.add(lower[i:i + 2])
    return bigrams


def _dice(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return (2 * len(left & right)) / (len(left) + len(right))


# -- Chunk construction -----------------------------------------------------


def _join_parts(parts: Iterable[str]) -> str:
    return ", ".join(part for part in parts if part)


def _beds_answer(room) -> str:
    if not room.beds:
        return room.bed_configuration_note or "Bed configuration not listed."
    parts = []
    for bed in room.beds:
        plural = "beds" if bed.quantity > 1 else "bed"
        parts.append(f"{bed.quantity} {bed.type} {plural}")
    return "Beds: " + ", ".join(parts) + "."


def _beds_text(room) -> str:
    if not room.beds:
        return room.bed_configuration_note or "bed configuration not listed"
    return ", ".join(
        f"{bed.quantity} {bed.type} bed{'s' if bed.quantity > 1 else ''}"
        for bed in room.beds
    )


def _knowledge_chunks(knowledge: MotelKnowledge) -> list[KnowledgeChunk]:
    prop = knowledge.property
    stay = knowledge.stay_information
    amen = knowledge.property_amenities_and_services
    nearby = knowledge.location_and_nearby
    rates = knowledge.rate_information
    addr = prop.address
    phone = prop.phone
    url = prop.booking_url

    chunks: list[KnowledgeChunk] = []

    chunks.append(KnowledgeChunk(
        id="address-location",
        text=(
            f"{prop.name} is located at {addr.street}, {addr.city}, {addr.state} "
            f"{addr.postcode}, {addr.country}. The motel address is {addr.street}, "
            f"{addr.city}, {addr.state} {addr.postcode}. The motel location is in "
            f"the central part of {addr.city}, close to the waterfront."
        ),
        answer=(
            f"{prop.name} is located at {addr.street}, {addr.city}, {addr.state} "
            f"{addr.postcode}, {addr.country}."
        ),
        source=SOURCE_KNOWLEDGE,
        priority=PRIORITY_KNOWLEDGE,
        booking_url=url,
        topics=("location",),
    ))

    chunks.append(KnowledgeChunk(
        id="overview",
        text=(
            f"{prop.name} is a {prop.room_count}-room motel with "
            f"{_join_parts(prop.general_room_categories)} room categories. "
            f"{prop.description} {_join_parts(prop.room_options)}."
        ),
        answer=(
            f"{prop.name} has {prop.room_count} rooms across "
            f"{_join_parts(prop.general_room_categories)} categories. "
            f"{prop.description}"
        ),
        source=SOURCE_KNOWLEDGE,
        priority=PRIORITY_KNOWLEDGE,
        booking_url=url,
        topics=("summary",),
    ))

    chunks.append(KnowledgeChunk(
        id="contact-phone",
        text=(
            f"Contact phone number for {prop.name}: {phone}. Guests can call "
            f"{phone} for bookings and enquiries."
        ),
        answer=f"You can call Eastern Sands Motel on {phone}.",
        source=SOURCE_KNOWLEDGE,
        priority=PRIORITY_KNOWLEDGE,
        booking_url=url,
        topics=("contact",),
    ))

    additional = _join_parts(prop.additional_contact_emails)
    chunks.append(KnowledgeChunk(
        id="contact-email",
        text=(
            f"Contact email: the official website lists {additional} while the "
            f"direct-booking page lists {prop.email}. These contact email "
            f"addresses differ. Please call {phone} to confirm the correct email."
        ),
        answer=(
            f"The motel's official website ({additional}) and the direct-booking "
            f"page ({prop.email}) list different email addresses. Please call "
            f"{phone} to confirm the correct contact email."
        ),
        source=SOURCE_KNOWLEDGE,
        priority=PRIORITY_KNOWLEDGE,
        requires_staff_contact=True,
        booking_url=url,
        topics=("contact",),
    ))

    chunks.append(KnowledgeChunk(
        id="website",
        text=(
            f"The motel has an official website and a direct online booking page. "
            f"Guests can visit the website or book directly online."
        ),
        answer=f"The official website is {prop.website} and you can book online at {url}.",
        source=SOURCE_KNOWLEDGE,
        priority=PRIORITY_KNOWLEDGE,
        booking_url=url,
        topics=("booking",),
    ))

    periods = "; ".join(
        f"{entry.period} {entry.opens} to {entry.closes}"
        for entry in stay.reception_hours
    )
    chunks.append(KnowledgeChunk(
        id="reception-hours",
        text=(
            f"Reception opening hours: the official contact page states opening "
            f"time from {stay.official_website_opening_hours}, while the "
            f"direct-booking page lists {periods}. These sources differ. Please "
            f"call {phone} to confirm current reception hours."
        ),
        answer=(
            f"The official contact page lists opening time from "
            f"{stay.official_website_opening_hours} while the direct-booking page "
            f"lists {periods}. These differ. Please call {phone} to confirm "
            f"reception availability."
        ),
        source=SOURCE_KNOWLEDGE,
        priority=PRIORITY_KNOWLEDGE,
        requires_staff_contact=True,
        booking_url=url,
        topics=("times",),
    ))

    chunks.append(KnowledgeChunk(
        id="check-in",
        text=(
            f"Check-in time at {prop.name} is from {stay.check_in_from}"
            f"{f' until {stay.check_in_until}' if stay.check_in_until else ''}. "
            f"Guests can arrive and check in from {stay.check_in_from}."
        ),
        answer=(
            f"Check-in is from {stay.check_in_from}"
            f"{f' until {stay.check_in_until}' if stay.check_in_until else ''}."
        ),
        source=SOURCE_KNOWLEDGE,
        priority=PRIORITY_KNOWLEDGE,
        booking_url=url,
        topics=("times",),
    ))

    chunks.append(KnowledgeChunk(
        id="check-out",
        text=(
            f"Check-out time at {prop.name} is before {stay.check_out_before}. "
            f"Guests leave the room by {stay.check_out_before} on the day they "
            f"depart."
        ),
        answer=f"Check-out is before {stay.check_out_before}.",
        source=SOURCE_KNOWLEDGE,
        priority=PRIORITY_KNOWLEDGE,
        booking_url=url,
        topics=("times",),
    ))

    chunks.append(KnowledgeChunk(
        id="children",
        text=(
            f"Children policy: {stay.children_policy} {stay.children_rates} "
            f"Children, babies and toddlers of all ages are welcome."
        ),
        answer=f"{stay.children_policy} {stay.children_rates}",
        source=SOURCE_KNOWLEDGE,
        priority=PRIORITY_KNOWLEDGE,
        booking_url=url,
        topics=("family", "policy"),
    ))

    chunks.append(KnowledgeChunk(
        id="pets",
        text=(
            f"Pet policy: {stay.pet_policy} Dogs, cats and other animals are "
            f"not allowed at {prop.name}."
        ),
        answer=f"Pet policy: {stay.pet_policy}",
        source=SOURCE_KNOWLEDGE,
        priority=PRIORITY_KNOWLEDGE,
        booking_url=url,
        topics=("policy",),
    ))

    chunks.append(KnowledgeChunk(
        id="amenities",
        text=(
            f"Amenities at {prop.name}: room facilities include "
            f"{_join_parts(prop.verified_room_facilities)}. Confirmed on-site "
            f"services include {_join_parts(amen.confirmed_from_official_website)}. "
            f"Services listed but to be confirmed with staff include "
            f"{_join_parts(amen.listed_but_confirmation_recommended)}."
        ),
        answer=(
            f"Confirmed on-site services include: "
            f"{_join_parts(amen.confirmed_from_official_website)}. Room "
            f"facilities include: {_join_parts(prop.verified_room_facilities)}. "
            f"Services listed but requiring confirmation: "
            f"{_join_parts(amen.listed_but_confirmation_recommended)}."
        ),
        source=SOURCE_KNOWLEDGE,
        priority=PRIORITY_KNOWLEDGE,
        booking_url=url,
        topics=("amenities", "wifi"),
    ))

    restaurant = amen.restaurant
    if restaurant is not None:
        chunks.append(KnowledgeChunk(
            id="restaurant",
            text=(
                f"On-site venue: {restaurant.name}. {restaurant.website_description_summary} "
                f"The restaurant's current operation requires confirmation, so call {phone}."
            ),
            answer=(
                f"The on-site venue is {restaurant.name}. "
                f"{restaurant.website_description_summary} Its current operation "
                f"requires confirmation, so please check with the motel."
            ),
            source=SOURCE_KNOWLEDGE,
            priority=PRIORITY_KNOWLEDGE,
            requires_staff_contact=True,
            booking_url=url,
            topics=("food",),
        ))

    attractions = _join_parts(nearby.nearby_attractions)
    activities = _join_parts(nearby.nearby_activities)
    transport = _join_parts(nearby.transport_information)
    chunks.append(KnowledgeChunk(
        id="nearby",
        text=(
            f"Nearby, guests will find: {attractions}. Things to do include "
            f"{activities}. Transport: {transport}. The motel is close to many "
            f"{addr.city} attractions and within walking distance of the "
            f"{addr.city} waterfront."
        ),
        answer=(
            f"Nearby attractions include: {attractions}. Popular activities "
            f"include: {activities}. Transport: {transport}."
        ),
        source=SOURCE_KNOWLEDGE,
        priority=PRIORITY_KNOWLEDGE,
        booking_url=url,
        topics=("nearby",),
    ))

    # General distance overview
    distances = "; ".join(
        f"{claim.place} about {claim.approximate_distance_metres} metres away"
        for claim in nearby.website_distance_claims
    )

    chunks.append(KnowledgeChunk(
        id="distances",
        text=f"Distance from {prop.name}: {distances}.",
        answer=f"{distances}.",
        source=SOURCE_KNOWLEDGE,
        priority=PRIORITY_KNOWLEDGE,
        booking_url=url,
        topics=("nearby",),
    ))

    # Individual distance answers
    for index, claim in enumerate(nearby.website_distance_claims):
        place = claim.place
        distance = claim.approximate_distance_metres

        chunks.append(KnowledgeChunk(
            id=f"distance-{index}",
            text=(
                f"Distance from {prop.name} to {place}. "
                f"How far is {place} from the motel? "
                f"{place} is approximately {distance} metres away."
            ),
            answer=(
                f"{place} is approximately {distance} metres "
                f"from {prop.name}."
            ),
            source=SOURCE_KNOWLEDGE,
            priority=PRIORITY_KNOWLEDGE,
            booking_url=url,
            aliases=(
                f"distance to {place}",
                f"how far is {place}",
                f"how close is {place}",
            ),
            boost_tokens=tuple(sorted(_tokens(place))),
            topics=("nearby",),
        ))


    room_type_names = prop.room_type_names or [room.name for room in knowledge.rooms]
    room_names = _join_parts(room_type_names)
    chunks.append(KnowledgeChunk(
        id="rooms-overview",
        text=(
            f"Room types, kinds of rooms and room options available at "
            f"{prop.name}: {room_names}. "
            f"The motel offers {len(room_type_names)} room types and "
            f"{prop.room_count} rooms in total, in "
            f"{_join_parts(prop.general_room_categories)} categories."
        ),
        answer=(
            f"The motel offers {len(room_type_names)} room types with "
            f"{prop.room_count} rooms in total: {room_names}. Ask me about a "
            f"specific room for guest capacity and beds."
        ),
        source=SOURCE_KNOWLEDGE,
        priority=PRIORITY_KNOWLEDGE,
        booking_url=url,
        topics=("room_types",),
    ))

    for room in knowledge.rooms:
        room_topics = ["room_types", "capacity"]
        lower_name = room.name.lower()
        lower_features = " ".join(room.verified_features).lower()
        if any(k in lower_name for k in ("family",)):
            room_topics.append("family")
        if any(k in lower_features for k in ("view", "balcony")):
            room_topics.append("features")
        chunks.append(KnowledgeChunk(
            id=f"room-{room.id}",
            text=(
                f"{room.name} rooms at {prop.name} accommodate up to "
                f"{room.maximum_guests} guests. Beds: {_beds_text(room)}. "
                f"Features: {_join_parts(room.verified_features) or 'not listed'}."
            ),
            answer=(
                f"{room.name}: up to {room.maximum_guests} guests. "
                f"{_beds_answer(room)} Features: "
                f"{_join_parts(room.verified_features) or 'not listed'}."
            ),
            source=SOURCE_KNOWLEDGE,
            priority=PRIORITY_KNOWLEDGE,
            booking_url=url,
            boost_tokens=tuple(sorted(_tokens(room.name))),
            topics=tuple(room_topics),
        ))

    chunks.append(KnowledgeChunk(
        id="booking",
        text=(
            f"To book a room at {prop.name}, {rates.booking_instruction} Guests "
            f"can book online to reserve a room, and a phone number is requested "
            f"when booking."
        ),
        answer=(
            f"You can book online at {url}. Current prices and availability are "
            f"shown on the booking page. You'll be asked for a phone number when booking."
        ),
        source=SOURCE_KNOWLEDGE,
        priority=PRIORITY_KNOWLEDGE,
        booking_url=url,
        topics=("booking",),
    ))

    chunks.append(KnowledgeChunk(
        id="cancellation",
        text=(
            f"Cancellation policy at {prop.name}: {rates.observed_cancellation_summary} "
            f"{rates.cancellation_warning}"
        ),
        answer=f"{rates.observed_cancellation_summary} {rates.cancellation_warning}",
        source=SOURCE_KNOWLEDGE,
        priority=PRIORITY_KNOWLEDGE,
        booking_url=url,
        topics=("cancellation", "booking"),
    ))

    return chunks


def build_knowledge_chunks(
    knowledge: MotelKnowledge,
    faq: Sequence[FAQEntry] | None = None,
) -> list[KnowledgeChunk]:
    """Turn the validated knowledge and FAQ into searchable chunks."""
    chunks: list[KnowledgeChunk] = []
    for index, entry in enumerate(faq or []):
        if not entry.question.strip() or not entry.answer.strip():
            continue
        # The email FAQ is about the email address, not the motel's physical
        # address; drop the bare "address" label so a "what is the motel
        # address?" question is not pulled toward it.
        question = entry.question.replace("email address", "email")
        # Restate the confirmed parking answer with guest vocabulary so
        # "can I park my car?" finds it.
        if "parking" in entry.question:
            question += " Guests can park a car at the motel."
        chunks.append(KnowledgeChunk(
            id=f"faq-{index}",
            text=f"{question} {entry.answer}",
            answer=entry.answer,
            source=SOURCE_FAQ,
            priority=PRIORITY_FAQ,
            booking_url=knowledge.property.booking_url,
            topics=_faq_topics(entry.question),
        ))
    chunks.extend(_knowledge_chunks(knowledge))
    return chunks


# -- Index / retrieval ------------------------------------------------------


class KnowledgeIndex:
    """Ranking index over knowledge chunks using a small vector-space model."""

    def __init__(
        self,
        chunks: Sequence[KnowledgeChunk],
        threshold: float = _RETRIEVAL_THRESHOLD,
    ) -> None:
        self.chunks = tuple(chunks)
        self.threshold = threshold

        tokenized = [chunk.tokens() for chunk in self.chunks]
        document_frequency: Counter[str] = Counter()
        for tokens in tokenized:
            document_frequency.update(tokens)

        count = len(self.chunks)
        self._idf = {
            token: math.log((count + 1) / (frequency + 1)) + 1
            for token, frequency in document_frequency.items()
        }
        self._fallback_idf = math.log(count + 2) + 1

        self._vectors: list[dict[str, float]] = []
        self._norms: list[float] = []
        for tokens in tokenized:
            vector = {token: self._idf[token] for token in tokens}
            self._vectors.append(vector)
            norm = math.sqrt(sum(value * value for value in vector.values())) or 1.0
            self._norms.append(norm)

    def search(self, query: str, k: int = 5) -> list[RetrievalHit]:
        """Return the best matching chunks above the relevance threshold."""
        if not query or not query.strip():
            return []

        weights = _query_weights(query)
        if not weights:
            return []

        # Classify the question's topic(s). A question can touch more than one
        # subject; the share of the detected topic a chunk covers, and whether
        # it is confidently about a different subject, decide the topic term.
        query_topics = _query_topics(query)
        topic_total = sum(query_topics.values())
        dominant_topic = (
            max(query_topics, key=query_topics.get) if query_topics else None
        )
        topic_confidence = (
            query_topics[dominant_topic] / topic_total if dominant_topic else 0.0
        )

        query_vector = {
            token: weight * self._idf.get(token, self._fallback_idf)
            for token, weight in weights.items()
        }
        query_norm = math.sqrt(
            sum(weight * weight for weight in query_vector.values())
        ) or 1.0
        total_weight = sum(query_vector.values()) or 1.0
        base_tokens = _tokens(query)

        hits: list[tuple[KnowledgeChunk, float, float, bool]] = []
        for index, chunk in enumerate(self.chunks):
            vector = self._vectors[index]

            matched = [token for token in weights if token in vector]
            matched_weight = sum(query_vector[token] for token in matched)
            coverage = matched_weight / total_weight

            dot = sum(
                query_vector[token] * vector[token] for token in matched
            )
            cosine = dot / (query_norm * self._norms[index])

            unmatched = [token for token in weights if token not in vector]
            fuzzy_weight = self._fuzzy_match_weight(unmatched, index)
            fuzzy_coverage = fuzzy_weight / total_weight

            raw = (
                _COVERAGE_WEIGHT * coverage
                + _COSINE_WEIGHT * cosine
                + _FUZZY_WEIGHT * fuzzy_coverage
            )
            score = raw
            if chunk.priority == PRIORITY_FAQ:
                score += _FAQ_BOOST
            entity_named = bool(
                chunk.boost_tokens
                and base_tokens
                and set(chunk.boost_tokens) <= base_tokens
            )
            if entity_named:
                score += _ENTITY_BOOST

            # Topic agreement: reward chunks that cover the question's subject
            # and penalise chunks that are confidently about a different one.
            # Untagged chunks stay neutral.
            topic_relevant = True
            if query_topics and chunk.topics:
                covered = sum(query_topics.get(topic, 0.0) for topic in chunk.topics)
                topic_relevant = covered > 0.0
                if covered > 0.0:
                    score += _TOPIC_BOOST * (covered / topic_total)
                else:
                    score -= _TOPIC_MISMATCH_PENALTY * topic_confidence

            # A general "what rooms do you have?" question should be answered by
            # the room-type overview, not by one specific room that happens to
            # share the word "room". Only applies when the question asks about
            # rooms as a category (no capacity/family/feature cue) and the room
            # is not named explicitly.
            if (
                not entity_named
                and "room_types" in query_topics
                and not (_ROOM_SPECIFIC_TOPICS & set(query_topics))
                and "room_types" in chunk.topics
                and _ROOM_SPECIFIC_TOPICS & set(chunk.topics)
            ):
                score -= _SPECIFICITY_PENALTY

            if score >= self.threshold:
                hits.append((chunk, raw, score, topic_relevant))

        hits.sort(key=lambda item: item[2], reverse=True)

        # Client-confirmed answers are a preference: when the best FAQ is
        # almost as relevant as the best overall answer, the FAQ wins even if
        # the general knowledge scored a little higher. This only re-ranks hits
        # already above threshold, and only when the FAQ is topically relevant,
        # so a weak lexical match cannot override the correct subject.
        best_score = max(item[2] for item in hits) if hits else 0.0
        best_faq = max(
            (item for item in hits if item[0].priority == PRIORITY_FAQ),
            key=lambda item: item[2],
            default=None,
        )
        if (
            best_faq is not None
            and best_faq[3]
            and best_faq[2] >= best_score - _FAQ_PREFERENCE_WINDOW
        ):
            hits = [best_faq] + [item for item in hits if item is not best_faq]

        return [
            RetrievalHit(chunk=chunk, score=score)
            for chunk, _raw, score, _relevant in hits[:k]
        ]

    def _fuzzy_match_weight(
        self, unmatched: list[str], chunk_index: int
    ) -> float:
        """Credit toward the query weight for tokens that look like a chunk
        token (character-bigram overlap), handling typos and word variants."""
        chunk_tokens = list(self._vectors[chunk_index].keys())
        fuzzy_weight = 0.0
        for token in unmatched:
            token_bigrams = _char_bigrams((token,))
            best = 0.0
            for candidate in chunk_tokens:
                similarity = _dice(token_bigrams, _char_bigrams((candidate,)))
                if similarity > best:
                    best = similarity
                    if best >= 0.75:
                        break
            if best >= 0.75:
                fuzzy_weight += (
                    self._fallback_idf
                    if token not in self._idf
                    else self._idf[token]
                )
        return fuzzy_weight
