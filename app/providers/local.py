from app.knowledge.loader import KnowledgeLoader
from app.knowledge.retrieval import KnowledgeChunk, KnowledgeIndex, build_knowledge_chunks
from app.schemas.chat import ChatRequest, ChatResponse
from app.providers.base import ChatProvider


class LocalKnowledgeResponder(ChatProvider):
    """Deterministic, knowledge-only chat responder (no LLM required).

    Answers a guest question by running a semantic retrieval across every chunk
    derived from the motel knowledge file and the client-confirmed FAQ file.
    Only genuine operational rules (live availability, dynamic pricing) are
    handled outside the retrieval index; everything else is answered from the
    retrieved knowledge.
    """

    SOURCE = "eastern_sands_knowledge"

    def __init__(self, loader: KnowledgeLoader) -> None:
        self._knowledge = loader.knowledge()
        self._faq = loader.faq()
        self._index = KnowledgeIndex(
            build_knowledge_chunks(self._knowledge, self._faq)
        )

    async def generate(self, request: ChatRequest) -> ChatResponse:
        message = request.message.strip()

        if self._match_availability(message):
            return self._availability_response()

        if self._match_price(message):
            return self._price_response()

        hits = self._index.search(message)
        if not hits:
            return self._unknown_response()

        return self._chunk_response(hits[0].chunk)

    # -- Operational rules (not knowledge lookups) --------------------------

    def _match_availability(self, message: str) -> bool:
        lower = message.lower()
        # Only treat "available" as a live-availability question when there is
        # a booking/timing cue or an explicit room-availability phrase, so
        # knowledge questions such as "Is parking available?" or "Which rooms
        # are available on the ground floor?" are not diverted to the dynamic
        # availability answer.
        if any(k in lower for k in (
            "vacanc", "is there a room", "have a room", "has a room",
            "room free", "rooms free", "any rooms left",
        )):
            return True
        if any(k in lower for k in ("available", "availability")):
            if any(k in lower for k in (
                "tonight", "today", "tomorrow", "weekend", "this week",
                "this month", "next week", "next month", "book", "booked",
                "booking", "reservation", "stay", "staying", "night", "date",
                "arrive", "arrival", "accommodat", "bed",
            )):
                return True
            if "room available" in lower or "rooms available" in lower:
                if any(k in lower for k in ("on the", "floor", "ground")):
                    return False
                return True
        # A booking question tied to a specific time ("Can I book a room this
        # Friday?") is asking about live availability even when it does not use
        # the word "available".
        if any(k in lower for k in (
            "tonight", "today", "tomorrow", "weekend", "this week", "next week",
            "this month", "next month", "monday", "tuesday", "wednesday",
            "thursday", "friday", "saturday", "sunday",
        )):
            if any(k in lower for k in (
                "book", "booked", "booking", "reservation", "reserve", "room",
                "stay", "staying", "night", "vacanc", "available",
            )):
                return True
        return False

    def _match_price(self, message: str) -> bool:
        return any(k in message.lower() for k in (
            "price", "cost", "rate", "how much", "per night", "charge",
            "what does it cost", "cheap", "expensive", "tariff"))

    # -- Response builders ---------------------------------------------------

    def _chunk_response(self, chunk: KnowledgeChunk) -> ChatResponse:
        return ChatResponse(
            answer=chunk.answer,
            source=self.SOURCE,
            requires_staff_contact=chunk.requires_staff_contact,
            booking_url=chunk.booking_url or self._knowledge.property.booking_url,
        )

    def _unknown_response(self) -> ChatResponse:
        phone = self._knowledge.property.phone
        return ChatResponse(
            answer=(
                f"This information has not been confirmed. Please contact "
                f"Eastern Sands Motel directly on {phone}."
            ),
            source=self.SOURCE,
            requires_staff_contact=True,
            booking_url=None,
        )

    def _price_response(self) -> ChatResponse:
        knowledge = self._knowledge
        answer = (
            "Rates are dynamic and change on the booking system, so I can't guarantee "
            "a current nightly price. For today's rate or any specific night, check the "
            "official booking page: " + knowledge.property.booking_url
        )
        return ChatResponse(
            answer=answer,
            source=self.SOURCE,
            requires_staff_contact=False,
            booking_url=knowledge.property.booking_url,
        )

    def _availability_response(self) -> ChatResponse:
        knowledge = self._knowledge
        answer = (
            "Availability changes in real time, so I can't guarantee a room is free. "
            "Please check the official booking page for live availability and to book: "
            + knowledge.property.booking_url
        )
        return ChatResponse(
            answer=answer,
            source=self.SOURCE,
            requires_staff_contact=False,
            booking_url=knowledge.property.booking_url,
        )