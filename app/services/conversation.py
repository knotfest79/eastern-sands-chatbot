
"""Standalone conversational responses for Eastern Sands Motel."""

import json
import logging
import re
import unicodedata
from pathlib import Path

logger = logging.getLogger(__name__)

KNOWLEDGE_PATH = (
    Path(__file__).resolve().parents[1]
    / "knowledge"
    / "conversational_knowledge.json"
)


def normalize_message(message: str) -> str:
    """Normalize casual conversational phrases safely."""
    message = unicodedata.normalize("NFKC", message)
    message = message.casefold()
    message = message.replace("’", "'")
    message = message.replace("'", "")
    message = re.sub(r"[,.!?]+", " ", message)
    return " ".join(message.split())


def load_conversational_responses(
    path: Path = KNOWLEDGE_PATH,
) -> dict[str, tuple[str, ...]]:
    """Load optional conversational knowledge without breaking the API."""

    try:
        with path.open(encoding="utf-8") as handle:
            data = json.load(handle)

        if not isinstance(data, dict):
            raise ValueError("Expected a JSON object.")

        intents = data.get("intents")

        if not isinstance(intents, list):
            raise ValueError("Expected an intents list.")

        responses = {}

        for intent in intents:
            if not isinstance(intent, dict):
                raise ValueError("Invalid conversational intent.")

            # Avoid intercepting ambiguous replies such as
            # "yes", "sure" or "okay" during a booking enquiry.
            if intent.get("id") == "acknowledgement":
                continue

            patterns = intent.get("patterns")
            answers = intent.get("responses")

            if not isinstance(patterns, list):
                raise ValueError("Invalid conversational patterns.")

            if not isinstance(answers, list) or not answers:
                raise ValueError("Invalid conversational responses.")

            if not all(
                isinstance(answer, str) and answer.strip()
                for answer in answers
            ):
                raise ValueError("Invalid response text.")

            for pattern in patterns:
                if not isinstance(pattern, str):
                    raise ValueError("Invalid conversational pattern.")

                normalized = normalize_message(pattern)

                if not normalized:
                    continue

                responses.setdefault(
                    normalized,
                    tuple(answer.strip() for answer in answers),
                )

        logger.info(
            "Loaded %s conversational patterns.",
            len(responses),
        )

        return responses

    except (OSError, ValueError, TypeError) as exc:
        logger.warning(
            "Conversational knowledge unavailable. "
            "Continuing with existing chatbot provider: %s",
            exc,
        )

        return {}


class ConversationService:
    """Recognize standalone conversational messages."""

    def __init__(self) -> None:
        self._responses = load_conversational_responses()

    def get_response(self, message: str) -> str | None:
        normalized = normalize_message(message)

        responses = self._responses.get(normalized)

        if not responses:
            return None

        return responses[0]
