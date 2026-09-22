import json
import logging
from pathlib import Path
from typing import Optional

from pydantic import ValidationError

from app.schemas.knowledge import FAQEntry
from app.schemas.knowledge import MotelKnowledge
from app.schemas.knowledge import KnowledgeStatus

logger = logging.getLogger(__name__)


class KnowledgeError(Exception):
    """Raised when motel knowledge cannot be loaded or validated."""


class KnowledgeLoader:
    """Loads and validates the Eastern Sands motel knowledge file once."""

    def __init__(
        self,
        knowledge_file: Path,
        faq_file: Optional[Path] = None,
    ) -> None:
        self._knowledge_file = knowledge_file
        self._faq_file = faq_file
        self._knowledge: Optional[MotelKnowledge] = None
        self._faq: list[FAQEntry] = []
        self.load()

    def load(self) -> None:
        """Load, parse and validate the motel knowledge and FAQ files."""
        self._load_knowledge()
        self._load_faq()

    def _load_knowledge(self) -> None:
        try:
            if not self._knowledge_file.exists():
                raise KnowledgeError(
                    f"Knowledge file not found: {self._knowledge_file}"
                )
            with self._knowledge_file.open(encoding="utf-8") as handle:
                raw = json.load(handle)
        except json.JSONDecodeError as exc:
            raise KnowledgeError(
                f"Knowledge file contains invalid JSON: {self._knowledge_file}: {exc}"
            ) from exc
        except OSError as exc:
            raise KnowledgeError(
                f"Could not read knowledge file {self._knowledge_file}: {exc}"
            ) from exc

        try:
            self._knowledge = MotelKnowledge.model_validate(raw)
        except ValidationError as exc:
            raise KnowledgeError(
                f"Knowledge file failed schema validation: {self._knowledge_file}: {exc}"
            ) from exc

    def _load_faq(self) -> None:
        """Load the verified FAQ file, skipping malformed entries safely.

        The FAQ profile is supplementary motel information. Any problem reading
        or validating it is logged and results in an empty FAQ list instead of
        crashing the API, so the primary knowledge remains available.
        """
        if self._faq_file is None:
            return
        try:
            if not self._faq_file.exists():
                raise KnowledgeError(
                    f"FAQ file not found: {self._faq_file}"
                )
            with self._faq_file.open(encoding="utf-8") as handle:
                raw = json.load(handle)
        except (KnowledgeError, json.JSONDecodeError, OSError) as exc:
            logger.warning("FAQ file could not be loaded, ignoring: %s", exc)
            return

        if not isinstance(raw, list):
            logger.warning(
                "FAQ file %s did not contain a JSON array, ignoring.", self._faq_file
            )
            return

        entries: list[FAQEntry] = []
        for index, item in enumerate(raw):
            if not isinstance(item, dict):
                logger.warning(
                    "Skipping FAQ entry %s in %s: not an object.", index, self._faq_file
                )
                continue
            try:
                entry = FAQEntry.model_validate(item)
            except ValidationError as exc:
                logger.warning(
                    "Skipping malformed FAQ entry %s in %s: %s",
                    index,
                    self._faq_file,
                    exc,
                )
                continue
            if entry.question.strip() and entry.answer.strip():
                entries.append(entry)
        self._faq = entries

    def knowledge(self) -> MotelKnowledge:
        """Return the validated motel knowledge."""
        if self._knowledge is None:
            raise KnowledgeError("Knowledge has not been loaded.")
        return self._knowledge

    def faq(self) -> list[FAQEntry]:
        """Return the validated verified FAQ entries."""
        return self._faq

    def status(self) -> KnowledgeStatus:
        """Return a minimal public status summary (no full knowledge exposure)."""
        knowledge = self.knowledge()
        return KnowledgeStatus(
            loaded=True,
            motel_name=knowledge.property.name,
            knowledge_version=knowledge.knowledge_version,
            last_updated=knowledge.last_updated,
        )