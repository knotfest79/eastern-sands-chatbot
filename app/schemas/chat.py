from typing import Literal, Optional

from pydantic import BaseModel, ConfigDict, Field


class _ForbidExtra(BaseModel):
    model_config = ConfigDict(extra="forbid")


ChatRole = Literal["user", "assistant"]


class ChatMessage(_ForbidExtra):
    role: ChatRole
    content: str = Field(..., min_length=1, max_length=1000)


class ChatRequest(_ForbidExtra):
    message: str = Field(..., min_length=1, max_length=1000)
    conversation_history: list[ChatMessage] = Field(default_factory=list, max_length=10)


class ChatResponse(_ForbidExtra):
    answer: str
    source: str
    requires_staff_contact: bool
    booking_url: Optional[str] = None
