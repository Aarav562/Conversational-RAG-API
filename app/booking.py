import re
from typing import Literal
from uuid import UUID, uuid4

from pydantic import BaseModel, ConfigDict, Field

from app.schemas import ChatResponse, NonEmptyText


class BookingFields(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidate_name: NonEmptyText | None = None
    email: NonEmptyText | None = None
    interview_date: NonEmptyText | None = None
    interview_time: NonEmptyText | None = None
    timezone: NonEmptyText | None = None


class BookingDraft(BookingFields):
    id: UUID = Field(default_factory=uuid4)


class BookingIntent(BaseModel):
    model_config = ConfigDict(extra="forbid")

    intent: Literal["document", "booking"]
    fields: BookingFields = Field(default_factory=BookingFields)


def update_draft(
    draft: BookingDraft | None, fields: BookingFields, message: str
) -> BookingDraft:
    # Only the candidate's current words may add or replace a value.
    words = " ".join(message.split()).casefold()
    supplied = {
        key: value
        for key, value in fields.model_dump(exclude_none=True).items()
        if re.search(
            r"(?<!\w)" + re.escape(" ".join(value.split()).casefold()) + r"(?!\w)",
            words,
        )
    }
    return (draft or BookingDraft()).model_copy(update=supplied)


def collection_reply(draft: BookingDraft) -> ChatResponse:
    if draft.timezone and draft.timezone.casefold() in {
        "ist",
        "cst",
        "bst",
        "ast",
        "mst",
        "est",
        "pst",
        "cdt",
        "gst",
        "sst",
    }:
        answer = f"Which city or UTC offset do you mean by {draft.timezone}?"
    elif not draft.timezone and draft.interview_time:
        answer = "Which timezone should I use for that interview time? A city or UTC offset works."
    elif not draft.candidate_name:
        answer = "What name should I put on the interview booking?"
    elif not draft.email:
        answer = "What email address should I use for your interview?"
    elif not draft.interview_date:
        answer = "What date would you like for your interview?"
    elif not draft.interview_time:
        answer = "What time would you like for your interview?"
    else:
        answer = (
            f"Your interview draft is for {draft.candidate_name} ({draft.email}) "
            f"on {draft.interview_date} at {draft.interview_time} ({draft.timezone}). "
            "You can correct any of these details."
        )
    return ChatResponse(answer=answer, booking_status="collecting")
