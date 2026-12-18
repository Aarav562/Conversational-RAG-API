import re
import unicodedata
from datetime import date, datetime, time
from typing import Literal
from uuid import UUID, uuid4

from email_validator import EmailNotValidError, validate_email
from pydantic import BaseModel, ConfigDict, Field, model_validator

from app.booking.time import booking_date, booking_time
from app.schemas import ChatResponse, NonEmptyText


class BookingFields(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidate_name: NonEmptyText | None = None
    email: NonEmptyText | None = None
    interview_date: NonEmptyText | None = None
    interview_time: NonEmptyText | None = None


class BookingReview(BaseModel):
    name: str
    email: str
    interview_date: date
    interview_time: time

    @model_validator(mode="before")
    @classmethod
    def read_legacy_review(cls, value: object) -> object:
        if isinstance(value, dict) and "scheduled_at" in value:
            value = value.copy()
            scheduled = datetime.fromisoformat(value.pop("scheduled_at"))
            value.pop("timezone_name", None)
            value["interview_date"] = scheduled.date()
            value["interview_time"] = scheduled.time()
        return value

    def summary(self) -> str:
        return f"{self.name} ({self.email}) on {self.interview_date:%Y-%m-%d} at {self.interview_time:%H:%M}."


class BookingDraft(BookingFields):
    id: UUID = Field(default_factory=uuid4)
    date_provided_at: date | None = None
    review: BookingReview | None = None
    saving: bool = False

    @model_validator(mode="before")
    @classmethod
    def read_legacy_draft(cls, value: object) -> object:
        if isinstance(value, dict):
            value = value.copy()
            value.pop("timezone", None)
            provided = value.get("date_provided_at")
            if isinstance(provided, str) and "T" in provided:
                value["date_provided_at"] = datetime.fromisoformat(provided).date()
        return value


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
    if "interview_date" in supplied:
        supplied["date_provided_at"] = date.today()
    return (draft or BookingDraft()).model_copy(update={**supplied, "review": None})


def validate_draft(draft: BookingDraft, now: datetime) -> BookingReview:
    name = draft.candidate_name
    if (
        not name
        or not any(c.isalpha() for c in name)
        or any(
            not (c.isalpha() or c in " .-'’" or unicodedata.category(c).startswith("M"))
            for c in name
        )
    ):
        raise ValueError("What name should I put on the interview booking?")
    if not draft.email:
        raise ValueError("What email address should I use for your interview?")
    try:
        email = validate_email(draft.email, check_deliverability=False).normalized
    except EmailNotValidError:
        raise ValueError(
            "Please provide a valid email address for your interview."
        ) from None
    if not draft.interview_date:
        raise ValueError("What date would you like for your interview?")
    day = booking_date(draft.interview_date, draft.date_provided_at)
    if day < now.date():
        raise ValueError("That date has passed. What future date works for you?")
    if not draft.interview_time:
        raise ValueError("What time would you like for your interview?")
    clock = booking_time(draft.interview_time)
    if datetime.combine(day, clock) <= now:
        raise ValueError(
            "That interview time has passed. What future date and time work for you?"
        )
    return BookingReview(
        name=name, email=email, interview_date=day, interview_time=clock
    )


def prepare_review(draft: BookingDraft) -> tuple[BookingDraft, ChatResponse]:
    try:
        review = validate_draft(draft, datetime.now())
    except ValueError as exc:
        return draft.model_copy(update={"review": None}), ChatResponse(
            answer=str(exc), booking_status="collecting"
        )
    answer = f"Please review your interview details. {review.summary()} Reply 'confirm' to book, send a correction, or reply 'cancel'."
    return draft.model_copy(update={"review": review}), ChatResponse(
        answer=answer, booking_status="awaiting_confirmation"
    )
