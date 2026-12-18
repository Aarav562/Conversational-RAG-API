import re
import unicodedata
from datetime import UTC, datetime, timedelta
from typing import Literal
from uuid import UUID, uuid4

from email_validator import EmailNotValidError, validate_email
from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from app.booking_time import booking_date, booking_time, booking_zone, local_instant
from app.schemas import ChatResponse, NonEmptyText


class BookingFields(BaseModel):
    model_config = ConfigDict(extra="forbid")

    candidate_name: NonEmptyText | None = None
    email: NonEmptyText | None = None
    interview_date: NonEmptyText | None = None
    interview_time: NonEmptyText | None = None
    timezone: NonEmptyText | None = None


class BookingReview(BaseModel):
    name: str
    email: str
    scheduled_at: AwareDatetime
    timezone_name: str

    def summary(self) -> str:
        local = self.scheduled_at
        return (
            f"{self.name} ({self.email}) on {local:%Y-%m-%d} at {local:%H:%M} "
            f"in {self.timezone_name} ({local.isoformat()[-6:]})."
        )


class BookingDraft(BookingFields):
    id: UUID = Field(default_factory=uuid4)
    date_provided_at: AwareDatetime | None = None
    review: BookingReview | None = None
    saving: bool = False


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
        supplied["date_provided_at"] = datetime.now(UTC)
    return (draft or BookingDraft()).model_copy(update={**supplied, "review": None})


def validate_draft(draft: BookingDraft, now: datetime) -> BookingReview:
    if draft.interview_time and not draft.timezone:
        raise ValueError("Which timezone should I use? A city or UTC offset works.")
    zone = booking_zone(draft.timezone) if draft.timezone else None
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
    reference = (
        draft.date_provided_at.astimezone(zone[1] if zone else UTC).date()
        if draft.date_provided_at
        else None
    )
    day = booking_date(draft.interview_date, reference)
    if day < (now - timedelta(hours=14)).date():
        raise ValueError("That date has passed. What future date works for you?")
    if not draft.interview_time:
        raise ValueError("What time would you like for your interview?")
    assert zone is not None
    zone_name, tz = zone
    try:
        scheduled = local_instant(day, booking_time(draft.interview_time), tz)
    except OverflowError:
        raise ValueError("Please provide a valid future interview date.") from None
    if scheduled.astimezone(UTC) <= now:
        raise ValueError(
            "That interview time has passed. What future date and time work for you?"
        )
    return BookingReview(
        name=name, email=email, scheduled_at=scheduled, timezone_name=zone_name
    )


def prepare_review(draft: BookingDraft) -> tuple[BookingDraft, ChatResponse]:
    try:
        review = validate_draft(draft, datetime.now(UTC))
    except ValueError as exc:
        return draft.model_copy(update={"review": None}), ChatResponse(
            answer=str(exc), booking_status="collecting"
        )
    answer = f"Please review your interview details. {review.summary()} Reply 'confirm' to book, send a correction, or reply 'cancel'."
    return draft.model_copy(update={"review": review}), ChatResponse(
        answer=answer, booking_status="awaiting_confirmation"
    )
