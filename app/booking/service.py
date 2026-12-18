from datetime import datetime

import asyncpg
from sqlalchemy import func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.ext.asyncio import AsyncEngine

from app.booking.models import BookingDraft, BookingReview, prepare_review
from app.chat.memory import ChatTurn, ConversationMemory, History, SessionConflict
from app.core.errors import DependencyUnavailable
from app.db.models import InterviewBooking
from app.schemas import ChatRequest, ChatResponse


async def persist_booking(
    database: AsyncEngine, session_id: str, draft: BookingDraft, review: BookingReview
) -> bool:
    try:
        async with database.begin() as connection:
            # Serialize recovery attempts, including a retry crossing the interview time.
            await connection.execute(
                select(func.pg_advisory_xact_lock(draft.id.int >> 65))
            )
            # A retry after a lost commit acknowledgement may arrive after the scheduled time.
            if (
                datetime.combine(review.interview_date, review.interview_time)
                <= datetime.now()
            ):
                return (
                    await connection.scalar(
                        select(InterviewBooking.id).where(
                            InterviewBooking.id == draft.id,
                            InterviewBooking.session_id == session_id,
                        )
                    )
                    is not None
                )
            statement = (
                insert(InterviewBooking)
                .values(
                    id=draft.id,
                    session_id=session_id,
                    candidate_name=review.name,
                    candidate_email=review.email,
                    interview_date=review.interview_date,
                    interview_time=review.interview_time,
                )
                .on_conflict_do_nothing(index_elements=[InterviewBooking.id])
            )
            await connection.execute(statement)
        return True
    except (
        SQLAlchemyError,
        asyncpg.PostgresError,
        asyncpg.InterfaceError,
        OSError,
        ValueError,
    ) as exc:
        raise DependencyUnavailable(
            "Could not verify the booking in PostgreSQL. Retry 'confirm' to finish."
        ) from exc


async def handle_booking_command(
    request: ChatRequest,
    history: History,
    memory: ConversationMemory,
    database: AsyncEngine,
) -> ChatResponse | None:
    command = " ".join(
        request.message.casefold().strip(" .!").replace(",", " ").split()
    )
    confirm = command in {
        "confirm",
        "confirm booking",
        "confirm the booking",
        "confirm my booking",
        "i confirm",
        "yes i confirm",
        "yes confirm",
        "yes please confirm",
    }
    cancel = command in {
        "cancel",
        "please cancel",
        "cancel booking",
        "cancel the booking",
        "cancel my interview",
        "cancel my booking",
        "never mind",
        "nevermind",
    }
    draft = history.booking
    last = history.turns[-1] if history.turns else None
    if (
        last
        and last.kind == "booking"
        and (draft and draft.review or last.booking_status == "confirmed")
    ):
        confirm |= command in {"yes", "yes please"}
        cancel |= command == "no"
    if not (confirm or cancel):
        if draft and draft.saving:
            raise SessionConflict(
                "A confirmation is in progress. Reply 'confirm' to recover its result."
            )
        return None
    if not draft:
        previous_turn = next(
            (turn for turn in reversed(history.turns) if turn.kind == "booking"), None
        )
        if previous_turn and previous_turn.booking_status in {"confirmed", "cancelled"}:
            if cancel and previous_turn.booking_status == "confirmed":
                return ChatResponse(
                    answer="Your interview booking is already confirmed. Only a pending draft can be cancelled here.",
                    booking_status="confirmed",
                )
            return ChatResponse(
                answer=previous_turn.answer, booking_status=previous_turn.booking_status
            )
        return ChatResponse(
            answer="There is no pending interview booking. Ask to book an interview to start."
        )
    if draft.saving and cancel:
        raise SessionConflict(
            "Confirmation has already started. Reply 'confirm' to check the saved result."
        )
    if cancel:
        response = ChatResponse(
            answer="Your interview draft has been cancelled.",
            booking_status="cancelled",
        )
    elif draft.review is None:
        # A legacy draft or an incomplete request must be reviewed before a later confirmation.
        draft, response = prepare_review(draft)
    else:
        if not draft.saving:
            try:
                history = await memory.reserve_confirmation(request.session_id, history)
            except SessionConflict:
                history = await memory.read(request.session_id)
                receipt = confirmed_receipt(history, draft)
                if receipt:
                    return receipt
                current = history.booking
                if (
                    not current
                    or not current.saving
                    or current.id != draft.id
                    or current.review != draft.review
                ):
                    raise
        review = draft.review
        if await persist_booking(database, request.session_id, draft, review):
            response = ChatResponse(
                answer=f"Interview booking confirmed. {review.summary()}",
                booking_status="confirmed",
            )
        else:
            draft = draft.model_copy(update={"review": None, "saving": False})
            response = ChatResponse(
                answer="That interview time has passed. Please choose a future date and time.",
                booking_status="collecting",
            )
    turn = ChatTurn(
        kind="booking",
        message=request.message,
        standalone_question=request.message,
        answer=response.answer,
        sources=[],
        booking_status=response.booking_status,
        booking_id=draft.id,
    )
    try:
        await memory.append(
            request.session_id,
            history,
            turn,
            booking=draft,
            clear_booking=response.booking_status in {"confirmed", "cancelled"},
        )
    except SessionConflict:
        if response.booking_status == "confirmed":
            receipt = confirmed_receipt(await memory.read(request.session_id), draft)
            if receipt:
                return receipt
        raise
    return response


def confirmed_receipt(history: History, draft: BookingDraft) -> ChatResponse | None:
    for turn in reversed(history.turns):
        if turn.booking_id == draft.id and turn.booking_status == "confirmed":
            return ChatResponse(answer=turn.answer, booking_status="confirmed")
    return None
