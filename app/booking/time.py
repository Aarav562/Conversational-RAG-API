import re
from datetime import date, datetime, time, timedelta


def booking_date(value: str, reference: date | None) -> date:
    value = value.strip()
    if reference is not None:
        relative = value.casefold()
        if relative in {"today", "tomorrow"}:
            return reference + timedelta(days=int(relative == "tomorrow"))
        weekday = re.fullmatch(
            r"(?:next )?(monday|tuesday|wednesday|thursday|friday|saturday|sunday)",
            relative,
        )
        if weekday:
            target = (
                "monday",
                "tuesday",
                "wednesday",
                "thursday",
                "friday",
                "saturday",
                "sunday",
            ).index(weekday[1])
            return reference + timedelta(days=(target - reference.weekday()) % 7 or 7)
    for fmt in ("%Y-%m-%d", "%B %d %Y", "%b %d %Y", "%d %B %Y", "%d %b %Y"):
        try:
            return datetime.strptime(value.replace(",", ""), fmt).date()
        except ValueError:
            continue
    raise ValueError("What is the full interview date? Please use YYYY-MM-DD.")


def booking_time(value: str) -> time:
    value = value.strip().upper().replace(".", "")
    if value in {"NOON", "MIDNIGHT"}:
        return time(12 if value == "NOON" else 0)
    for fmt in ("%H:%M", "%I%p", "%I:%M%p"):
        try:
            return datetime.strptime(value.replace(" ", ""), fmt).time()
        except ValueError:
            continue
    raise ValueError(
        "What local time should I use? Please specify AM or PM, or use 24-hour HH:MM."
    )
