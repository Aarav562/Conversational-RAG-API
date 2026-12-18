import re
from datetime import UTC, date, datetime, time, timedelta, timezone, tzinfo
from functools import cache
from zoneinfo import ZoneInfo, available_timezones


@cache
def _zone_names() -> dict[str, list[str]]:
    names: dict[str, list[str]] = {}
    for key in available_timezones():
        if "/" in key and not key.startswith(("posix/", "right/")):
            names.setdefault(key.casefold(), []).append(key)
            city = key.rsplit("/", 1)[1].replace("_", " ").casefold()
            names.setdefault(city, []).append(key)
    return names


def booking_zone(value: str) -> tuple[str, tzinfo]:
    value = value.strip()
    if value.upper() in {"Z", "UTC", "GMT"}:
        return "UTC", UTC
    offset = re.fullmatch(
        r"(?:UTC|GMT)?\s*([+-])(\d{1,2})(?::?(\d{2}))?", value, re.IGNORECASE
    )
    if offset:
        sign, hours, minutes = offset.groups()
        h, m = int(hours), int(minutes or 0)
        if m < 60 and (h < 14 or (h == 14 and m == 0)):
            delta = timedelta(hours=h, minutes=m)
            return f"UTC{sign}{h:02}:{m:02}", timezone(delta if sign == "+" else -delta)
    matches = _zone_names().get(value.casefold(), [])
    if len(matches) == 1:
        return matches[0], ZoneInfo(matches[0])
    raise ValueError(
        "Which timezone should I use? Give an IANA name such as Asia/Kolkata or a UTC offset such as UTC+05:30."
    )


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


def local_instant(day: date, clock: time, zone: tzinfo) -> datetime:
    wall = datetime.combine(day, clock)
    possible = set()
    for fold in (0, 1):
        instant = wall.replace(tzinfo=zone, fold=fold).astimezone(UTC)
        if instant.astimezone(zone).replace(tzinfo=None) == wall:
            possible.add(instant)
    if not possible:
        raise ValueError(
            "That local time is skipped by a clock change. What other time works?"
        )
    if len(possible) > 1:
        raise ValueError("That local time occurs twice. Which UTC offset should I use?")
    return possible.pop().astimezone(zone)
