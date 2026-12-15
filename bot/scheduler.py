"""Timezone-aware daily slot planning.

The bot thinks in the channel timezone (default Asia/Tehran) but stores all
timestamps as UTC. GitHub Actions cron is always UTC.
"""

from __future__ import annotations

import random
from datetime import date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from bot.utils import ensure_aware, utcnow


def within_active_hours(
    now_local: datetime,
    start_hour: int,
    end_hour: int,
    grace_minutes: int = 0,
) -> bool:
    """True if *now_local* is inside the posting window (grace included)."""
    minutes = now_local.hour * 60 + now_local.minute
    start = start_hour * 60
    end = end_hour * 60 + max(0, grace_minutes)
    if start == end:
        return True
    if start < end:
        return start <= minutes < end
    # Overnight window, e.g. 21 -> 03.
    return minutes >= start or minutes < (end % 1440)


def _day_window(day: date, start_hour: int, end_hour: int, tz: ZoneInfo) -> tuple[datetime, datetime]:
    midnight = datetime.combine(day, time(0, 0), tzinfo=tz)
    start = midnight + timedelta(hours=max(0, start_hour))
    end = midnight + timedelta(hours=max(0, end_hour))
    if end <= start:
        end += timedelta(days=1)
    return start, end


def plan_slots(
    now: datetime,
    count: int,
    *,
    start_hour: int,
    end_hour: int,
    min_gap_minutes: int,
    jitter_minutes: int = 0,
    tz: ZoneInfo | None = None,
    rng: random.Random | None = None,
) -> list[datetime]:
    """Return *count* aware UTC datetimes spread over the active hours.

    If the current window is too short, remaining slots spill into the next
    day's window instead of being crammed together or dropped.
    """
    if count <= 0:
        return []
    tz = tz or ZoneInfo("UTC")
    rng = rng or random.Random()
    now_local = ensure_aware(now).astimezone(tz)
    min_gap = max(5, int(min_gap_minutes))
    jitter = max(0, int(jitter_minutes))

    slots: list[datetime] = []
    day = now_local.date()
    first_window = True

    while len(slots) < count:
        w_start, w_end = _day_window(day, start_hour, end_hour, tz)
        if first_window:
            # Never schedule in the past; leave a small buffer for publishing.
            earliest = now_local + timedelta(minutes=min_gap)
            if earliest > w_start:
                w_start = earliest
            first_window = False
        if w_start >= w_end:
            day += timedelta(days=1)
            continue

        remaining = count - len(slots)
        window_minutes = (w_end - w_start).total_seconds() / 60.0
        if window_minutes <= 0:
            day += timedelta(days=1)
            continue

        gap = max(min_gap, window_minutes / remaining)
        gap = min(gap, window_minutes * 0.9)  # always fit at least one slot

        previous: datetime | None = None
        added = 0
        for index in range(remaining):
            slot = w_start + timedelta(minutes=gap * (index + 0.5))
            if jitter:
                slot += timedelta(minutes=rng.uniform(-jitter, jitter))
            slot = max(slot, w_start)
            if previous is not None:
                slot = max(slot, previous + timedelta(minutes=1))
            if slot >= w_end:
                break
            slots.append(slot)
            previous = slot
            added += 1

        if added == 0:
            # Defensive: make progress even with absurd configuration.
            slots.append(w_start)
            previous = w_start
        day = (previous or w_start).date() + timedelta(days=1)

    return [slot.astimezone(ZoneInfo("UTC")) for slot in slots[:count]]


def next_active_start(now: datetime, start_hour: int, end_hour: int, tz: ZoneInfo) -> datetime:
    """Return the next UTC instant inside the active posting window."""
    local = ensure_aware(now).astimezone(tz)
    start = local.replace(hour=max(0, min(23, start_hour)), minute=0, second=0, microsecond=0)
    end = local.replace(hour=0, minute=0, second=0, microsecond=0) + timedelta(hours=max(0, min(24, end_hour)))
    if start == end:
        return ensure_aware(now)
    if start < end:
        if local < start:
            return start.astimezone(ZoneInfo("UTC"))
        if local < end:
            return ensure_aware(now)
        return (start + timedelta(days=1)).astimezone(ZoneInfo("UTC"))
    # Overnight window (e.g. 21 -> 03)
    if local >= start or local < end:
        return ensure_aware(now)
    return start.astimezone(ZoneInfo("UTC"))


def next_run_hint(now: datetime, start_hour: int, end_hour: int, tz: ZoneInfo) -> str:
    local = ensure_aware(now).astimezone(tz)
    return (
        f"local={local.isoformat(timespec='minutes')} "
        f"window={start_hour:02d}:00-{end_hour:02d}:00 {tz.key}"
    )
