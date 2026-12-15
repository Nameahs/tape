"""US federal holidays: the days EDGAR is closed and publishes no daily index.

EDGAR follows the federal calendar, not the exchange's. It is closed on Columbus Day and Veterans Day,
when the market trades, and open on Good Friday, when the market is shut. Unscheduled closures (a
national day of mourning) can't be known ahead and are not here.
"""

from __future__ import annotations

from datetime import date, timedelta
from functools import cache

MON, THU, SAT, SUN = 0, 3, 5, 6

# Juneteenth became a federal holiday on June 17, 2021, and was first observed the next day.
JUNETEENTH_FIRST_YEAR = 2021


def _nth_weekday(year: int, month: int, weekday: int, n: int) -> date:
    """The n-th `weekday` of the month, counting from 1; n = -1 is the last one."""
    if n > 0:
        first = date(year, month, 1)
        return first + timedelta(days=(weekday - first.weekday()) % 7 + 7 * (n - 1))
    last = date(year + month // 12, month % 12 + 1, 1) - timedelta(days=1)
    return last - timedelta(days=(last.weekday() - weekday) % 7)


def _observed(day: date) -> date:
    """A fixed-date holiday falling on a Saturday is observed the Friday before, on a Sunday the Monday after."""
    if day.weekday() == SAT:
        return day - timedelta(days=1)
    if day.weekday() == SUN:
        return day + timedelta(days=1)
    return day


@cache
def _holidays(year: int) -> frozenset[date]:
    """Observed dates of `year`'s holidays (5 U.S.C. 6103). New Year's Day on a Saturday is observed on
    December 31 of the year before, so the result can hold a date outside `year`."""
    fixed = [date(year, 1, 1), date(year, 7, 4), date(year, 11, 11), date(year, 12, 25)]
    if year >= JUNETEENTH_FIRST_YEAR:
        fixed.append(date(year, 6, 19))
    return frozenset([
        *(_observed(d) for d in fixed),
        _nth_weekday(year, 1, MON, 3),  # Birthday of Martin Luther King, Jr.
        _nth_weekday(year, 2, MON, 3),  # Washington's Birthday
        _nth_weekday(year, 5, MON, -1),  # Memorial Day
        _nth_weekday(year, 9, MON, 1),  # Labor Day
        _nth_weekday(year, 10, MON, 2),  # Columbus Day
        _nth_weekday(year, 11, THU, 4),  # Thanksgiving Day
    ])


def is_federal_holiday(day: date) -> bool:
    """Whether `day` is the observed date of a federal holiday."""
    return day in _holidays(day.year) or day in _holidays(day.year + 1)
