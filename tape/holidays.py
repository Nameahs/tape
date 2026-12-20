"""Two holiday calendars: US federal holidays, when EDGAR publishes no daily index, and NYSE's.

EDGAR follows the federal calendar, not the exchange's. It is closed on Columbus Day and Veterans Day,
when the market trades, and open on Good Friday, when the market is shut. Unscheduled closures (a
national day of mourning, a Christmas Eve given by executive order) can't be known ahead; past ones are
listed in FEDERAL_UNSCHEDULED_CLOSURES and NYSE_UNSCHEDULED_CLOSURES.
"""

from __future__ import annotations

from datetime import date, timedelta
from functools import cache

MON, THU, SAT, SUN = 0, 3, 5, 6

# Juneteenth became a federal holiday on June 17, 2021, and was first observed the next day.
JUNETEENTH_FIRST_YEAR = 2021
# NYSE first closed for it in 2022.
NYSE_JUNETEENTH_FIRST_YEAR = 2022

# Days federal offices, and EDGAR with them, closed by executive order outside 5 U.S.C. 6103. Without these,
# a backfill over one counts it as a missing day and warns that its filings were not read, when there were none.
FEDERAL_UNSCHEDULED_CLOSURES = frozenset([
    date(2018, 12, 5),  # national day of mourning for George H. W. Bush
    date(2018, 12, 24),  # Christmas Eve
    date(2019, 12, 24),  # Christmas Eve
    date(2020, 12, 24),  # Christmas Eve
    date(2024, 12, 24),  # Christmas Eve
    date(2025, 1, 9),  # national day of mourning for Jimmy Carter
    date(2025, 12, 24), date(2025, 12, 26),  # Christmas Eve and the day after Christmas
    date(2026, 12, 24),  # Christmas Eve (Executive Order 14444)
])

# Days NYSE closed outside its holiday schedule. Without these, a known closure would look like a hole
# in the price download and the filings around it would wait for a close that never comes.
NYSE_UNSCHEDULED_CLOSURES = frozenset([
    date(2012, 10, 29), date(2012, 10, 30),  # Hurricane Sandy
    date(2018, 12, 5),  # national day of mourning for George H. W. Bush
    date(2025, 1, 9),  # national day of mourning for Jimmy Carter
])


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
    """Whether federal offices were closed on `day`: the observed date of a holiday, or a past closure by
    executive order."""
    return (day in _holidays(day.year) or day in _holidays(day.year + 1)
            or day in FEDERAL_UNSCHEDULED_CLOSURES)


def _easter(year: int) -> date:
    """Western Easter Sunday (the anonymous Gregorian algorithm)."""
    a, b, c = year % 19, year // 100, year % 100
    d, e = divmod(b, 4)
    g = (8 * b + 13) // 25
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    m = (32 + 2 * e + 2 * i - h - k) % 7
    n = (h + m - 7 * ((a + 11 * h + 19 * m) // 433) + 90) // 25
    p = (h + m - 7 * ((a + 11 * h + 19 * m) // 433) + 33 * n + 19) % 32
    return date(year, n, p)


@cache
def _nyse_holidays(year: int) -> frozenset[date]:
    """NYSE's full-day holidays in `year`, observed dates.

    Unlike the federal rule, a holiday on a Saturday is observed the Friday before except New Year's
    Day: NYSE trades on December 31 rather than close the last day of the year, so that one is lost.
    """
    fixed = [date(year, 7, 4), date(year, 12, 25)]
    if year >= NYSE_JUNETEENTH_FIRST_YEAR:
        fixed.append(date(year, 6, 19))
    new_year = date(year, 1, 1)
    return frozenset([
        *(_observed(d) for d in fixed),
        *([] if new_year.weekday() == SAT else [_observed(new_year)]),
        _nth_weekday(year, 1, MON, 3),  # Martin Luther King, Jr. Day
        _nth_weekday(year, 2, MON, 3),  # Washington's Birthday
        _easter(year) - timedelta(days=2),  # Good Friday
        _nth_weekday(year, 5, MON, -1),  # Memorial Day
        _nth_weekday(year, 9, MON, 1),  # Labor Day
        _nth_weekday(year, 11, THU, 4),  # Thanksgiving Day
    ])


def is_nyse_session(day: date) -> bool:
    """Whether NYSE trades on `day`: a weekday that is neither a holiday nor a past unscheduled closure."""
    return (day.weekday() < SAT and day not in _nyse_holidays(day.year)
            and day not in NYSE_UNSCHEDULED_CLOSURES)


def nyse_sessions(start: date, end: date) -> list[date]:
    """NYSE's trading days from `start` to `end`, both included, in order."""
    return [d for d in (start + timedelta(days=i) for i in range((end - start).days + 1)) if is_nyse_session(d)]
