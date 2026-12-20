from datetime import date, timedelta

import pytest

from tape.holidays import FEDERAL_UNSCHEDULED_CLOSURES, is_federal_holiday, is_nyse_session, nyse_sessions

# OPM's published federal holiday schedule for 2026, observed dates.
HOLIDAYS_2026 = [
    date(2026, 1, 1),  # New Year's Day
    date(2026, 1, 19),  # Martin Luther King, Jr.
    date(2026, 2, 16),  # Washington's Birthday
    date(2026, 5, 25),  # Memorial Day
    date(2026, 6, 19),  # Juneteenth
    date(2026, 7, 3),  # Independence Day, a Saturday, observed Friday
    date(2026, 9, 7),  # Labor Day
    date(2026, 10, 12),  # Columbus Day
    date(2026, 11, 11),  # Veterans Day
    date(2026, 11, 26),  # Thanksgiving Day
    date(2026, 12, 25),  # Christmas Day
]


def test_matches_the_2026_schedule_exactly():
    start = date(2026, 1, 1)
    found = [d for d in (start + timedelta(days=i) for i in range(365)) if is_federal_holiday(d)]
    # The statutory holidays, plus Christmas Eve, closed by executive order.
    assert found == sorted([*HOLIDAYS_2026, date(2026, 12, 24)])


@pytest.mark.parametrize("day", [
    date(2021, 12, 31),  # New Year's Day 2022 fell on a Saturday: observed the year before
    date(2021, 12, 24),  # Christmas on a Saturday
    date(2023, 1, 2),  # New Year's Day on a Sunday: observed Monday
    date(2021, 6, 18),  # the first Juneteenth, a Saturday
    date(2025, 5, 26),  # Memorial Day in a May with five Mondays
    date(2024, 11, 28),  # Thanksgiving in a November that starts on a Friday
])
def test_observance_rules(day):
    assert is_federal_holiday(day)


@pytest.mark.parametrize("day", sorted(FEDERAL_UNSCHEDULED_CLOSURES))
def test_executive_order_closures_are_federal_holidays(day):
    assert day.weekday() < 5  # a closure on a weekend would be a mistyped date
    assert is_federal_holiday(day)


def test_executive_order_closures_are_only_the_listed_days():
    # An order closes the days it names and nothing around them.
    assert not is_federal_holiday(date(2026, 12, 23))
    assert not is_federal_holiday(date(2023, 12, 26))


def test_christmas_eve_2026_closes_edgar_but_not_the_exchange():
    # Executive Order 14444 closed federal offices; NYSE trades that day with an early close.
    assert is_federal_holiday(date(2026, 12, 24))
    assert is_nyse_session(date(2026, 12, 24))


@pytest.mark.parametrize("day", [
    date(2026, 4, 3),  # Good Friday: the market is closed, EDGAR is open
    date(2026, 11, 27),  # the day after Thanksgiving
    date(2026, 7, 4),  # the holiday itself when it is observed on another day
    date(2020, 6, 19),  # Juneteenth before it was a federal holiday
    date(2021, 12, 30),
    date(2022, 12, 30),  # New Year's Day 2023 fell on a Sunday, so nothing moves to the year before
])
def test_ordinary_days(day):
    assert not is_federal_holiday(day)


# NYSE's published 2026 and 2027 full-day closures.
NYSE_HOLIDAYS_2026_2027 = [
    date(2026, 1, 1), date(2026, 1, 19), date(2026, 2, 16),
    date(2026, 4, 3),  # Good Friday
    date(2026, 5, 25), date(2026, 6, 19),
    date(2026, 7, 3),  # Independence Day on a Saturday, observed Friday
    date(2026, 9, 7), date(2026, 11, 26), date(2026, 12, 25),
    date(2027, 1, 1), date(2027, 1, 18), date(2027, 2, 15),
    date(2027, 3, 26),  # Good Friday in March
    date(2027, 5, 31),
    date(2027, 6, 18),  # Juneteenth on a Saturday, observed Friday
    date(2027, 7, 5),  # Independence Day on a Sunday, observed Monday
    date(2027, 9, 6), date(2027, 11, 25),
    date(2027, 12, 24),  # Christmas on a Saturday, observed Friday
]


def test_nyse_sessions_match_the_published_2026_and_2027_schedules():
    start, end = date(2026, 1, 1), date(2027, 12, 31)
    weekdays = [start + timedelta(days=i) for i in range((end - start).days + 1)]
    weekdays = [d for d in weekdays if d.weekday() < 5]
    closed = [d for d in weekdays if d not in nyse_sessions(start, end)]
    assert closed == NYSE_HOLIDAYS_2026_2027


@pytest.mark.parametrize(("day", "trades"), [
    (date(2027, 12, 31), True),  # New Year's Day 2028 is a Saturday: NYSE stays open the Friday before
    (date(2023, 1, 2), False),  # New Year's Day on a Sunday: closed Monday
    (date(2021, 6, 18), True),  # Juneteenth wasn't an NYSE holiday until 2022
    (date(2022, 6, 20), False),  # the first NYSE Juneteenth, a Sunday, observed Monday
    (date(2024, 3, 29), False),  # Good Friday
    (date(2026, 10, 12), True),  # Columbus Day: EDGAR is closed, the market trades
    (date(2026, 11, 11), True),  # Veterans Day
    (date(2025, 1, 9), False),  # national day of mourning, unscheduled
    (date(2018, 12, 5), False),
    (date(2026, 10, 10), False),  # Saturday
])
def test_nyse_session_rules(day, trades):
    assert is_nyse_session(day) is trades


def test_nyse_sessions_includes_both_ends():
    assert nyse_sessions(date(2026, 10, 5), date(2026, 10, 12)) == [
        date(2026, 10, d) for d in (5, 6, 7, 8, 9, 12)
    ]
    assert nyse_sessions(date(2026, 10, 10), date(2026, 10, 11)) == []


@pytest.mark.parametrize("good_friday", [
    date(2008, 3, 21),  # an early Easter (Mar 23)
    date(2019, 4, 19),
    date(2025, 4, 18),
    date(2038, 4, 23),  # the latest possible Easter (Apr 25)
])
def test_nyse_closes_on_good_friday(good_friday):
    assert not is_nyse_session(good_friday)
    assert is_nyse_session(good_friday - timedelta(days=1))
