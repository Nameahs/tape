from datetime import date, timedelta

import pytest

from tape.holidays import is_federal_holiday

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
    assert found == HOLIDAYS_2026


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
