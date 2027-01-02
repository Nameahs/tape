import json
import math
import time as time_module
import tracemalloc
import warnings
from dataclasses import replace
from datetime import date, datetime, time

import numpy as np
import pandas as pd
import pytest

from tape import db
from tape.evaluate import (
    ET,
    MATERIAL_SCORE,
    MIN_CI_DAYS,
    MIN_CONFIDENCE_HALF,
    MIN_DEFINED_DRAWS,
    MIN_GROUP,
    MIN_MATERIAL_HIT,
    MIN_OUTCOMES,
    SHUFFLE_BATCH,
    UNPRICED_SQL,
    NotEnoughOutcomes,
    PricesUnavailable,
    _day_clusters,
    _day_shuffled,
    _gap,
    _padded,
    _padded_gaps,
    _padded_lift_diffs,
    _padded_spearman,
    _per_day_resample,
    _percentile_ci,
    _permutation_p,
    _row_ranks,
    _row_spearman,
    _rule_comparison,
    _shuffled,
    _top10_shuffled_rates,
    bootstrap_gap_ci,
    bootstrap_gap_ci_by_day,
    bootstrap_hit_diff_ci,
    bootstrap_lift_diff_ci,
    bootstrap_lift_diff_ci_by_day,
    bootstrap_rate_diff_ci,
    bootstrap_spearman_ci,
    bootstrap_spearman_ci_by_day,
    bootstrap_spearman_diff_ci,
    bootstrap_top10_diff_ci,
    compute_outcomes,
    evaluate,
    event_day,
    fold_same_day,
    format_report,
    is_forward,
    load_frame,
    market_close,
    not_priced,
    rule_flag,
    spearman,
    winsorize,
)
from tape.fmt import fmt_p
from tests.conftest import make_filing, make_score

# Mon Oct 5 to Mon Oct 12, 2026; Fri Oct 9 traded, then the weekend.
DAYS = [date(2026, 10, d) for d in (5, 6, 7, 8, 9, 12)]
TODAY = date(2026, 10, 14)


@pytest.mark.parametrize(
    ("accepted", "expected"),
    [
        ("2026-10-06T08:15:00-04:00", date(2026, 10, 6)),   # pre-market: same day
        ("2026-10-06T15:59:59-04:00", date(2026, 10, 6)),   # just before the close
        ("2026-10-06T16:00:00-04:00", date(2026, 10, 7)),   # at the close: next day
        ("2026-10-09T17:30:00-04:00", date(2026, 10, 12)),  # Friday evening: Monday
        ("2026-10-10T11:00:00-04:00", date(2026, 10, 12)),  # Saturday: Monday
        ("2026-10-06T19:30:00+00:00", date(2026, 10, 6)),   # UTC input, 3:30 pm ET
        ("2026-10-12T18:00:00-04:00", None),                # no later trading day yet
    ],
)
def test_event_day(accepted, expected):
    assert event_day(accepted, DAYS) == expected


@pytest.mark.parametrize(
    ("day", "early"),
    [
        (date(2026, 11, 27), True),   # day after Thanksgiving (Nov 26)
        (date(2025, 11, 28), True),   # day after Thanksgiving (Nov 27)
        (date(2024, 11, 29), True),   # Thanksgiving on its latest date, Nov 28
        (date(2018, 11, 23), True),   # Thanksgiving on its earliest date, Nov 22
        (date(2026, 11, 20), False),  # a Friday in November, a week early
        (date(2026, 11, 30), False),  # the Monday after
        (date(2026, 12, 24), True),   # Thursday
        (date(2024, 12, 24), True),   # Tuesday
        (date(2021, 12, 24), False),  # Friday: the observed Christmas holiday
        (date(2026, 12, 23), False),
        (date(2025, 7, 3), True),     # Thursday
        (date(2023, 7, 3), True),     # Monday
        (date(2020, 7, 3), False),    # Friday: the observed Independence Day
        (date(2021, 7, 2), False),    # Friday before a Sunday Jul 4: a full day
        (date(2026, 10, 6), False),
    ],
)
def test_market_close(day, early):
    assert market_close(day) == (time(13, 0) if early else time(16, 0))


class FakePrices:
    def closes(self, tickers, start, end):
        idx = DAYS
        data = {
            "SPY": [100, 101, 101, 101, 101, 101],    # +1% on Oct 6
            "EXMP": [50, 50, 45, 45, 45, 45],         # -10% on Oct 7
        }
        return pd.DataFrame({t: data[t] for t in tickers if t in data}, index=idx)


def test_compute_outcomes(conn):
    f = make_filing(1, accepted_at="2026-10-06T16:30:00-04:00")  # after close -> Oct 7
    db.upsert_filing(conn, f)
    db.upsert_score(conn, make_score(f.accession_no))
    no_ticker = make_filing(2, ticker=None)
    db.upsert_filing(conn, no_ticker)
    db.upsert_score(conn, make_score(no_ticker.accession_no))
    assert compute_outcomes(conn, FakePrices(), today=TODAY) == 1
    row = conn.execute("SELECT * FROM outcomes").fetchone()
    assert row["event_day"] == "2026-10-07"
    assert row["abnormal_return"] == pytest.approx(-0.10)
    assert compute_outcomes(conn, FakePrices(), today=TODAY) == 0  # idempotent


@pytest.mark.parametrize(
    ("now", "expected"),
    [
        ("2026-10-12T14:00:00-04:00", 0),  # market open: Monday's bar is still moving
        ("2026-10-12T16:10:00-04:00", 0),  # just after the close, not yet settled
        ("2026-10-12T17:00:00-04:00", 1),  # settled
        ("2026-10-12T21:00:00+00:00", 1),  # UTC clock, 5:00 pm ET
        ("2026-10-13T09:00:00-04:00", 1),  # next morning
    ],
)
def test_compute_outcomes_waits_for_the_event_day_to_settle(conn, now, expected):
    f = make_filing(1, accepted_at="2026-10-09T17:30:00-04:00")  # Friday evening -> Monday Oct 12
    db.upsert_filing(conn, f)
    db.upsert_score(conn, make_score(f.accession_no))
    assert compute_outcomes(conn, FakePrices(), now=datetime.fromisoformat(now)) == expected
    if not expected:
        # Nothing written, so a later run still prices it.
        assert compute_outcomes(conn, FakePrices(), now=datetime(2026, 10, 13, 9, tzinfo=ET)) == 1


def test_compute_outcomes_before_any_settled_day_writes_nothing(conn):
    f = make_filing(1, accepted_at="2026-10-04T12:00:00-04:00")
    db.upsert_filing(conn, f)
    db.upsert_score(conn, make_score(f.accession_no))
    assert compute_outcomes(conn, FakePrices(), now=datetime(2026, 10, 5, 12, tzinfo=ET)) == 0


class RecordingPrices(FakePrices):
    def __init__(self):
        self.calls = []

    def closes(self, tickers, start, end):
        self.calls.append((tickers, start, end))
        return super().closes(tickers, start, end)


class DuplicateDayPrices(FakePrices):
    """A source that returns Oct 7 twice, the second row being a later quote for the same session."""

    def closes(self, tickers, start, end):
        df = super().closes(tickers, start, end).astype(float)
        extra = df.loc[[date(2026, 10, 7)]].copy()
        extra.loc[:, "SPY"] = np.nan  # the live quote only has some columns
        return pd.concat([df, extra])


def test_compute_outcomes_prices_through_a_duplicated_date(conn):
    f = make_filing(1, accepted_at="2026-10-06T16:30:00-04:00")  # after close -> Oct 7
    db.upsert_filing(conn, f)
    db.upsert_score(conn, make_score(f.accession_no))

    assert compute_outcomes(conn, DuplicateDayPrices(), today=TODAY) == 1

    row = conn.execute("SELECT * FROM outcomes").fetchone()
    assert row["event_day"] == "2026-10-07"
    # The NaN SPY in the later row doesn't blank out the session's close.
    assert row["abnormal_return"] == pytest.approx(-0.10)


def test_compute_outcomes_skips_filings_older_than_lookback(conn):
    # An unpriceable filing from a backfill months ago must not pin the download window.
    stale = make_filing(1, accepted_at="2026-06-01T10:00:00-04:00", ticker="GONE")
    recent = make_filing(2, accepted_at="2026-10-06T16:30:00-04:00")
    for f in (stale, recent):
        db.upsert_filing(conn, f)
        db.upsert_score(conn, make_score(f.accession_no))
    prices = RecordingPrices()
    assert compute_outcomes(conn, prices, lookback_days=30, today=TODAY) == 1
    (tickers, start, _), = prices.calls
    assert "GONE" not in tickers
    assert start == date(2026, 9, 29)  # 7 days before the oldest filing inside the window


def test_compute_outcomes_with_nothing_in_window_downloads_nothing(conn):
    f = make_filing(1, accepted_at="2026-06-01T10:00:00-04:00")
    db.upsert_filing(conn, f)
    db.upsert_score(conn, make_score(f.accession_no))
    prices = RecordingPrices()
    assert compute_outcomes(conn, prices, lookback_days=30, today=TODAY) == 0
    assert prices.calls == []


def test_compute_outcomes_longer_lookback_reaches_old_filings(conn):
    f = make_filing(1, accepted_at="2026-10-06T16:30:00-04:00")
    db.upsert_filing(conn, f)
    db.upsert_score(conn, make_score(f.accession_no))
    later = date(2026, 12, 31)
    assert compute_outcomes(conn, FakePrices(), today=later) == 0
    assert compute_outcomes(conn, FakePrices(), lookback_days=120, today=later) == 1


@pytest.mark.parametrize(
    ("accepted", "priced"),
    [
        # The window starts at midnight Eastern on the cutoff day (Sep 14 for a 30-day lookback from Oct 14),
        # whatever offset the timestamp was stored with.
        ("2026-09-13T23:59:59-04:00", False),
        ("2026-09-14T03:59:59+00:00", False),  # still Sep 13 in New York
        ("2026-09-14T00:00:00-04:00", True),
        ("2026-09-14T04:00:00+00:00", True),
    ],
)
def test_compute_outcomes_window_starts_at_midnight_eastern(conn, accepted, priced):
    f = make_filing(1, accepted_at=accepted)
    db.upsert_filing(conn, f)
    db.upsert_score(conn, make_score(f.accession_no))
    prices = RecordingPrices()
    compute_outcomes(conn, prices, lookback_days=30, today=TODAY)
    assert bool(prices.calls) is priced


def test_compute_outcomes_window_query_uses_the_accepted_index(conn):
    plan = " ".join(r["detail"] for r in conn.execute("EXPLAIN QUERY PLAN " + UNPRICED_SQL, ("2026-09-14",)))
    assert "idx_filings_accepted_jd" in plan


class BrokenPrices:
    def closes(self, tickers, start, end):
        raise KeyError("Close")


class NoMarketPrices(FakePrices):
    def closes(self, tickers, start, end):
        return super().closes(tickers, start, end).drop(columns="SPY")


class EmptyPrices:
    def closes(self, tickers, start, end):
        return pd.DataFrame()


@pytest.mark.parametrize("source", [BrokenPrices(), NoMarketPrices(), EmptyPrices()])
def test_compute_outcomes_reports_an_unusable_price_source(conn, source):
    f = make_filing(1, ticker="EXMP", accepted_at="2026-10-07T08:00:00-04:00")
    db.upsert_filing(conn, f)
    db.upsert_score(conn, make_score(f.accession_no, 3.0))
    with pytest.raises(PricesUnavailable):
        compute_outcomes(conn, source, today=TODAY)
    # Left unpriced, so the next run picks it up.
    assert compute_outcomes(conn, FakePrices(), today=TODAY) == 1


class GappyPrices:
    def closes(self, tickers, start, end):
        data = {
            "SPY": [100, 101, 101, 101, 101, 101],
            "EXMP": [50, 50, np.nan, 55, 55, 55],     # no close on Oct 7
            "OTHR": [20, 20, 20, 22, 22, 22],         # +10% on Oct 8
        }
        return pd.DataFrame({t: data[t] for t in tickers if t in data}, index=DAYS)


def test_compute_outcomes_skips_a_day_after_a_missing_close(conn):
    # Event day Oct 8 follows a day with no EXMP close. Filling the gap would book the two-day
    # move from Oct 6 (+10%) as Oct 8's return; with no prior close there is no one-day return.
    # A filing from another company on the same day still gets its outcome.
    gap = make_filing(1, accepted_at="2026-10-07T17:00:00-04:00")
    ok = make_filing(2, ticker="OTHR", accepted_at="2026-10-07T17:00:00-04:00")
    for f in (gap, ok):
        db.upsert_filing(conn, f)
        db.upsert_score(conn, make_score(f.accession_no))
    assert compute_outcomes(conn, GappyPrices(), today=TODAY) == 1
    rows = conn.execute("SELECT accession_no, event_day, stock_return FROM outcomes").fetchall()
    assert [(r["accession_no"], r["event_day"]) for r in rows] == [(ok.accession_no, "2026-10-08")]
    assert rows[0]["stock_return"] == pytest.approx(0.10)
    # The gap doesn't heal on a later run: the outcome stays unwritten rather than wrong.
    assert compute_outcomes(conn, GappyPrices(), today=TODAY) == 0


FULL_MARKET = {
    "SPY": [100, 100, 101, 102, 102, 103],
    "EXMP": [50, 50, 48, 45, 45, 45],
}


class MarketGapPrices:
    """A partial download: SPY has no close on Oct 7 though EXMP traded that day."""

    def __init__(self, healed: bool = False):
        self.healed = healed

    def closes(self, tickers, start, end):
        data = {t: list(v) for t, v in FULL_MARKET.items()}
        if not self.healed:
            data["SPY"][2] = np.nan
        return pd.DataFrame({t: data[t] for t in tickers if t in data}, index=DAYS)


def test_compute_outcomes_waits_out_a_hole_in_the_market_column(conn):
    # Oct 7 still traded, so it stays on the calendar: a filing from after Oct 6's close lands on
    # Oct 7 rather than Oct 8, and neither it nor Oct 8's filing gets a two-day move folded into
    # one. Both wait; Oct 9's filing, clear of the hole, is priced as usual.
    on_gap = make_filing(1, accepted_at="2026-10-06T17:00:00-04:00")
    after_gap = make_filing(2, accepted_at="2026-10-07T17:00:00-04:00")
    clear = make_filing(3, accepted_at="2026-10-08T17:00:00-04:00")
    for f in (on_gap, after_gap, clear):
        db.upsert_filing(conn, f)
        db.upsert_score(conn, make_score(f.accession_no))
    assert compute_outcomes(conn, MarketGapPrices(), today=TODAY) == 1
    rows = conn.execute("SELECT accession_no, event_day FROM outcomes").fetchall()
    assert [(r["accession_no"], r["event_day"]) for r in rows] == [(clear.accession_no, "2026-10-09")]

    # A later run with the full download prices the waiting filings on their own days.
    assert compute_outcomes(conn, MarketGapPrices(healed=True), today=TODAY) == 2
    got = {r["accession_no"]: r for r in conn.execute("SELECT * FROM outcomes")}
    assert got[on_gap.accession_no]["event_day"] == "2026-10-07"
    assert got[on_gap.accession_no]["stock_return"] == pytest.approx(-0.04)
    assert got[on_gap.accession_no]["market_return"] == pytest.approx(0.01)
    assert got[on_gap.accession_no]["abnormal_return"] == pytest.approx(-0.05)
    assert got[after_gap.accession_no]["event_day"] == "2026-10-08"
    assert got[after_gap.accession_no]["stock_return"] == pytest.approx(45 / 48 - 1)
    assert got[after_gap.accession_no]["market_return"] == pytest.approx(102 / 101 - 1)


class MissingSessionPrices:
    """A partial download with no row at all for Oct 7, a normal trading day."""

    def __init__(self, healed: bool = False):
        self.healed = healed

    def closes(self, tickers, start, end):
        frame = pd.DataFrame({t: FULL_MARKET[t] for t in tickers if t in FULL_MARKET}, index=DAYS)
        return frame if self.healed else frame.drop(index=date(2026, 10, 7))


def test_compute_outcomes_waits_out_a_session_missing_from_the_download(conn):
    # Nothing in the frame says Oct 7 traded, but NYSE's calendar does: a filing from after Oct 6's
    # close still lands on Oct 7, and Oct 8's return isn't taken from Oct 6's close.
    on_gap = make_filing(1, accepted_at="2026-10-06T17:00:00-04:00")
    after_gap = make_filing(2, accepted_at="2026-10-07T17:00:00-04:00")
    clear = make_filing(3, accepted_at="2026-10-08T17:00:00-04:00")
    for f in (on_gap, after_gap, clear):
        db.upsert_filing(conn, f)
        db.upsert_score(conn, make_score(f.accession_no))
    assert compute_outcomes(conn, MissingSessionPrices(), today=TODAY) == 1
    rows = conn.execute("SELECT accession_no, event_day FROM outcomes").fetchall()
    assert [(r["accession_no"], r["event_day"]) for r in rows] == [(clear.accession_no, "2026-10-09")]

    assert compute_outcomes(conn, MissingSessionPrices(healed=True), today=TODAY) == 2
    got = {r["accession_no"]: r for r in conn.execute("SELECT * FROM outcomes")}
    assert got[on_gap.accession_no]["event_day"] == "2026-10-07"
    assert got[on_gap.accession_no]["abnormal_return"] == pytest.approx(-0.05)
    assert got[after_gap.accession_no]["event_day"] == "2026-10-08"
    assert got[after_gap.accession_no]["stock_return"] == pytest.approx(45 / 48 - 1)


def _three_filings_around_oct_7(conn):
    for f in (make_filing(1, accepted_at="2026-10-06T17:00:00-04:00"),
              make_filing(2, accepted_at="2026-10-07T17:00:00-04:00"),
              make_filing(3, accepted_at="2026-10-08T17:00:00-04:00")):
        db.upsert_filing(conn, f)
        db.upsert_score(conn, make_score(f.accession_no))


@pytest.mark.parametrize("prices", [MissingSessionPrices(), MarketGapPrices()], ids=["no-row", "no-spy"])
def test_compute_outcomes_reports_a_session_with_no_market_close(conn, prices):
    # Oct 7's filing waits on Oct 7's close, Oct 8's on it as the prior close; Oct 9's is clear.
    _three_filings_around_oct_7(conn)
    missing: dict[date, int] = {}
    assert compute_outcomes(conn, prices, today=TODAY, missing=missing) == 1
    assert missing == {date(2026, 10, 7): 2}


class PartlyCarriedPrices:
    """Yahoo has EXMP, nothing for ABC-PA, and an all-NaN column for XYZ-WS."""

    def closes(self, tickers, start, end):
        frame = FakePrices().closes(tickers, start, end)
        if "XYZ-WS" in tickers:
            frame["XYZ-WS"] = float("nan")
        return frame


def test_compute_outcomes_names_tickers_with_no_prices(conn):
    for n, ticker in ((1, "EXMP"), (2, "ABC-PA"), (3, "XYZ-WS")):
        f = make_filing(n, ticker=ticker, accepted_at="2026-10-06T16:30:00-04:00")
        db.upsert_filing(conn, f)
        db.upsert_score(conn, make_score(f.accession_no))
    no_prices: list[str] = []
    assert compute_outcomes(conn, PartlyCarriedPrices(), today=TODAY, no_prices=no_prices) == 1
    assert no_prices == ["ABC-PA", "XYZ-WS"]


def test_compute_outcomes_names_no_tickers_for_a_full_download(conn):
    f = make_filing(1, accepted_at="2026-10-06T16:30:00-04:00")
    db.upsert_filing(conn, f)
    db.upsert_score(conn, make_score(f.accession_no))
    no_prices: list[str] = []
    assert compute_outcomes(conn, FakePrices(), today=TODAY, no_prices=no_prices) == 1
    assert no_prices == []


def test_compute_outcomes_reports_nothing_for_a_full_download(conn):
    _three_filings_around_oct_7(conn)
    missing: dict[date, int] = {}
    assert compute_outcomes(conn, MissingSessionPrices(healed=True), today=TODAY, missing=missing) == 3
    assert missing == {}


@pytest.mark.parametrize(
    ("now", "expected"),
    [
        (datetime(2026, 10, 7, 12, 0, tzinfo=ET), {}),                    # Oct 7 hasn't settled
        (datetime(2026, 10, 7, 18, 0, tzinfo=ET), {}),                    # newest settled: Yahoo may be late
        (datetime(2026, 10, 8, 18, 0, tzinfo=ET), {date(2026, 10, 7): 1}),  # a full session later
    ],
)
def test_compute_outcomes_gives_the_newest_session_time_to_post(conn, now, expected):
    f = make_filing(1, accepted_at="2026-10-06T17:00:00-04:00")
    db.upsert_filing(conn, f)
    db.upsert_score(conn, make_score(f.accession_no))
    missing: dict[date, int] = {}
    assert compute_outcomes(conn, MissingSessionPrices(), today=TODAY, now=now, missing=missing) == 0
    assert missing == expected


class GoodFridayPrices:
    def closes(self, tickers, start, end):
        idx = [date(2026, 4, d) for d in (1, 2, 6, 7)]  # no row for Good Friday, Apr 3
        data = {"SPY": [100, 100, 102, 102], "EXMP": [50, 50, 55, 55]}
        return pd.DataFrame({t: data[t] for t in tickers if t in data}, index=idx)


def test_compute_outcomes_prices_across_a_market_holiday(conn):
    # Good Friday has no row because NYSE is closed, not because the download is short: a filing
    # from that day is priced on Monday against Thursday's close.
    f = make_filing(1, accepted_at="2026-04-03T11:00:00-04:00")
    db.upsert_filing(conn, f)
    db.upsert_score(conn, make_score(f.accession_no))
    assert compute_outcomes(conn, GoodFridayPrices(), today=date(2026, 4, 10)) == 1
    row = conn.execute("SELECT * FROM outcomes").fetchone()
    assert row["event_day"] == "2026-04-06"
    assert row["stock_return"] == pytest.approx(0.10)
    assert row["abnormal_return"] == pytest.approx(0.08)


def _scored(conn, n, **kw):
    f = make_filing(n, **kw)
    db.upsert_filing(conn, f)
    db.upsert_score(conn, make_score(f.accession_no))
    return f


# Thursday Oct 15, evening: Oct 15 is the newest settled session and Oct 14 the one before it.
NOT_PRICED_NOW = datetime(2026, 10, 15, 20, tzinfo=ET)


def test_not_priced_counts_an_old_filing_yahoo_never_priced(conn):
    _scored(conn, 1, ticker="ABC-PA", accepted_at="2026-10-06T10:00:00-04:00")
    assert compute_outcomes(conn, FakePrices(), now=NOT_PRICED_NOW) == 0  # no ABC-PA column
    assert not_priced(conn, now=NOT_PRICED_NOW) == (1, 0)


def test_not_priced_leaves_out_priced_and_unscored_filings(conn):
    _scored(conn, 1, accepted_at="2026-10-06T16:30:00-04:00")
    assert compute_outcomes(conn, FakePrices(), now=NOT_PRICED_NOW) == 1
    db.upsert_filing(conn, make_filing(2, ticker="ABC-PA", accepted_at="2026-10-06T10:00:00-04:00"))  # no score
    assert not_priced(conn, now=NOT_PRICED_NOW) == (0, 0)


def test_not_priced_counts_a_filing_that_aged_out_of_the_lookback(conn):
    _scored(conn, 1, ticker="GONE", accepted_at="2026-08-03T10:00:00-04:00")
    assert not_priced(conn, now=NOT_PRICED_NOW) == (1, 0)


def test_not_priced_counts_filings_with_no_ticker(conn):
    _scored(conn, 1, ticker=None, accepted_at="2026-10-06T10:00:00-04:00")
    _scored(conn, 2, ticker=None, accepted_at="2026-10-07T10:00:00-04:00")
    assert not_priced(conn, now=NOT_PRICED_NOW) == (0, 2)


@pytest.mark.parametrize(
    ("accepted", "counted"),
    [
        ("2026-10-13T17:00:00-04:00", True),   # -> Oct 14, the session before the newest
        ("2026-10-14T15:59:00-04:00", True),
        ("2026-10-14T16:00:00-04:00", False),  # -> Oct 15, the newest session: Yahoo may not have posted it
        ("2026-10-15T10:00:00-04:00", False),
    ],
)
def test_not_priced_waits_until_a_filing_could_have_been_priced(conn, accepted, counted):
    _scored(conn, 1, ticker="ABC-PA", accepted_at=accepted)
    assert not_priced(conn, now=NOT_PRICED_NOW) == (int(counted), 0)


def _frame(signal: float, n: int = 400, seed: int = 1) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    score = rng.uniform(1, 5, n)
    move = np.abs(rng.normal(0, 0.01 + signal * (score - 1) / 100, n))
    items = np.where(rng.random(n) < 0.3, "2.02,9.01", "8.01")
    return pd.DataFrame({
        "accession_no": [f"a{i}" for i in range(n)], "ticker": "X", "items": items, "materiality": score,
        "event": rng.choice(["mna", "earnings_guidance", "other"], n),
        "direction": rng.choice(["good", "bad", "mixed", "neutral"], n), "surprise": 0.5, "cost_usd": 0.0001,
        "latency_ms": 120.0, "event_day": [f"2026-09-{1 + i % 20:02d}" for i in range(n)],
        "abnormal_return": move, "abs_ar": move,
    })


def test_evaluate_detects_signal():
    r = evaluate(_frame(signal=2.0))
    assert r.gap_ratio > 2 and r.spearman > 0.3
    assert abs(r.random_spearman) < 0.05 and r.random_gap_ratio == pytest.approx(1, abs=0.2)
    assert r.jev_lift_same_budget > r.rule_lift  # rule flags are random here
    assert set(r.by_score) <= {"1", "2", "3", "4", "5"}
    assert r.gap_ci_low < r.gap_ratio < r.gap_ci_high
    assert r.gap_ci_low > 1.5  # a real signal on 400 rows stays clear of 1x
    text = format_report(r)
    assert "Spearman" in text and "90% CI" in text


def test_perfect_ranking_gets_the_smallest_permutation_p():
    df = _frame(signal=0.0, n=200)
    # Materiality ranks the moves exactly: no shuffle can match the gap or the Spearman.
    df["materiality"] = df["abs_ar"].rank().to_numpy()
    r = evaluate(df, shuffles=200)
    assert r.random_gap_p == pytest.approx(1 / 201)
    assert r.random_spearman_p == pytest.approx(1 / 201)
    assert r.shuffles == 200


def test_default_shuffles_resolve_p_down_to_one_in_2001():
    df = _frame(signal=0.0, n=200)
    df["materiality"] = df["abs_ar"].rank().to_numpy()
    r = evaluate(df)
    assert r.shuffles == 2000 and json.loads(r.to_json())["shuffles"] == 2000
    for p in (r.random_gap_p, r.random_spearman_p, r.day_shuffled_gap_p, r.day_shuffled_spearman_p):
        assert p == pytest.approx(1 / 2001)
    # Printed with the extra decimal it needs rather than as an impossible 0.000.
    assert "p=0.0005, within-day p=0.0005 over 2,000 shuffles)" in format_report(r)


def test_shuffled_means_center_on_no_skill_at_the_default_count():
    # More shuffles tighten the baseline around what no skill looks like rather than moving it.
    r = evaluate(_frame(signal=2.0, n=400))
    assert r.random_spearman == pytest.approx(0, abs=0.01)
    assert r.random_gap_ratio == pytest.approx(1, abs=0.05)


def test_default_shuffles_stay_fast_on_a_large_frame():
    # 2,000 whole-sample and 2,000 within-day shuffles of 5,000 rows took about 8s scored one shuffle at a time.
    df = _frame(signal=1.0, n=5000)
    score, move = df["materiality"], df["abs_ar"]
    start = time_module.perf_counter()
    _shuffled(score, move, move, 2000, seed=7)
    _day_shuffled(score, move, move, df["event_day"], 2000, seed=7)
    assert time_module.perf_counter() - start < 4


def test_unrelated_scores_get_a_permutation_p_away_from_zero():
    # Not seed 1: its random scores happen to give a 1.35x gap that only ~1% of shuffles reach, which is
    # exactly the kind of chance result the p-value is there to flag.
    r = evaluate(_frame(signal=0.0, seed=3))
    assert r.random_gap_p > 0.2 and r.random_spearman_p > 0.2


def test_permutation_p_counts_ties_and_skips_undefined_shuffles():
    nan = float("nan")
    assert _permutation_p(1.5, [1.0, 1.5, 2.0, nan]) == pytest.approx(3 / 4)
    assert math.isnan(_permutation_p(nan, [1.0, 2.0]))
    assert math.isnan(_permutation_p(1.5, [nan, nan]))


def test_permutation_p_is_null_in_json_and_absent_from_text_when_undefined():
    df = _frame(signal=1.0, n=200)
    df["materiality"] = 3.0
    r = evaluate(df)
    assert math.isnan(r.random_spearman_p)
    assert json.loads(r.to_json())["random_spearman_p"] is None
    assert "p=" not in format_report(r).split("Spearman score vs move")[1].splitlines()[0]


def test_format_report_prints_the_permutation_p_next_to_the_random_baseline():
    nan = float("nan")
    r = replace(evaluate(_frame(signal=0.0)), random_gap_p=0.0299, random_spearman_p=0.5,
                day_shuffled_gap_p=nan, day_shuffled_spearman_p=nan)
    text = format_report(r)
    assert ", p=0.030 over 2,000 shuffles)" in text and ", p=0.500 over 2,000 shuffles)" in text


def _day_volatility_frame(days: int = 40, per_day: int = 10, seed: int = 5) -> pd.DataFrame:
    """Moves set by the day's volatility; scores that know the volatile days but rank randomly within each."""
    rng = np.random.default_rng(seed)
    n = days * per_day
    day = np.repeat(np.arange(days), per_day)
    vol = rng.uniform(0.005, 0.05, days)
    move = np.abs(rng.normal(0, vol[day]))
    score = 1 + 3 * (vol[day] - 0.005) / 0.045 + rng.uniform(0, 1, n)
    df = _frame(signal=0.0, n=n)
    df["event_day"] = [f"2026-{1 + d // 28:02d}-{1 + d % 28:02d}" for d in day]
    df["materiality"], df["abnormal_return"], df["abs_ar"] = score, move, move
    return df


def test_day_level_skill_passes_the_whole_sample_shuffle_but_not_the_within_day_one():
    r = evaluate(_day_volatility_frame())
    assert r.random_gap_p < 0.01 and r.random_spearman_p < 0.01
    assert r.day_shuffled_gap_p > 0.1 and r.day_shuffled_spearman_p > 0.1


def test_within_day_ranking_gets_small_p_values_under_both_shuffles():
    r = evaluate(_frame(signal=2.0))
    assert r.random_gap_p < 0.01 and r.random_spearman_p < 0.01
    assert r.day_shuffled_gap_p < 0.01 and r.day_shuffled_spearman_p < 0.01


def test_perfect_ranking_gets_the_smallest_within_day_p():
    df = _frame(signal=0.0, n=200)
    df["materiality"] = df["abs_ar"].rank().to_numpy()
    r = evaluate(df, shuffles=200)
    assert r.day_shuffled_gap_p == pytest.approx(1 / 201)
    assert r.day_shuffled_spearman_p == pytest.approx(1 / 201)


def test_day_shuffle_leaves_single_filing_days_and_their_scores_alone():
    df = _frame(signal=0.0, n=60)
    df["event_day"] = [f"2026-09-{1 + i % 2:02d}" if i < 20 else f"2026-10-{i}" for i in range(60)]
    score = df["materiality"]
    # Only the 20 rows on the two shared days can trade scores, and only with their own day.
    rng = np.random.default_rng(1)
    fake = score.to_numpy().copy()
    days = df["event_day"].to_numpy()
    for d in ("2026-09-01", "2026-09-02"):
        pos = np.flatnonzero(days == d)
        fake[pos] = rng.permutation(fake[pos])
    expected = _gap(pd.Series(fake, index=score.index), df["abs_ar"])
    assert _day_shuffled(score, df["abs_ar"], df["abs_ar"], df["event_day"], 1, seed=1)[0] == [expected]


@pytest.mark.parametrize("ties", [False, True])
def test_shuffled_matches_scoring_each_permutation_on_its_own(ties):
    # The batched gap and rank-correlation must be what _gap and spearman give on each permuted score vector,
    # tie handling included (integer scores tie heavily), across more than one batch of shuffles.
    df = _frame(signal=1.0, n=120)
    score = np.floor(df["materiality"]) if ties else df["materiality"]
    capped = df["abs_ar"].clip(upper=df["abs_ar"].quantile(0.9))
    rng = np.random.default_rng(3)
    expected_gaps, expected_rhos = [], []
    for _ in range(SHUFFLE_BATCH + 7):
        fake = pd.Series(rng.permutation(score.to_numpy()), index=score.index)
        expected_gaps.append(_gap(fake, capped))
        expected_rhos.append(spearman(fake, df["abs_ar"]))
    gaps, rhos, _ = _shuffled(score, capped, df["abs_ar"], SHUFFLE_BATCH + 7, seed=3)
    assert gaps == pytest.approx(expected_gaps, rel=1e-12)
    assert rhos == pytest.approx(expected_rhos, rel=1e-9)


def test_shuffled_spearman_is_undefined_when_every_score_ties():
    df = _frame(signal=0.0, n=40)
    rhos = _shuffled(pd.Series(3.0, index=df.index), df["abs_ar"], df["abs_ar"], 5, seed=1)[1]
    assert all(math.isnan(v) for v in rhos)


def test_day_shuffled_spearman_matches_scoring_each_permutation_on_its_own():
    df = _frame(signal=1.0, n=90)
    score, days = np.floor(df["materiality"]), df["event_day"].to_numpy()
    rng = np.random.default_rng(5)
    expected = []
    for _ in range(4):
        fake = score.to_numpy().copy()
        for d in sorted(set(days)):
            pos = np.flatnonzero(days == d)
            fake[pos] = rng.permutation(score.to_numpy()[pos])
        expected.append(spearman(pd.Series(fake, index=score.index), df["abs_ar"]))
    rhos = _day_shuffled(score, df["abs_ar"], df["abs_ar"], df["event_day"], 4, seed=5)[1]
    assert rhos == pytest.approx(expected, rel=1e-9)


def test_within_day_p_is_undefined_when_no_day_has_two_filings():
    df = _frame(signal=1.0, n=40)
    df["event_day"] = [f"2026-{1 + i // 28:02d}-{1 + i % 28:02d}" for i in range(40)]
    r = evaluate(df)
    assert math.isnan(r.day_shuffled_gap_p) and math.isnan(r.day_shuffled_spearman_p)
    assert json.loads(r.to_json())["day_shuffled_gap_p"] is None
    assert "within-day" not in format_report(r)


def test_format_report_prints_the_within_day_p_after_the_whole_sample_one():
    r = replace(evaluate(_frame(signal=0.0)), random_gap_p=0.004, day_shuffled_gap_p=0.0901,
                random_spearman_p=0.5, day_shuffled_spearman_p=0.61)
    text = format_report(r)
    assert ", p=0.004, within-day p=0.090 over 2,000 shuffles)" in text
    assert ", p=0.500, within-day p=0.610 over 2,000 shuffles)" in text


def test_score_buckets_round_halves_up():
    df = _frame(signal=0.0, n=40)
    df["materiality"] = [1.5, 2.5, 3.5, 4.5] * 10
    r = evaluate(df)
    assert {k: v["n"] for k, v in r.by_score.items()} == {"2": 10, "3": 10, "4": 10, "5": 10}


def test_evaluate_without_signal_looks_random():
    r = evaluate(_frame(signal=0.0))
    assert abs(r.spearman) < 0.15 and r.gap_ratio < 1.5


def test_evaluate_needs_enough_rows():
    with pytest.raises(NotEnoughOutcomes) as exc:
        evaluate(_frame(0.0, n=10))
    assert (exc.value.have, exc.value.need) == (10, MIN_OUTCOMES)
    # Still a ValueError, so existing callers that catch that keep working.
    assert isinstance(exc.value, ValueError)


def test_rule_flag_and_spearman():
    assert rule_flag(pd.Series(["2.02,9.01", "8.01", None])).tolist() == [True, False, False]
    assert spearman(pd.Series([1, 2, 3]), pd.Series([10, 20, 30])) == pytest.approx(1.0)


def test_spearman_is_nan_when_a_side_is_constant():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.isnan(spearman(pd.Series([1.0, 1.0, 1.0]), pd.Series([0.1, 0.2, 0.3])))
        assert np.isnan(spearman(pd.Series([1.0, 2.0, 3.0]), pd.Series([0.2, 0.2, 0.2])))


def test_evaluate_with_a_constant_score_event_group_does_not_warn():
    df = _frame(signal=1.0, n=200)
    df.loc[df["event"] == "other", "materiality"] = 1.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = evaluate(df)
    assert np.isnan(r.by_event["other"]["spearman"])
    assert not np.isnan(r.by_event["mna"]["spearman"])
    assert not np.isnan(r.spearman)


def test_evaluate_with_every_score_tied_does_not_warn():
    df = _frame(signal=1.0, n=200)
    df["materiality"] = 3.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = evaluate(df)
    assert np.isnan(r.spearman) and np.isnan(r.random_spearman)
    assert all(np.isnan(v["spearman"]) for v in r.by_event.values())
    assert "n/a" in format_report(r)


def test_lift_is_nan_when_unflagged_filings_never_move():
    df = _frame(signal=1.0, n=200)
    rule = rule_flag(df["items"])
    df.loc[~rule, ["abs_ar", "abnormal_return"]] = 0.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = evaluate(df)
    assert np.isnan(r.rule_lift)


def test_winsorize_caps_only_the_tail():
    move = pd.Series([0.01] * 99 + [1.5])
    capped, cap, over = winsorize(move)
    assert over == 1 and cap < 0.03
    assert capped.max() == pytest.approx(cap)
    assert (capped.iloc[:99] == move.iloc[:99]).all()


def test_one_extreme_move_does_not_set_the_gap_ratio():
    df = _frame(signal=1.0, n=300)
    base = evaluate(df)
    top = df["materiality"].idxmax()
    df.loc[top, ["abs_ar", "abnormal_return"]] = 1.5  # a +150% buyout of a micro-cap
    r = evaluate(df)
    # Uncapped, this one row nearly doubles the gap ratio on this frame.
    assert r.gap_ratio == pytest.approx(base.gap_ratio, rel=0.1)
    assert r.jev_lift_same_budget == pytest.approx(base.jev_lift_same_budget, rel=0.1)
    assert r.capped >= 1 and r.abs_ar_cap < 0.1
    # Ranks don't see the size of the move, and the hit rate only asks whether it beat the threshold.
    assert r.spearman == pytest.approx(base.spearman, abs=0.01)


def test_format_report_says_how_many_moves_were_capped():
    r = evaluate(_frame(signal=1.0, n=300))
    text = format_report(r)
    assert f"{r.capped:,} filings capped" in text and "99th percentile" in text
    assert json.loads(r.to_json())["capped"] == r.capped


def test_format_report_without_a_cap_says_means_are_uncapped():
    # A Report built without a winsorizing pass (the dataclass default) has no cap to describe.
    r = replace(evaluate(_frame(signal=1.0, n=100)), abs_ar_cap=float("nan"), capped=0)
    text = format_report(r)
    assert "Means use uncapped |abnormal return|" in text
    assert "percentile" not in text and "nan" not in text


def test_format_report_says_ci_na_when_nothing_moved():
    # A small store where every outcome is flat: no bootstrap sample has a bottom half that moved,
    # so the interval is undefined along with the ratio it brackets.
    df = _frame(signal=1.0, n=MIN_OUTCOMES)
    df["abs_ar"] = df["abnormal_return"] = 0.0
    r = evaluate(df)
    assert np.isnan(r.gap_ci_low) and np.isnan(r.gap_ci_high)
    text = format_report(r)
    assert "= n/a  (90% CI n/a; random n/a)" in text
    assert "0 filings capped" in text
    assert "nan" not in text
    assert _strict_loads(r.to_json())["gap_ci_low"] is None


def test_bootstrap_ci_narrows_with_more_data():
    small, large = _frame(signal=2.0, n=100), _frame(signal=2.0, n=2000)
    lo_s, hi_s = bootstrap_gap_ci(small["materiality"], small["abs_ar"])
    lo_l, hi_l = bootstrap_gap_ci(large["materiality"], large["abs_ar"])
    assert hi_l - lo_l < hi_s - lo_s


def test_bootstrap_ci_is_deterministic_and_handles_zero_moves():
    df = _frame(signal=1.0, n=200)
    assert bootstrap_gap_ci(df["materiality"], df["abs_ar"]) == bootstrap_gap_ci(df["materiality"], df["abs_ar"])
    lo, hi = bootstrap_gap_ci(df["materiality"], pd.Series(0.0, index=df.index))
    assert np.isnan(lo) and np.isnan(hi)


def test_bootstrap_spearman_ci_brackets_the_spearman():
    r = evaluate(_frame(signal=1.0, n=400))
    assert r.spearman_ci_low < r.spearman < r.spearman_ci_high
    assert r.spearman_ci_low > 0  # a real signal on 400 rows stays clear of 0


def test_bootstrap_spearman_ci_spans_0_without_signal():
    r = evaluate(_frame(signal=0.0, n=400))
    assert r.spearman_ci_low < 0 < r.spearman_ci_high


def test_bootstrap_spearman_ci_narrows_with_more_data_and_is_reproducible():
    small, large = _frame(signal=1.0, n=100), _frame(signal=1.0, n=2000)
    lo_s, hi_s = bootstrap_spearman_ci(small["materiality"], small["abs_ar"])
    lo_l, hi_l = bootstrap_spearman_ci(large["materiality"], large["abs_ar"])
    assert hi_l - lo_l < hi_s - lo_s
    assert (lo_s, hi_s) == bootstrap_spearman_ci(small["materiality"], small["abs_ar"])


def test_bootstrap_spearman_ci_is_nan_when_a_side_is_constant():
    df = _frame(signal=1.0, n=200)
    flat = pd.Series(0.0, index=df.index)
    assert all(np.isnan(bootstrap_spearman_ci(df["materiality"], flat)))
    assert all(np.isnan(bootstrap_spearman_ci(pd.Series(3.0, index=df.index), df["abs_ar"])))
    r = evaluate(df.assign(materiality=3.0))
    assert _strict_loads(r.to_json())["spearman_ci_low"] is None
def test_day_clusters_group_by_day_in_day_order_and_split_rows_without_one():
    days = pd.Series(["2026-09-02", None, "2026-09-01", "2026-09-02", None], index=[10, 11, 12, 13, 14])
    assert [c.tolist() for c in _day_clusters(days)] == [[2], [0, 3], [1], [4]]


def test_padded_statistics_match_scoring_each_day_clustered_draw_on_its_own():
    df = _day_volatility_frame(days=12, per_day=4)
    df.loc[df.index[:6], "materiality"] = 3.0  # ties, broken by row order as in _gap
    s, m = df["materiality"].to_numpy(), df["abs_ar"].to_numpy()
    seen = []

    def stat(idx, lengths):
        for row, length in zip(idx, lengths, strict=True):
            assert (row[length:] == -1).all()
            seen.append(row[:length])
        pad = np.where(idx >= 0, 0, np.nan)
        return np.column_stack([_padded_gaps(s[idx] + pad, m[idx] + pad, lengths),
                                _padded_spearman(s[idx] + pad, m[idx] + pad)])

    got = _per_day_resample(np.random.default_rng(3), _day_clusters(df["event_day"]), 30, stat)
    for (gap, rho), row in zip(got, seen, strict=True):
        assert gap == pytest.approx(_gap(pd.Series(s[row]), pd.Series(m[row])))
        assert rho == pytest.approx(spearman(pd.Series(s[row]), pd.Series(m[row])))


def _day_shock_frame(days: int = 25, per_day: int = 16, seed: int = 5) -> pd.DataFrame:
    """Moves scaled by a volatility the whole day shares, on enough filings a day for that to dominate the spread."""
    return _day_volatility_frame(days=days, per_day=per_day, seed=seed)


def test_day_clustered_intervals_are_wider_when_moves_share_a_day_shock():
    df = _day_shock_frame()
    for iid, by_day in ((bootstrap_gap_ci, bootstrap_gap_ci_by_day),
                        (bootstrap_spearman_ci, bootstrap_spearman_ci_by_day)):
        lo, hi = iid(df["materiality"], df["abs_ar"])
        day_lo, day_hi = by_day(df["materiality"], df["abs_ar"], df["event_day"])
        assert day_hi - day_lo > 1.3 * (hi - lo)


def test_full_sample_intervals_resample_whole_days():
    df = _frame(signal=2.0)
    r = evaluate(df)
    ordered = df.sort_values("accession_no", kind="stable").reset_index(drop=True)
    move = winsorize(ordered["abs_ar"])[0]
    score, days = ordered["materiality"], ordered["event_day"]
    assert r.ci_days == 20
    assert (r.gap_ci_low, r.gap_ci_high) == pytest.approx(bootstrap_gap_ci_by_day(score, move, days))
    assert (r.spearman_ci_low, r.spearman_ci_high) == pytest.approx(
        bootstrap_spearman_ci_by_day(score, ordered["abs_ar"], days))
    # The filing-level intervals stay in the report for one release, so the shift in width is visible.
    assert (r.gap_ci_iid_low, r.gap_ci_iid_high) == pytest.approx(bootstrap_gap_ci(score, move))
    assert (r.spearman_ci_iid_low, r.spearman_ci_iid_high) == pytest.approx(
        bootstrap_spearman_ci(score, ordered["abs_ar"]))
    data = _strict_loads(r.to_json())
    assert data["ci_days"] == 20 and data["gap_ci_iid_low"] == pytest.approx(r.gap_ci_iid_low)
    headline = format_report(r).split("Live forward period")[0]
    assert f"90% CI {r.gap_ci_low:.2f}-{r.gap_ci_high:.2f}x over 20 days" in headline
    assert f"90% CI {r.spearman_ci_low:.2f} to {r.spearman_ci_high:.2f} over 20 days" in headline


def test_full_sample_intervals_widen_when_moves_share_a_day_shock():
    r = evaluate(_day_shock_frame())
    assert r.gap_ci_high - r.gap_ci_low > 1.3 * (r.gap_ci_iid_high - r.gap_ci_iid_low)
    assert r.spearman_ci_high - r.spearman_ci_low > 1.3 * (r.spearman_ci_iid_high - r.spearman_ci_iid_low)


def test_full_sample_intervals_are_na_below_min_ci_days():
    df = _frame(signal=2.0, n=MIN_OUTCOMES * 3)
    df["event_day"] = [f"2026-09-{1 + i % (MIN_CI_DAYS - 1):02d}" for i in range(len(df))]
    r = evaluate(df)
    assert r.ci_days == MIN_CI_DAYS - 1 and math.isfinite(r.gap_ratio)
    assert math.isnan(r.gap_ci_low) and math.isnan(r.spearman_ci_high)
    assert math.isfinite(r.gap_ci_iid_low) and math.isfinite(r.spearman_ci_iid_high)
    assert _strict_loads(r.to_json())["gap_ci_low"] is None
    headline = format_report(r).split("Live forward period")[0]
    assert headline.count("90% CI n/a") == 2 and "nan" not in headline


def test_format_report_leaves_days_off_intervals_in_older_reports():
    r = evaluate(_frame(signal=2.0))
    r.ci_days = 0  # a report written before the full-sample intervals resampled days
    assert " days;" not in format_report(r).split("Live forward period")[0]


def test_day_clustered_intervals_cost_about_the_same_as_the_iid_ones_on_a_year():
    # A year of filings: the day-clustered draws stack each resample's days in a Python loop, which must not make
    # the headline intervals much slower than the filing-level ones they replace.
    df = _frame(signal=1.0, n=15000)
    df["event_day"] = [f"d{i % 250:03d}" for i in range(len(df))]
    score, move, days = df["materiality"], df["abs_ar"], df["event_day"]
    start = time_module.perf_counter()
    bootstrap_gap_ci(score, move)
    bootstrap_spearman_ci(score, move)
    iid = time_module.perf_counter() - start
    start = time_module.perf_counter()
    bootstrap_gap_ci_by_day(score, move, days)
    bootstrap_spearman_ci_by_day(score, move, days)
    assert time_module.perf_counter() - start < 1.5 * iid + 1


def test_day_clustered_intervals_match_the_iid_ones_with_one_filing_a_day():
    df = _frame(signal=1.0, n=400)
    df["event_day"] = [f"d{i:04d}" for i in range(len(df))]
    for iid, by_day in ((bootstrap_gap_ci, bootstrap_gap_ci_by_day),
                        (bootstrap_spearman_ci, bootstrap_spearman_ci_by_day)):
        lo, hi = iid(df["materiality"], df["abs_ar"])
        day_lo, day_hi = by_day(df["materiality"], df["abs_ar"], df["event_day"])
        assert day_hi - day_lo == pytest.approx(hi - lo, rel=0.2)
        assert day_lo == pytest.approx(lo, abs=0.25 * (hi - lo)) and day_hi == pytest.approx(hi, abs=0.25 * (hi - lo))


def test_rows_without_a_day_are_their_own_clusters():
    df = _frame(signal=1.0, n=100)
    one_each = pd.Series([f"d{i:04d}" for i in range(len(df))], index=df.index)
    none = pd.Series([None] * len(df), index=df.index)
    for by_day in (bootstrap_gap_ci_by_day, bootstrap_spearman_ci_by_day):
        assert by_day(df["materiality"], df["abs_ar"], none) == by_day(df["materiality"], df["abs_ar"], one_each)


def test_day_clustered_intervals_ignore_row_order_and_repeat_for_a_seed():
    df = _day_shock_frame()
    shuffled = df.sample(frac=1, random_state=4)
    for by_day in (bootstrap_gap_ci_by_day, bootstrap_spearman_ci_by_day):
        first = by_day(df["materiality"], df["abs_ar"], df["event_day"])
        assert first == by_day(df["materiality"], df["abs_ar"], df["event_day"])
        assert by_day(shuffled["materiality"], shuffled["abs_ar"], shuffled["event_day"]) == pytest.approx(first)


def test_day_clustered_intervals_are_nan_below_min_ci_days():
    df = _day_shock_frame(days=MIN_CI_DAYS - 1)
    for by_day in (bootstrap_gap_ci_by_day, bootstrap_spearman_ci_by_day):
        assert all(np.isnan(by_day(df["materiality"], df["abs_ar"], df["event_day"])))
    df = _day_shock_frame(days=MIN_CI_DAYS)
    for by_day in (bootstrap_gap_ci_by_day, bootstrap_spearman_ci_by_day):
        assert all(np.isfinite(by_day(df["materiality"], df["abs_ar"], df["event_day"])))




def test_format_report_prints_the_spearman_interval():
    r = replace(evaluate(_frame(signal=1.0, n=200)), spearman=0.142, spearman_ci_low=0.05, spearman_ci_high=0.23)
    assert "Spearman score vs move: 0.142  (90% CI 0.05 to 0.23 over 20 days; random " in format_report(r)
    r = replace(r, spearman_ci_low=-0.04)
    assert "(90% CI -0.04 to 0.23 over 20 days; random " in format_report(r)
    r = replace(r, spearman_ci_low=float("nan"))
    assert "Spearman score vs move: 0.142  (90% CI n/a; random " in format_report(r)


def test_bootstrap_lift_diff_ci_favors_jev_when_the_rule_is_random():
    # Rule flags are random in _frame and the score carries the signal, so Jev's lift at the same volume is
    # clearly above the rule's.
    r = evaluate(_frame(signal=2.0))
    assert r.lift_diff_ci_low > 0
    assert r.lift_diff_ci_low < r.jev_lift_same_budget - r.rule_lift < r.lift_diff_ci_high


def test_bootstrap_lift_diff_ci_spans_0_without_signal():
    # Neither the score nor the rule says anything about the move. (Seed 1 happens to be one of the samples a 90%
    # interval misses, so this uses another.)
    r = evaluate(_frame(signal=0.0, seed=4))
    assert r.lift_diff_ci_low < 0 < r.lift_diff_ci_high


def test_bootstrap_lift_diff_ci_is_reproducible_and_matches_on_full_agreement():
    df = _frame(signal=1.0, n=200)
    flag = rule_flag(df["items"])
    ci = bootstrap_lift_diff_ci(df["materiality"], df["abs_ar"], flag)
    assert ci == bootstrap_lift_diff_ci(df["materiality"], df["abs_ar"], flag)
    # When the rule flags exactly the highest scores, Jev's top k is the rule's flags in every resample.
    score = df["materiality"]
    same = score >= score.quantile(0.7)
    low, high = bootstrap_lift_diff_ci(score, df["abs_ar"], same)
    assert low == pytest.approx(0) and high == pytest.approx(0)


def test_format_report_prints_the_lift_difference_interval():
    nan = float("nan")
    r = replace(evaluate(_frame(signal=1.0, n=200)), lift_diff_ci_low=0.05, lift_diff_ci_high=0.4,
                random_lift_p=nan, day_shuffled_lift_p=nan)
    assert f"lift {r.jev_lift_same_budget:.2f}x; Jev minus rule: 90% CI +0.05 to +0.40" in format_report(r)
    r = replace(r, lift_diff_ci_low=-0.1)
    assert "Jev minus rule: 90% CI -0.10 to +0.40 (no clear difference)" in format_report(r)


def test_lift_p_is_small_when_jev_ranks_the_moves():
    r = evaluate(_frame(signal=2.0))
    assert r.rule_flagged > 0
    assert r.random_lift_p < 0.01 and r.day_shuffled_lift_p < 0.01


def test_lift_p_is_away_from_zero_for_unrelated_scores():
    r = evaluate(_frame(signal=0.0, seed=3))
    assert r.random_lift_p > 0.1 and r.day_shuffled_lift_p > 0.1


def test_perfect_ranking_gets_the_smallest_lift_p():
    df = _frame(signal=0.0, n=200)
    df["materiality"] = df["abs_ar"].rank().to_numpy()
    r = evaluate(df, shuffles=200)
    assert r.random_lift_p == pytest.approx(1 / 201)
    assert r.day_shuffled_lift_p == pytest.approx(1 / 201)


def test_lift_p_is_nan_when_the_rule_flags_nothing_or_everything():
    df = _frame(signal=2.0, n=200)
    for items in ("8.01", "2.02"):
        r = evaluate(df.assign(items=items), shuffles=50)
        assert math.isnan(r.random_lift_p) and math.isnan(r.day_shuffled_lift_p)
        assert _strict_loads(r.to_json())["random_lift_p"] is None
        assert "Jev top" in format_report(r) and "p=" not in format_report(r).split("Jev top")[1].splitlines()[0]


def test_shuffled_top_k_lift_matches_the_lift_of_the_shuffled_scores():
    # The batched lift has to cut the same top k (stable, tied scores in row order) as _rule_comparison.
    df = _frame(signal=1.0, n=60)
    df["materiality"] = np.round(df["materiality"])  # plenty of ties
    score, move = df["materiality"], df["abs_ar"]
    k = 13
    lifts = _shuffled(score, move, move, 5, seed=4, k=k)[2]
    rng = np.random.default_rng(4)
    for lift in lifts:
        fake = pd.Series(score.to_numpy()[rng.permutation(len(score))], index=score.index)
        flag = pd.Series(False, index=score.index)
        flag.loc[fake.sort_values(ascending=False, kind="stable").index[:k]] = True
        assert lift == pytest.approx(float(move[flag].mean() / move[~flag].mean()))


def test_forward_block_has_lift_p_values_from_forward_rows_only():
    df = _frame(signal=2.0, n=400)
    df["forward"] = np.arange(len(df)) < 200
    r = evaluate(df)
    assert r.forward["random_lift_p"] < 0.05 and math.isfinite(r.forward["day_shuffled_lift_p"])
    # Scrambling the backfill rows' scores doesn't move the forward p-values.
    noisy = df.copy()
    back = ~noisy["forward"]
    noisy.loc[back, "materiality"] = np.random.default_rng(9).uniform(1, 5, int(back.sum()))
    f = evaluate(noisy).forward
    assert f["random_lift_p"] == r.forward["random_lift_p"]
    assert f["day_shuffled_lift_p"] == r.forward["day_shuffled_lift_p"]


def test_format_report_prints_the_lift_p_values_next_to_jevs_lift():
    nan = float("nan")
    r = replace(evaluate(_frame(signal=0.0)), random_lift_p=0.0299, day_shuffled_lift_p=0.2)
    text = format_report(r)
    assert (f"lift {r.jev_lift_same_budget:.2f}x (p=0.030, within-day p=0.200 over 2,000 shuffles); "
            "Jev minus rule") in text
    r = replace(r, day_shuffled_lift_p=nan)
    assert "x (p=0.030 over 2,000 shuffles); Jev minus rule" in format_report(r)
    r = replace(r, random_lift_p=nan)
    assert f"lift {r.jev_lift_same_budget:.2f}x; Jev minus rule" in format_report(r)


def test_bootstrap_lift_diff_ci_is_nan_when_no_lift_is_defined():
    df = _frame(signal=1.0, n=200)
    none = pd.Series(False, index=df.index)
    assert all(np.isnan(bootstrap_lift_diff_ci(df["materiality"], df["abs_ar"], none)))
    flat = pd.Series(0.0, index=df.index)
    assert all(np.isnan(bootstrap_lift_diff_ci(df["materiality"], flat, rule_flag(df["items"]))))
    r = evaluate(df.assign(items="8.01"))
    assert _strict_loads(r.to_json())["lift_diff_ci_low"] is None


def test_percentile_ci_needs_most_draws_defined():
    values = np.linspace(0, 1, 1000)
    assert _percentile_ci(values, 0.9) == pytest.approx(tuple(np.percentile(values, [5, 95])))
    enough = values.copy()
    assert MIN_DEFINED_DRAWS == 0.9
    enough[:100] = np.nan  # exactly the minimum share still defined
    assert all(np.isfinite(_percentile_ci(enough, 0.9)))
    short = values.copy()
    short[:101] = np.nan  # one draw fewer
    assert all(np.isnan(_percentile_ci(short, 0.9)))
    assert all(np.isnan(_percentile_ci(np.empty(0), 0.9)))


def test_bootstrap_lift_diff_ci_is_nan_when_the_rule_rarely_flags():
    # 2 flags in 200 rows: about 1 in 7 resamples draws neither, so the lift is undefined on more than 10% of
    # draws and the rest are exactly the draws that contain a flag.
    df = _frame(signal=1.0, n=200)
    flag = pd.Series(False, index=df.index)
    flag.iloc[[3, 117]] = True
    assert all(np.isnan(bootstrap_lift_diff_ci(df["materiality"], df["abs_ar"], flag)))
    r = evaluate(df.assign(items=np.where(flag, "2.02", "8.01")))
    assert r.rule_flagged == 2
    assert _strict_loads(r.to_json())["lift_diff_ci_low"] is None
    assert "Jev minus rule: 90% CI n/a" in format_report(r)


def test_padded_lift_diffs_match_scoring_each_day_clustered_draw_on_its_own():
    df = _day_volatility_frame(days=12, per_day=4)
    df.loc[df.index[:6], "materiality"] = 3.0  # ties, broken by row order as in _rule_comparison
    s, m, f = df["materiality"].to_numpy(), df["abs_ar"].to_numpy(), rule_flag(df["items"]).to_numpy()
    seen = []

    def stat(idx, lengths):
        seen.extend(row[:length] for row, length in zip(idx, lengths, strict=True))
        return _padded_lift_diffs(_padded(s, idx), _padded(m, idx), (idx >= 0) & f[idx], lengths)

    got = _per_day_resample(np.random.default_rng(3), _day_clusters(df["event_day"]), 30, stat)
    for diff, row in zip(got, seen, strict=True):
        rule = pd.Series(f[row])
        want = _rule_comparison(pd.Series(s[row]), pd.Series(m[row]), pd.Series(df["items"].to_numpy()[row]), 0)
        assert diff == pytest.approx(want["jev_lift_same_budget"] - want["rule_lift"], nan_ok=True)
        assert rule.sum() == want["rule_flagged"]


def test_day_clustered_lift_diff_interval_is_wider_when_moves_share_a_day_shock():
    df = _day_shock_frame()
    flag = rule_flag(df["items"])
    lo, hi = bootstrap_lift_diff_ci(df["materiality"], df["abs_ar"], flag)
    day_lo, day_hi = bootstrap_lift_diff_ci_by_day(df["materiality"], df["abs_ar"], flag, df["event_day"])
    assert day_hi - day_lo > 1.3 * (hi - lo)


def test_day_clustered_lift_diff_interval_matches_the_iid_one_with_one_filing_a_day():
    df = _frame(signal=1.0, n=400)
    df["event_day"] = [f"d{i:04d}" for i in range(len(df))]
    flag = rule_flag(df["items"])
    lo, hi = bootstrap_lift_diff_ci(df["materiality"], df["abs_ar"], flag)
    day_lo, day_hi = bootstrap_lift_diff_ci_by_day(df["materiality"], df["abs_ar"], flag, df["event_day"])
    assert day_hi - day_lo == pytest.approx(hi - lo, rel=0.2)
    assert day_lo == pytest.approx(lo, abs=0.25 * (hi - lo)) and day_hi == pytest.approx(hi, abs=0.25 * (hi - lo))


def test_day_clustered_lift_diff_interval_ignores_row_order_and_repeats_for_a_seed():
    df = _day_shock_frame()
    shuffled = df.sample(frac=1, random_state=4)
    args = (df["materiality"], df["abs_ar"], rule_flag(df["items"]), df["event_day"])
    first = bootstrap_lift_diff_ci_by_day(*args)
    assert first == bootstrap_lift_diff_ci_by_day(*args)
    assert bootstrap_lift_diff_ci_by_day(shuffled["materiality"], shuffled["abs_ar"], rule_flag(shuffled["items"]),
                                         shuffled["event_day"]) == pytest.approx(first)


def test_day_clustered_lift_diff_interval_is_nan_below_min_ci_days_or_without_a_lift():
    df = _day_shock_frame(days=MIN_CI_DAYS - 1)
    flag = rule_flag(df["items"])
    assert all(np.isnan(bootstrap_lift_diff_ci_by_day(df["materiality"], df["abs_ar"], flag, df["event_day"])))
    df = _day_shock_frame(days=MIN_CI_DAYS)
    flag = rule_flag(df["items"])
    assert all(np.isfinite(bootstrap_lift_diff_ci_by_day(df["materiality"], df["abs_ar"], flag, df["event_day"])))
    none = pd.Series(False, index=df.index)
    assert all(np.isnan(bootstrap_lift_diff_ci_by_day(df["materiality"], df["abs_ar"], none, df["event_day"])))


def test_bootstrap_hit_diff_ci_is_nan_when_a_label_is_rarely_called():
    called = pd.Series([True] + [False] * 199)
    hit = pd.Series(np.arange(200) % 2 == 0)
    assert all(np.isnan(bootstrap_hit_diff_ci(called, hit)))
    # Called on a third of rows, a resample almost never misses them all, so the interval stands.
    assert all(np.isfinite(bootstrap_hit_diff_ci(pd.Series(np.arange(200) % 3 == 0), hit)))


def test_evaluate_does_not_depend_on_row_order_when_scores_tie():
    # Whole-number scores, so every cut (top 10%, bottom 50%, Jev's top k, each day's top 10)
    # runs through a block of tied filings.
    df = _frame(signal=1.0, n=200)
    df["materiality"] = df["materiality"].round()
    shuffled = df.sample(frac=1, random_state=3)
    assert evaluate(shuffled).to_json() == evaluate(df).to_json()
    assert evaluate(df.iloc[::-1]).to_json() == evaluate(df).to_json()


def test_cost_per_filing_averages_only_known_costs():
    df = _frame(signal=1.0, n=200)
    df["cost_usd"] = 0.0002
    df.loc[df.index[:50], "cost_usd"] = np.nan
    r = evaluate(df)
    assert r.cost_per_filing_usd == pytest.approx(0.0002)
    assert r.cost_unknown == 50
    assert "$0.000200 (cost unknown for 50 of 200)" in format_report(r)


def test_cost_per_filing_with_every_cost_known_says_nothing_extra():
    r = evaluate(_frame(signal=1.0, n=200))
    assert r.cost_unknown == 0
    assert "Jev cost per filing: $0.000100, median" in format_report(r)


def test_cost_per_filing_is_unknown_when_no_score_has_a_cost():
    df = _frame(signal=1.0, n=200)
    df["cost_usd"] = np.nan
    r = evaluate(df)
    assert np.isnan(r.cost_per_filing_usd) and r.cost_unknown == 200
    assert "Jev cost per filing: unknown, median" in format_report(r)


def _strict_loads(text: str) -> dict:
    def reject(token):
        raise ValueError(f"non-JSON constant {token}")
    return json.loads(text, parse_constant=reject)


def test_report_json_writes_undefined_metrics_as_null():
    df = _frame(signal=1.0, n=200)
    df["items"] = "8.01"  # no rule items anywhere, so both lifts are undefined
    df.loc[df["event"] == "mna", "materiality"] = 3.0  # constant scores: that event's spearman is undefined
    r = evaluate(df)
    assert r.rule_flagged == 0 and np.isnan(r.rule_lift) and np.isnan(r.jev_lift_same_budget)

    data = _strict_loads(r.to_json())

    assert data["rule_lift"] is None and data["jev_lift_same_budget"] is None
    assert data["by_event"]["mna"]["spearman"] is None
    assert data["gap_ratio"] == pytest.approx(r.gap_ratio)  # defined metrics are unchanged


def test_report_json_with_unknown_cost_is_strict_json():
    df = _frame(signal=1.0, n=200)
    df["cost_usd"] = np.nan
    assert _strict_loads(evaluate(df).to_json())["cost_per_filing_usd"] is None


def test_format_report_says_na_for_undefined_metrics():
    df = _frame(signal=1.0, n=200)
    df["items"] = "8.01"
    text = format_report(evaluate(df))
    assert "Item-code rule flags 0: lift n/a; Jev top 0: lift n/a; Jev minus rule: 90% CI n/a" in text
    assert "nan" not in text


def test_format_report_says_na_when_scores_all_tie():
    df = _frame(signal=1.0, n=200)
    df["materiality"] = 3.0
    text = format_report(evaluate(df))
    assert "Spearman score vs move: n/a" in text
    assert "nan" not in text


def test_format_report_lists_events_by_filing_count():
    df = _frame(signal=1.0, n=200)
    df["event"] = ["mna"] * 120 + ["earnings_guidance"] * 76 + ["other"] * 4
    r = evaluate(df)
    lines = format_report(r).splitlines()
    start = lines.index("By event (5+ filings; Spearman for 20+; CIs 90% family-wise over 2 events)")
    block = lines[start + 1:start + 3]
    assert block[0].startswith("  mna: ") and block[0].endswith("(n=120)")
    assert block[1].startswith("  earnings_guidance: ") and block[1].endswith("(n=76)")
    assert f"{r.by_event['mna']['mean_abs_ar']:.2%} mean move" in block[0]
    assert not any(line.startswith("  other:") for line in lines)  # under 5 filings, not in by_event


def test_format_report_by_event_says_na_for_undefined_spearman():
    df = _frame(signal=1.0, n=200)
    df.loc[df["event"] == "other", "materiality"] = 1.0
    text = format_report(evaluate(df))
    other = next(line for line in text.splitlines() if line.startswith("  other:"))
    assert "Spearman n/a" in other


def test_evaluate_leaves_spearman_out_for_event_groups_under_the_threshold():
    df = _frame(signal=1.0, n=200)
    df["event"] = ["mna"] * 170 + ["restructuring"] * 10 + ["legal_regulatory"] * 20
    r = evaluate(df)
    assert r.by_event["restructuring"]["n"] == 10
    assert np.isfinite(r.by_event["restructuring"]["mean_abs_ar"])
    assert np.isnan(r.by_event["restructuring"]["spearman"])
    assert np.isfinite(r.by_event["legal_regulatory"]["spearman"])
    small = next(line for line in format_report(r).splitlines() if line.startswith("  restructuring:"))
    assert "Spearman n/a" in small and small.endswith("(n=10)")


def test_format_report_omits_by_event_block_when_empty():
    df = _frame(signal=1.0, n=200)
    df["event"] = [f"e{i % 50}" for i in range(200)]  # 4 filings each, none qualify
    assert "By event" not in format_report(evaluate(df))


def test_top10_hit_rate_pools_picks_over_days_with_a_choice():
    df = _frame(signal=1.0, n=400)  # 20 event days of 20 filings
    r = evaluate(df)
    assert r.top10_days == 20
    expected = sum(
        int((g.sort_values("accession_no").nlargest(10, "materiality")["abs_ar"] > 0.03).sum())
        for _, g in df.groupby("event_day")
    ) / 200
    assert r.hit_rate_top10_daily == pytest.approx(expected)
    assert "(20 days with more than 10 filings)" in format_report(r)


def test_top10_hit_rate_ignores_days_too_small_to_choose_from():
    df = _frame(signal=1.0, n=400)
    base = evaluate(df).hit_rate_top10_daily
    thin = df.iloc[:30].copy()
    thin["accession_no"] = [f"t{i}" for i in range(30)]
    thin["event_day"] = [f"2026-10-{1 + i // 10:02d}" for i in range(30)]  # three days of exactly 10
    thin["abs_ar"] = 0.5  # every one a big mover; would drag the rate up if counted
    r = evaluate(pd.concat([df, thin], ignore_index=True))
    assert r.top10_days == 20
    assert r.hit_rate_top10_daily == pytest.approx(base)


def test_top10_hit_rate_is_na_when_no_day_has_more_than_10_filings():
    df = _frame(signal=1.0, n=200)
    df["event_day"] = [f"2026-09-{1 + i % 25:02d}" for i in range(200)]  # 8 filings a day
    r = evaluate(df)
    assert r.top10_days == 0 and np.isnan(r.hit_rate_top10_daily)
    assert np.isnan(r.big_move_base_rate)
    text = format_report(r)
    assert "Top-10 daily picks moving > 3%: n/a  (0 days with more than 10 filings)" in text
    assert "nan" not in text
    assert _strict_loads(r.to_json())["hit_rate_top10_daily"] is None
    assert _strict_loads(r.to_json())["big_move_base_rate"] is None


def test_big_move_base_rate_is_every_filing_on_the_top10_days():
    df = _frame(signal=1.0, n=400)
    r = evaluate(df)
    assert r.big_move_base_rate == pytest.approx(float((df["abs_ar"] > 0.03).mean()))
    assert f" vs {r.big_move_base_rate:.0%} of all filings those days  (20 days" in format_report(r)


def test_big_move_base_rate_ignores_days_too_small_to_choose_from():
    df = _frame(signal=1.0, n=400)
    base = evaluate(df).big_move_base_rate
    thin = df.iloc[:30].copy()
    thin["accession_no"] = [f"t{i}" for i in range(30)]
    thin["event_day"] = [f"2026-10-{1 + i // 10:02d}" for i in range(30)]
    thin["abs_ar"] = 0.5
    assert evaluate(pd.concat([df, thin], ignore_index=True)).big_move_base_rate == pytest.approx(base)


def test_top10_diff_interval_spans_zero_when_scores_are_noise():
    r = evaluate(_frame(signal=0.0, n=400))
    assert r.hit_rate_top10_diff_ci_low < 0 < r.hit_rate_top10_diff_ci_high
    diff = r.hit_rate_top10_daily - r.big_move_base_rate
    assert r.hit_rate_top10_diff_ci_low <= diff <= r.hit_rate_top10_diff_ci_high
    assert "; minus all: 90% CI " in format_report(r) and "(no clear difference)" in format_report(r)


def test_top10_diff_interval_is_above_zero_when_the_top10_are_the_movers():
    df = _frame(signal=0.0, n=400)  # 20 days of 20 filings
    df["abs_ar"] = np.where(df.groupby("event_day")["materiality"].rank(ascending=False) <= 10, 0.08, 0.005)
    df["abnormal_return"] = df["abs_ar"]
    r = evaluate(df)
    assert r.hit_rate_top10_daily == 1.0 and r.big_move_base_rate == pytest.approx(0.5)
    # Every day is the same, so every resample of days gives exactly +50 points.
    assert r.hit_rate_top10_diff_ci_low == pytest.approx(0.5)
    assert r.hit_rate_top10_diff_ci_high == pytest.approx(0.5)
    assert "; minus all: 90% CI +50% to +50%" in format_report(r)


def test_top10_diff_interval_is_null_without_a_qualifying_day():
    df = _frame(signal=1.0, n=200)
    df["event_day"] = [f"2026-09-{1 + i % 25:02d}" for i in range(200)]  # 8 filings a day
    r = evaluate(df)
    assert np.isnan(r.hit_rate_top10_diff_ci_low) and np.isnan(r.hit_rate_top10_diff_ci_high)
    loaded = _strict_loads(r.to_json())
    assert loaded["hit_rate_top10_diff_ci_low"] is None and loaded["hit_rate_top10_diff_ci_high"] is None
    assert "; minus all:" not in format_report(r)
    assert all(math.isnan(v) for v in bootstrap_top10_diff_ci([], [], [], []))


def test_top10_diff_interval_resamples_days_not_picks():
    # Two days: one where all 10 picks moved and one where none did, against a 50% base rate both days. Pooled the
    # point estimate is 0, but drawing both days the same way is likely, so the interval reaches +/-50 points;
    # treating the 20 picks as independent would make it far narrower.
    low, high = bootstrap_top10_diff_ci([10, 0], [10, 10], [10, 10], [20, 20])
    assert low == pytest.approx(-0.5) and high == pytest.approx(0.5)


def test_big_move_base_rate_can_match_a_useless_ranking():
    # No signal: the picks are a random draw from each day, so the hit rate should sit near the base rate.
    r = evaluate(_frame(signal=0.0, n=4000))
    assert r.hit_rate_top10_daily == pytest.approx(r.big_move_base_rate, abs=0.08)


def test_top10_hit_rate_p_is_small_when_the_picks_are_the_movers():
    r = evaluate(_frame(signal=2.0, n=400))
    assert r.hit_rate_top10_daily > r.big_move_base_rate
    assert r.day_shuffled_hit_rate_p < 0.01


def test_top10_hit_rate_p_follows_the_interval_in_the_text_report():
    df = _frame(signal=2.0, n=400)
    df["forward"] = df["event_day"] <= "2026-09-10"
    r = evaluate(df, shuffles=500)
    text = format_report(r)
    full = next(line for line in text.splitlines() if line.startswith("Top-10 daily picks"))
    assert full.endswith(f", within-day p={fmt_p(r.day_shuffled_hit_rate_p)} over 500 shuffles")
    forward = next(line for line in text.split("Live forward period")[1].splitlines() if "Top-10 daily" in line)
    assert forward.endswith(f", within-day p={fmt_p(r.forward['day_shuffled_hit_rate_p'])} over 500 shuffles")


def test_forward_top10_line_leaves_out_a_p_older_reports_lack():
    df = _frame(signal=2.0)
    df["forward"] = True
    r = evaluate(df)
    del r.forward["day_shuffled_hit_rate_p"]
    forward = format_report(r).split("Live forward period")[1]
    assert "minus all: 90% CI" in forward and "within-day p=" not in forward.split("Top-10 daily")[1].splitlines()[0]


def test_top10_hit_rate_p_is_away_from_zero_without_signal():
    r = evaluate(_frame(signal=0.0, n=400, seed=3))
    assert r.day_shuffled_hit_rate_p > 0.1


def test_top10_hit_rate_p_reaches_its_floor_for_a_perfect_within_day_ranking():
    df = _frame(signal=0.0, n=400)  # 20 days of 20 filings
    df["abs_ar"] = np.where(df.groupby("event_day")["materiality"].rank(ascending=False) <= 10, 0.08, 0.005)
    df["abnormal_return"] = df["abs_ar"]
    r = evaluate(df, shuffles=200)
    # Picking all 200 movers by chance is essentially impossible, so only the observed rate itself counts.
    assert r.day_shuffled_hit_rate_p == pytest.approx(1 / 201)


def test_top10_hit_rate_p_keeps_nlargests_tie_rule():
    # Every score tied: nlargest picks each day's first ten rows, and so does every shuffle, so none can differ.
    df = _frame(signal=1.0, n=400)
    df["materiality"] = 3.0
    r = evaluate(df, shuffles=100)
    assert r.day_shuffled_hit_rate_p == 1.0
    assert _top10_shuffled_rates([np.full(12, 3.0)], [np.arange(12) < 10], 5, seed=7) == [1.0] * 5


def test_top10_hit_rate_p_is_null_without_a_busy_day():
    df = _frame(signal=1.0, n=200)
    df["event_day"] = [f"2026-09-{1 + i % 25:02d}" for i in range(200)]  # 8 filings a day
    r = evaluate(df)
    assert math.isnan(r.day_shuffled_hit_rate_p)
    assert _strict_loads(r.to_json())["day_shuffled_hit_rate_p"] is None
    assert _top10_shuffled_rates([], [], 100, seed=7) == []


def test_forward_top10_hit_rate_p_ignores_backfill_rows():
    df = _frame(signal=2.0)
    df["forward"] = df["event_day"] <= "2026-09-10"  # 20 filings on each of 10 days
    r = evaluate(df)
    assert r.forward["top10_days"] == 10 and r.forward["day_shuffled_hit_rate_p"] < 0.05
    noisy = df.copy()
    back = ~noisy["forward"]
    noisy.loc[back, "materiality"] = np.random.default_rng(9).permutation(noisy.loc[back, "materiality"].to_numpy())
    assert evaluate(noisy).forward["day_shuffled_hit_rate_p"] == r.forward["day_shuffled_hit_rate_p"]


def test_top10_shuffles_stay_fast_on_a_year_of_busy_days():
    rng = np.random.default_rng(7)
    scores = [rng.uniform(1, 5, 60) for _ in range(250)]
    movers = [rng.random(60) < 0.3 for _ in range(250)]
    start = time_module.perf_counter()
    _top10_shuffled_rates(scores, movers, 2000, seed=7)
    assert time_module.perf_counter() - start < 3
def test_format_report_says_na_when_no_score_has_a_latency():
    df = _frame(signal=1.0, n=200)
    df["latency_ms"] = None
    r = evaluate(df)
    assert np.isnan(r.median_latency_ms)
    text = format_report(r)
    assert _cost_line(text).endswith("median latency n/a")
    assert "nan" not in text
    assert _strict_loads(r.to_json())["median_latency_ms"] is None


def test_format_report_prints_median_latency_in_ms():
    assert _cost_line(format_report(evaluate(_frame(signal=1.0, n=200)))).endswith("median latency 120 ms")


def _cost_line(text: str) -> str:
    return next(line for line in text.splitlines() if line.startswith("Jev cost per filing:"))


# Wed Nov 25 to Mon Nov 30, 2026: closed for Thanksgiving, 1 pm close on Friday Nov 27.
THANKSGIVING_WEEK = [date(2026, 11, d) for d in (25, 27, 30)]


@pytest.mark.parametrize(
    ("accepted", "expected"),
    [
        ("2026-11-27T12:59:59-05:00", date(2026, 11, 27)),  # before the early close: same day
        ("2026-11-27T13:00:00-05:00", date(2026, 11, 30)),  # at the early close: Monday
        ("2026-11-27T15:30:00-05:00", date(2026, 11, 30)),  # before 4 pm but after the session ended
        ("2026-11-25T15:30:00-05:00", date(2026, 11, 25)),  # the Wednesday before is a full day
        ("2026-11-26T10:00:00-05:00", date(2026, 11, 27)),  # Thanksgiving itself: the next session
    ],
)
def test_event_day_on_an_early_close(accepted, expected):
    assert event_day(accepted, THANKSGIVING_WEEK) == expected


def test_format_report_says_how_many_scored_filings_were_never_priced():
    r = replace(evaluate(_frame(signal=1.0, n=100)), unpriced=38, no_ticker=21)
    assert "Filings evaluated: 100 (38 scored filings not priced, 21 with no ticker)" in format_report(r)
    one = replace(r, unpriced=1, no_ticker=0)
    assert "Filings evaluated: 100 (1 scored filing not priced)\n" in format_report(one)


def test_format_report_with_every_filing_priced_adds_nothing():
    assert "Filings evaluated: 100\n" in format_report(evaluate(_frame(signal=1.0, n=100)))


def _directed(n_good: int = 30, n_bad: int = 30, n_mixed: int = 30) -> pd.DataFrame:
    """A frame whose good filings all rose 2% and bad ones all fell 3%; mixed ones split evenly."""
    n = n_good + n_bad + n_mixed
    df = _frame(signal=0.0, n=n)
    df["direction"] = ["good"] * n_good + ["bad"] * n_bad + ["mixed"] * n_mixed
    ar = [0.02] * n_good + [-0.03] * n_bad + [0.01, -0.01] * (n_mixed // 2) + [0.01] * (n_mixed % 2)
    df["abnormal_return"] = ar
    df["abs_ar"] = np.abs(ar)
    return df


def test_by_direction_reports_signed_move_and_hit_rate():
    r = evaluate(_directed())
    assert set(r.by_direction) == {"good", "bad", "mixed"}
    good, bad, mixed = r.by_direction["good"], r.by_direction["bad"], r.by_direction["mixed"]
    assert (good["n"], bad["n"], mixed["n"]) == (30, 30, 30)
    assert good["mean_ar"] == pytest.approx(0.02) and good["hit_rate"] == 1.0
    assert bad["mean_ar"] == pytest.approx(-0.03) and bad["hit_rate"] == 1.0
    assert mixed["mean_ar"] == pytest.approx(0.0, abs=1e-12)
    assert np.isnan(mixed["hit_rate"])  # mixed makes no call on which way the stock goes


def test_by_direction_counts_a_move_the_wrong_way_or_flat_as_a_miss():
    df = _directed()
    good = df.index[df["direction"] == "good"]
    df.loc[good[:6], "abnormal_return"] = -0.02
    df.loc[good[6:9], "abnormal_return"] = 0.0
    r = evaluate(df)
    assert r.by_direction["good"]["hit_rate"] == pytest.approx(21 / 30)


def test_by_direction_leaves_out_small_groups():
    df = _directed()
    df.loc[df.index[:4], "direction"] = "neutral"
    assert "neutral" not in evaluate(df).by_direction


def test_by_direction_clips_both_tails_at_the_cap():
    df = _directed(n_good=150, n_bad=150, n_mixed=0)
    bad = df.index[df["direction"] == "bad"]
    df.loc[bad[0], ["abnormal_return", "abs_ar"]] = [-0.9, 0.9]  # one collapse
    r = evaluate(df)
    assert r.capped == 1
    assert r.by_direction["bad"]["mean_ar"] == pytest.approx((-0.03 * 149 - r.abs_ar_cap) / 150)
    assert r.by_direction["bad"]["mean_ar"] > -0.035


def test_by_direction_hit_rate_is_null_in_json():
    data = _strict_loads(evaluate(_directed()).to_json())
    assert data["by_direction"]["mixed"]["hit_rate"] is None
    assert data["by_direction"]["good"]["hit_rate"] == 1.0


def test_load_frame_carries_the_direction(conn):
    f = make_filing(1)
    db.upsert_filing(conn, f)
    db.upsert_score(conn, make_score(f.accession_no, direction="bad"))
    conn.execute("INSERT INTO outcomes VALUES (?, '2026-10-07', -0.05, 0.01, -0.06, 0.06)", (f.accession_no,))
    assert load_frame(conn)["direction"].tolist() == ["bad"]


def test_format_report_lists_directions_in_a_fixed_order():
    df = _directed(n_good=30, n_bad=30, n_mixed=30)
    df.loc[df.index[:10], "direction"] = "neutral"  # 20 good left
    df["materiality"] = np.linspace(1.0, 2.9, len(df))  # nothing material, so no material hit rate
    lines = format_report(evaluate(df)).splitlines()
    start = lines.index("By direction (5+ filings; scored 3+ hit rate for 20+; CIs 90% family-wise over 2 differences)")
    block = [line for line in lines[start + 1:start + 7] if not line.startswith("    ")]
    assert block == [
        "  good: +2.00% mean move, 100% moved that way, 50% of all did  (n=20)",
        "  bad: -3.00% mean move, 100% moved that way, 50% of all did  (n=30)",
        "  mixed: +0.00% mean move  (n=30)",
        "  neutral: +2.00% mean move  (n=10)",
    ]


def _material_split(n_material: int = 20) -> pd.DataFrame:
    """_directed() with 60 filings per label, the first n_material good and bad ones scored 4 and the rest 2. The
    material ones all moved the way their label says; half the routine ones moved the other way."""
    df = _directed(n_good=60, n_bad=60, n_mixed=60)
    df["materiality"] = 2.0
    for label in ("good", "bad"):
        idx = df.index[df["direction"] == label]
        df.loc[idx[:n_material], "materiality"] = 4.0
        routine = idx[n_material:]
        flipped = routine[: len(routine) // 2]
        df.loc[flipped, "abnormal_return"] = -df.loc[flipped, "abnormal_return"]
    df["abs_ar"] = df["abnormal_return"].abs()
    return df


def test_by_direction_reports_hit_rate_over_material_filings():
    r = evaluate(_material_split())
    good, bad = r.by_direction["good"], r.by_direction["bad"]
    assert good["hit_rate"] == pytest.approx(40 / 60) and bad["hit_rate"] == pytest.approx(40 / 60)
    assert (good["material_n"], good["material_hit_rate"]) == (20, 1.0)
    assert (bad["material_n"], bad["material_hit_rate"]) == (20, 1.0)


def test_by_direction_counts_score_three_as_material():
    df = _material_split()
    df.loc[df["materiality"] == 4.0, "materiality"] = MATERIAL_SCORE
    assert evaluate(df).by_direction["good"]["material_n"] == 20


def test_by_direction_material_hit_rate_needs_enough_filings():
    data = _strict_loads(evaluate(_material_split(n_material=10)).to_json())
    assert data["by_direction"]["good"]["material_n"] == 10  # kept, so a reader sees why the rate is missing
    assert data["by_direction"]["good"]["material_hit_rate"] is None


def test_by_direction_material_hit_rate_starts_at_min_material_hit():
    below = evaluate(_material_split(n_material=MIN_MATERIAL_HIT - 1)).by_direction["good"]
    assert below["material_n"] == MIN_MATERIAL_HIT - 1
    assert np.isnan(below["material_hit_rate"]) and np.isnan(below["material_base_rate"])
    assert np.isnan(below["material_hit_diff_ci_low"]) and np.isnan(below["material_hit_diff_ci_high"])
    at = evaluate(_material_split(n_material=MIN_MATERIAL_HIT)).by_direction["good"]
    assert at["material_hit_rate"] == 1.0
    assert math.isfinite(at["material_base_rate"]) and math.isfinite(at["material_hit_diff_ci_low"])


def test_by_direction_all_filings_hit_rate_still_needs_only_min_group():
    df = _directed(n_good=MIN_GROUP, n_bad=30, n_mixed=30)
    df["materiality"] = 4.0
    good = evaluate(df).by_direction["good"]
    assert good["hit_rate"] == 1.0
    assert np.isnan(good["material_hit_rate"])  # 5 material good filings is too few for the material rate


def test_by_direction_material_hit_rate_is_null_for_labels_without_a_call():
    df = _material_split()
    df.loc[df["direction"] == "mixed", "materiality"] = 4.0
    data = _strict_loads(evaluate(df).to_json())
    assert data["by_direction"]["mixed"]["material_n"] == 60
    assert data["by_direction"]["mixed"]["material_hit_rate"] is None


def test_by_direction_base_rate_is_the_share_of_all_filings_that_moved_that_way():
    r = evaluate(_directed(n_good=40, n_bad=20, n_mixed=30))  # 40 + 15 rose, 20 + 15 fell
    assert r.by_direction["good"]["base_rate"] == pytest.approx(55 / 90)
    assert r.by_direction["bad"]["base_rate"] == pytest.approx(35 / 90)


def test_by_direction_base_rate_counts_a_flat_move_for_neither_side():
    df = _directed()
    df.loc[df.index[:10], "abnormal_return"] = 0.0  # ten good filings that didn't move
    r = evaluate(df)
    assert r.by_direction["good"]["base_rate"] == pytest.approx(35 / 90)
    assert r.by_direction["bad"]["base_rate"] == pytest.approx(45 / 90)


def test_by_direction_material_base_rate_is_over_every_material_filing():
    df = _material_split()
    rising_mixed = df.index[(df["direction"] == "mixed") & (df["abnormal_return"] > 0)]
    df.loc[rising_mixed, "materiality"] = 4.0  # 20 good + 30 mixed rose, 20 bad fell
    by_direction = evaluate(df).by_direction
    good, bad = by_direction["good"], by_direction["bad"]
    assert good["material_base_rate"] == pytest.approx(50 / 70)
    assert bad["material_base_rate"] == pytest.approx(20 / 70)


def test_by_direction_base_rates_are_null_where_there_is_no_hit_rate():
    data = _strict_loads(evaluate(_material_split(n_material=10)).to_json())
    assert data["by_direction"]["mixed"]["base_rate"] is None
    assert data["by_direction"]["mixed"]["material_base_rate"] is None
    assert data["by_direction"]["good"]["base_rate"] is not None
    assert data["by_direction"]["good"]["material_base_rate"] is None  # too few material good filings


def test_format_report_shows_material_hit_rate_where_there_is_one():
    lines = format_report(evaluate(_material_split())).splitlines()
    good = next(line for line in lines if line.startswith("  good:"))
    assert good.endswith("67% moved that way, 50% of all did (100% of 20 scored 3+, 50% of all scored 3+ did)  (n=60)")
    mixed = next(line for line in lines if line.startswith("  mixed:"))
    assert "scored" not in mixed
    few = format_report(evaluate(_material_split(n_material=10))).splitlines()
    assert "scored" not in next(line for line in few if line.startswith("  good:"))


def test_format_report_leaves_out_base_rates_a_report_does_not_have():
    r = evaluate(_material_split())
    for v in r.by_direction.values():
        v["base_rate"] = v["material_base_rate"] = float("nan")
    good = next(line for line in format_report(r).splitlines() if line.startswith("  good:"))
    assert good.endswith("67% moved that way (100% of 20 scored 3+)  (n=60)")


def _noise_direction(n: int = 200, seed: int = 3) -> pd.DataFrame:
    """Labels and signed moves drawn independently: a direction call with no skill at all."""
    rng = np.random.default_rng(seed)
    df = _frame(signal=0.0, n=n)
    df["direction"] = rng.choice(["good", "bad"], size=n)
    ar = rng.choice([-0.02, 0.02], size=n)
    df["abnormal_return"] = ar
    df["abs_ar"] = np.abs(ar)
    df["materiality"] = rng.choice([2.0, 4.0], size=n)
    return df


def test_by_direction_hit_diff_interval_spans_zero_for_a_label_with_no_skill():
    for label in ("good", "bad"):
        v = evaluate(_noise_direction()).by_direction[label]
        assert v["hit_diff_ci_low"] < 0 < v["hit_diff_ci_high"]
        assert v["material_hit_diff_ci_low"] < 0 < v["material_hit_diff_ci_high"]


def test_by_direction_hit_diff_interval_is_above_zero_for_a_label_that_is_always_right():
    df = _noise_direction()
    df["abnormal_return"] = np.where(df["direction"] == "good", 0.02, -0.02)
    df["abs_ar"] = df["abnormal_return"].abs()
    r = evaluate(df)
    assert r.direction_ci_k == 4  # clears 0 even at the family-wise level
    for label in ("good", "bad"):
        v = r.by_direction[label]
        assert 0 < v["hit_diff_ci_low"] <= v["hit_diff_ci_high"]
        assert 0 < v["material_hit_diff_ci_low"] <= v["material_hit_diff_ci_high"]


def test_by_direction_hit_diff_interval_covers_the_point_gap():
    v = evaluate(_noise_direction()).by_direction["good"]
    gap = v["hit_rate"] - v["base_rate"]
    assert v["hit_diff_ci_low"] <= gap <= v["hit_diff_ci_high"]


def test_by_direction_hit_diff_intervals_are_null_where_there_is_no_hit_rate():
    data = _strict_loads(evaluate(_material_split(n_material=10)).to_json())
    mixed, good = data["by_direction"]["mixed"], data["by_direction"]["good"]
    assert all(mixed[k] is None for k in ("hit_diff_ci_low", "hit_diff_ci_high",
                                           "material_hit_diff_ci_low", "material_hit_diff_ci_high"))
    assert good["hit_diff_ci_low"] is not None
    assert good["material_hit_diff_ci_low"] is None and good["material_hit_diff_ci_high"] is None


def test_by_direction_hit_diff_interval_is_reproducible_for_a_seed():
    df = _noise_direction()
    a, b = evaluate(df, seed=11).by_direction["good"], evaluate(df, seed=11).by_direction["good"]
    assert (a["hit_diff_ci_low"], a["hit_diff_ci_high"]) == (b["hit_diff_ci_low"], b["hit_diff_ci_high"])


def test_format_report_shows_hit_diff_interval_under_each_called_label():
    lines = format_report(evaluate(_noise_direction())).splitlines()
    i = next(i for i, line in enumerate(lines) if line.startswith("  good:"))
    assert "By direction (5+ filings; scored 3+ hit rate for 20+; CIs 90% family-wise over 4 differences)" in lines
    assert lines[i + 1].startswith("    minus all filings: CI ")
    assert "(no clear difference)" in lines[i + 1]
    assert "; scored 3+ minus all scored 3+: CI " in lines[i + 1]
    few = format_report(evaluate(_material_split(n_material=10))).splitlines()
    i = next(i for i, line in enumerate(few) if line.startswith("  good:"))
    assert few[i + 1].startswith("    minus all filings: ") and "scored" not in few[i + 1]
    mixed = next(i for i, line in enumerate(few) if line.startswith("  mixed:"))
    assert not few[mixed + 1].startswith("    ")


def test_format_report_shows_n_a_for_a_hit_diff_interval_a_report_does_not_have():
    r = evaluate(_material_split())
    for v in r.by_direction.values():
        for k in ("hit_diff_ci_low", "hit_diff_ci_high", "material_hit_diff_ci_low", "material_hit_diff_ci_high"):
            v.pop(k)
    lines = format_report(r).splitlines()
    i = next(i for i, line in enumerate(lines) if line.startswith("  good:"))
    assert lines[i + 1] == "    minus all filings: CI n/a; scored 3+ minus all scored 3+: CI n/a"
    # A report written before the family-wise level has no k, and its intervals were plain 90% ones.
    old = format_report(replace(r, direction_ci_k=0, direction_ci_level=float("nan"))).splitlines()
    assert "By direction (5+ filings; scored 3+ hit rate for 20+)" in old
    i = next(i for i, line in enumerate(old) if line.startswith("  good:"))
    assert old[i + 1] == "    minus all filings: 90% CI n/a; scored 3+ minus all scored 3+: 90% CI n/a"


def _one_called_label() -> pd.DataFrame:
    """_noise_direction() with its bad labels made mixed and nothing material: one hit-rate difference in all."""
    df = _noise_direction()
    df["direction"] = df["direction"].replace({"bad": "mixed"})
    df["materiality"] = 2.0
    return df


def test_direction_family_counts_every_reported_hit_rate_difference():
    r = evaluate(_noise_direction())  # good and bad, each with a material hit rate
    assert r.direction_ci_k == 4
    assert r.direction_ci_level == pytest.approx(1 - 0.10 / 4)
    few = evaluate(_material_split(n_material=10))  # good and bad, neither with a material hit rate
    assert few.direction_ci_k == 2


def test_a_single_hit_rate_difference_keeps_the_plain_90_interval():
    df = _one_called_label()
    r = evaluate(df)
    assert r.direction_ci_k == 1 and r.direction_ci_level == pytest.approx(0.90)
    g = df.sort_values("accession_no", kind="stable")  # evaluate's row order, which fixes each resample's draws
    good = r.by_direction["good"]
    assert (good["hit_diff_ci_low"], good["hit_diff_ci_high"]) == \
        bootstrap_hit_diff_ci(g["direction"] == "good", np.sign(g["abnormal_return"]) == 1)
    lines = format_report(r).splitlines()
    assert "By direction (5+ filings; scored 3+ hit rate for 20+)" in lines
    i = next(i for i, line in enumerate(lines) if line.startswith("  good:"))
    assert lines[i + 1].startswith("    minus all filings: 90% CI ")


def test_more_hit_rate_differences_widen_each_interval():
    one = evaluate(_one_called_label()).by_direction["good"]
    df = _noise_direction()
    df["materiality"] = 2.0
    two = evaluate(df).by_direction["good"]  # good's own rows and base rate are unchanged; bad is now called too
    assert two["hit_diff_ci_low"] < one["hit_diff_ci_low"] and two["hit_diff_ci_high"] > one["hit_diff_ci_high"]


def test_no_called_label_leaves_the_direction_family_undefined():
    r = evaluate(_directed(n_good=0, n_bad=0, n_mixed=60))
    assert r.direction_ci_k == 0 and np.isnan(r.direction_ci_level)
    assert _strict_loads(r.to_json())["direction_ci_level"] is None


def test_format_report_omits_by_direction_block_when_empty():
    df = _directed()
    df["direction"] = [f"d{i % 30}" for i in range(len(df))]  # 3 filings each, none qualify
    assert "By direction" not in format_report(evaluate(df))


def _confident(n: int = 200, seed: int = 3) -> pd.DataFrame:
    """Half the filings carry confidence 0.9 and track their score; the other half carry 0.4 and are noise.
    Direction: good and bad throughout, right every time when confident and wrong every time otherwise."""
    df = _frame(signal=0.0, n=n, seed=seed)
    rng = np.random.default_rng(seed + 100)  # not _frame's seed, whose first draw is the scores
    sure = np.arange(n) % 2 == 0
    df["materiality_confidence"] = np.where(sure, 0.9, 0.4)
    df["direction_confidence"] = np.where(sure, 0.8, 0.3)
    move = np.where(sure, 0.005 * df["materiality"], rng.uniform(0.0, 0.03, n))
    df["direction"] = np.where(np.arange(n) % 4 < 2, "good", "bad")
    sign = np.where(df["direction"] == "good", 1.0, -1.0) * np.where(sure, 1.0, -1.0)
    df["abnormal_return"] = sign * move
    df["abs_ar"] = move
    return df


def test_by_confidence_splits_ranking_and_hit_rate_at_the_median():
    c = evaluate(_confident()).by_confidence
    m, d = c["materiality"], c["direction"]
    assert m["median"] == pytest.approx(0.65) and d["median"] == pytest.approx(0.55)
    assert (m["low"]["n"], m["high"]["n"]) == (100, 100)
    assert m["high"]["spearman"] == pytest.approx(1.0) and abs(m["low"]["spearman"]) < 0.3
    assert m["high"]["gap_ratio"] > 2 > m["low"]["gap_ratio"]
    assert (d["low"]["n"], d["high"]["n"]) == (100, 100)
    assert (d["low"]["hit_rate"], d["high"]["hit_rate"]) == (0.0, 1.0)


def test_by_confidence_direction_ignores_labels_without_a_call():
    df = _confident()
    df.loc[df.index[:40], "direction"] = "mixed"
    d = evaluate(df).by_confidence["direction"]
    assert d["low"]["n"] + d["high"]["n"] == 160


def test_by_confidence_ties_at_the_median_go_to_the_high_half():
    df = _confident()
    df["materiality_confidence"] = [0.2] * 30 + [0.4] * 100 + [0.9] * 70
    m = evaluate(df).by_confidence["materiality"]
    assert m["median"] == pytest.approx(0.4)
    assert (m["low"]["n"], m["high"]["n"]) == (30, 170)


def test_by_confidence_is_left_out_without_enough_confidences():
    df = _confident()
    df.loc[df.index[: len(df) - 2 * MIN_CONFIDENCE_HALF + 1], ["materiality_confidence", "direction_confidence"]] = None
    assert evaluate(df).by_confidence == {}
    assert evaluate(_frame(signal=1.0)).by_confidence == {}  # older frames carry no confidence at all


def test_by_confidence_is_left_out_when_one_side_is_too_small():
    df = _confident()
    df["materiality_confidence"] = 0.9
    df.loc[df.index[:MIN_CONFIDENCE_HALF - 1], "materiality_confidence"] = 0.4
    assert "materiality" not in evaluate(df).by_confidence


def test_by_confidence_in_json_and_terminal():
    r = evaluate(_confident())
    data = _strict_loads(r.to_json())
    assert data["by_confidence"]["direction"]["high"] == {"n": 100, "hit_rate": 1.0}
    lines = format_report(r).splitlines()
    start = lines.index("By Jev's confidence (split at the median)")
    block = lines[start + 1:start + 7]
    assert block[0].startswith("  materiality below 0.65: Spearman ") and block[0].endswith("(n=100)")
    assert block[1].startswith("  materiality 0.65+: Spearman 1.00, top 10% vs bottom 50% ")
    assert block[2].startswith("  materiality high minus low Spearman: 90% CI +")
    assert "no clear difference" not in block[2]
    assert block[3:] == [
        "  direction below 0.55: 0% of good and bad calls moved that way  (n=100)",
        "  direction 0.55+: 100% of good and bad calls moved that way  (n=100)",
        "  direction high minus low hit rate: 90% CI +100% to +100%",
    ]
    assert "By Jev's confidence" not in format_report(evaluate(_frame(signal=1.0)))


def test_by_confidence_interval_excludes_0_when_the_confident_half_is_better():
    c = evaluate(_confident()).by_confidence
    m, d = c["materiality"], c["direction"]
    assert 0.5 < m["spearman_diff_ci_low"] <= m["spearman_diff_ci_high"] <= 1.3
    # Every confident call is right and every other one wrong, so no resample can change the difference.
    assert (d["hit_rate_diff_ci_low"], d["hit_rate_diff_ci_high"]) == (1.0, 1.0)


def test_by_confidence_interval_spans_0_when_confidence_means_nothing():
    df = _frame(signal=1.0, n=300, seed=5)
    rng = np.random.default_rng(11)
    df["materiality_confidence"] = rng.uniform(0, 1, len(df))
    df["direction_confidence"] = rng.uniform(0, 1, len(df))
    c = evaluate(df).by_confidence
    assert c["materiality"]["spearman_diff_ci_low"] < 0 < c["materiality"]["spearman_diff_ci_high"]
    assert c["direction"]["hit_rate_diff_ci_low"] < 0 < c["direction"]["hit_rate_diff_ci_high"]


def test_by_confidence_interval_is_null_when_a_half_never_ranks():
    df = _confident()
    sure = df["materiality_confidence"] == 0.9
    df.loc[sure, "materiality"] = 3.0  # the confident half is all one score, so its Spearman is never defined
    data = _strict_loads(evaluate(df).to_json())["by_confidence"]["materiality"]
    assert data["spearman_diff_ci_low"] is None and data["spearman_diff_ci_high"] is None


def test_row_spearman_matches_spearman_with_ties_and_constant_rows():
    rng = np.random.default_rng(4)
    x = rng.integers(1, 6, size=(50, 12)).astype(float)  # integer scores, so plenty of ties
    y = rng.normal(size=(50, 12))
    x[0] = 3.0  # a constant row has no rank order
    got = _row_spearman(x, y)
    want = [spearman(pd.Series(a), pd.Series(b)) for a, b in zip(x, y, strict=True)]
    assert np.isnan(got[0]) and np.isnan(want[0])
    np.testing.assert_allclose(got[1:], want[1:])


def test_row_ranks_match_pandas_row_ranks_with_ties():
    rng = np.random.default_rng(11)
    x = rng.integers(1, 6, size=(40, 30)).astype(float)  # scores 1-5, so most values are tied
    x[0] = 2.0  # one value across the row: every entry shares the middle rank
    x[1, :5] = [-0.0, 0.0, 0.0, 1.0, -0.0]  # signed zeros compare equal, as pandas ranks them
    np.testing.assert_array_equal(_row_ranks(x), pd.DataFrame(x).rank(axis=1).to_numpy())


def test_row_ranks_leave_nan_padding_out_of_the_ranks():
    rng = np.random.default_rng(12)
    x = rng.normal(size=(25, 20)).round(1)  # rounded, so continuous values tie too
    for row, length in enumerate(rng.integers(1, 21, size=25)):
        x[row, length:] = np.nan
    x[3, [0, 4, 9]] = np.nan  # a gap inside a row, not only padding at its end
    got = _row_ranks(x)
    np.testing.assert_array_equal(got, pd.DataFrame(x).rank(axis=1).to_numpy())
    assert np.array_equal(np.isnan(got), np.isnan(x))


def _pandas_row_ranks(x: np.ndarray) -> np.ndarray:
    return pd.DataFrame(x).rank(axis=1).to_numpy(copy=True)


def _year_of_tied_scores() -> tuple[pd.Series, pd.Series, pd.Series]:
    df = _frame(signal=1.0, n=15000)
    df["event_day"] = [f"d{i % 250:03d}" for i in range(len(df))]
    return df["materiality"], df["abs_ar"], df["event_day"]


def test_spearman_intervals_are_unchanged_by_the_numpy_ranks(monkeypatch):
    df = _frame(signal=1.0, n=600)
    df["event_day"] = [f"d{i % 40:03d}" for i in range(len(df))]
    score, move, days = df["materiality"], df["abs_ar"], df["event_day"]
    halves = ((score[:300], move[:300]), (score[300:], move[300:]))

    def intervals():
        return (bootstrap_spearman_ci(score, move), bootstrap_spearman_ci_by_day(score, move, days),
                bootstrap_spearman_diff_ci(*halves))

    got = intervals()
    monkeypatch.setattr("tape.evaluate._row_ranks", _pandas_row_ranks)
    assert got == intervals()


def test_numpy_ranks_make_the_spearman_intervals_faster_on_a_year(monkeypatch):
    score, move, days = _year_of_tied_scores()

    def seconds():
        start = time_module.perf_counter()
        bootstrap_spearman_ci(score, move, resamples=300)
        bootstrap_spearman_ci_by_day(score, move, days, resamples=300)
        return time_module.perf_counter() - start

    fast = seconds()
    monkeypatch.setattr("tape.evaluate._row_ranks", _pandas_row_ranks)
    assert fast < 0.75 * seconds()


def test_row_ranks_of_an_empty_draw():
    assert _row_ranks(np.empty((0, 5))).shape == (0, 5)
    assert _row_ranks(np.empty((3, 0))).shape == (3, 0)


def test_bootstrap_spearman_diff_ci_on_identical_halves_spans_0():
    x = pd.Series(np.arange(40, dtype=float))
    y = pd.Series(np.random.default_rng(2).normal(size=40))
    low, high = bootstrap_spearman_diff_ci((x, y), (x, y))
    assert low < 0 < high


def test_bootstrap_rate_diff_ci_is_reproducible_and_ordered():
    low = pd.Series([True] * 40 + [False] * 60)
    high = pd.Series([True] * 70 + [False] * 30)
    ci = bootstrap_rate_diff_ci(low, high)
    assert ci == bootstrap_rate_diff_ci(low, high)
    assert 0.15 < ci[0] < 0.3 < ci[1] < 0.45


def test_format_report_flags_a_confidence_interval_that_spans_0():
    r = evaluate(_confident())
    r.by_confidence["materiality"] |= {"spearman_diff_ci_low": -0.08, "spearman_diff_ci_high": 0.21}
    r.by_confidence["direction"] |= {"hit_rate_diff_ci_low": float("nan"), "hit_rate_diff_ci_high": float("nan")}
    text = format_report(r)
    assert "  materiality high minus low Spearman: 90% CI -0.08 to +0.21 (no clear difference)" in text
    assert "  direction high minus low hit rate: 90% CI n/a" in text


def test_format_report_shows_n_a_for_a_split_without_an_interval():
    r = evaluate(_confident())
    for split in r.by_confidence.values():  # as read back from a report written before the interval
        for key in [k for k in split if "_diff_ci_" in k]:
            del split[key]
    text = format_report(r)
    assert "  materiality high minus low Spearman: 90% CI n/a" in text
    assert "  direction high minus low hit rate: 90% CI n/a" in text


def test_load_frame_carries_the_confidences(conn):
    f = make_filing(1)
    db.upsert_filing(conn, f)
    db.upsert_score(conn, make_score(f.accession_no, materiality_confidence=0.7, direction_confidence=None))
    conn.execute("INSERT INTO outcomes VALUES (?, '2026-10-07', -0.05, 0.01, -0.06, 0.06)", (f.accession_no,))
    row = load_frame(conn).iloc[0]
    assert row["materiality_confidence"] == 0.7 and pd.isna(row["direction_confidence"])


@pytest.mark.parametrize("ci", [bootstrap_gap_ci, bootstrap_spearman_ci])
@pytest.mark.parametrize("chunk", [1, 37, 100])
def test_chunked_bootstrap_draws_match_one_batch(monkeypatch, ci, chunk):
    # Drawing the resamples a chunk at a time must give the very draws one big batch would, so reports written
    # before chunking don't shift. 37 doesn't divide 1000, so the last chunk is a short one.
    df = _frame(signal=1.0, n=300)
    monkeypatch.setattr("tape.evaluate.BOOTSTRAP_CHUNK", 1000)
    whole = ci(df["materiality"], df["abs_ar"])
    monkeypatch.setattr("tape.evaluate.BOOTSTRAP_CHUNK", chunk)
    assert ci(df["materiality"], df["abs_ar"]) == whole


def _peak_bytes(fn, *args) -> int:
    tracemalloc.start()
    try:
        fn(*args)
        return tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


@pytest.mark.parametrize("ci", [bootstrap_gap_ci, bootstrap_spearman_ci])
def test_bootstrap_memory_scales_with_the_chunk_not_the_resamples(monkeypatch, ci):
    # Peak memory is a few chunk x n arrays, so drawing 100 resamples at a time instead of all 1000 should cut it
    # about tenfold (one batch of 1000 on 4,000 filings peaks at hundreds of MB).
    df = _frame(signal=1.0, n=4000)
    args = (df["materiality"], df["abs_ar"])
    monkeypatch.setattr("tape.evaluate.BOOTSTRAP_CHUNK", 1000)
    whole = _peak_bytes(ci, *args)
    monkeypatch.setattr("tape.evaluate.BOOTSTRAP_CHUNK", 100)
    assert _peak_bytes(ci, *args) * 5 < whole


@pytest.mark.parametrize("chunk", [1, 37, 100])
def test_chunked_draws_leave_every_interval_in_the_report_unchanged(monkeypatch, chunk):
    # Covers the two-sample bootstraps too: the confidence splits draw the high half's resamples and then the low
    # half's from one generator, so chunking must keep that order across both halves.
    df = _frame(signal=1.0, n=300)
    rng = np.random.default_rng(3)
    df["materiality_confidence"] = rng.uniform(0, 1, len(df))
    df["direction_confidence"] = rng.uniform(0, 1, len(df))
    monkeypatch.setattr("tape.evaluate.BOOTSTRAP_CHUNK", 1000)
    whole = evaluate(df).to_json()
    monkeypatch.setattr("tape.evaluate.BOOTSTRAP_CHUNK", chunk)
    chunked = evaluate(df)
    assert chunked.to_json() == whole
    assert {"materiality", "direction"} <= set(chunked.by_confidence)


def test_lift_diff_bootstrap_memory_scales_with_the_chunk(monkeypatch):
    df = _frame(signal=1.0, n=4000)
    args = (df["materiality"], df["abs_ar"], rule_flag(df["items"]))
    monkeypatch.setattr("tape.evaluate.BOOTSTRAP_CHUNK", 1000)
    whole = _peak_bytes(bootstrap_lift_diff_ci, *args)
    monkeypatch.setattr("tape.evaluate.BOOTSTRAP_CHUNK", 100)
    assert _peak_bytes(bootstrap_lift_diff_ci, *args) * 5 < whole


def _event_frame(score: np.ndarray, move: np.ndarray, event: str = "mna") -> pd.DataFrame:
    df = _frame(signal=1.0, n=len(score))
    df["event"], df["materiality"], df["abs_ar"], df["abnormal_return"] = event, score, move, move
    return df


def test_event_spearman_interval_spans_0_when_score_and_move_are_unrelated():
    rng = np.random.default_rng(11)
    r = evaluate(_event_frame(rng.uniform(1, 5, 60), np.abs(rng.normal(0, 0.02, 60))))
    v = r.by_event["mna"]
    assert v["spearman_ci_low"] < 0 < v["spearman_ci_high"]
    assert v["spearman_ci_low"] < v["spearman"] < v["spearman_ci_high"]


def test_event_spearman_interval_clears_0_when_score_ranks_the_move_perfectly():
    score = np.linspace(1, 5, 40)
    r = evaluate(_event_frame(score, score / 100))
    v = r.by_event["mna"]
    assert v["spearman"] == pytest.approx(1.0)
    assert 0 < v["spearman_ci_low"] <= v["spearman_ci_high"] <= 1


def test_event_spearman_interval_matches_bootstrap_over_the_event_rows():
    df = _frame(signal=1.0, n=200)
    r = evaluate(df)
    g = df.sort_values("accession_no", kind="stable")  # evaluate's row order, which fixes each resample's draws
    g = g[g["event"] == "mna"]
    assert r.event_spearman_k == 3  # mna, earnings_guidance and other all clear MIN_EVENT_SPEARMAN
    assert r.event_ci_level == pytest.approx(1 - 0.10 / 3)
    assert (r.by_event["mna"]["spearman_ci_low"], r.by_event["mna"]["spearman_ci_high"]) == \
        bootstrap_spearman_ci(g["materiality"], g["abs_ar"], level=r.event_ci_level)


def test_a_single_ranked_event_keeps_the_plain_90_interval():
    df = _frame(signal=1.0, n=200)
    df["event"] = ["mna"] * 190 + ["restructuring"] * 10  # restructuring is under MIN_EVENT_SPEARMAN
    r = evaluate(df)
    assert r.event_spearman_k == 1 and r.event_ci_level == pytest.approx(0.90)
    g = df.sort_values("accession_no", kind="stable")
    g = g[g["event"] == "mna"]
    assert (r.by_event["mna"]["spearman_ci_low"], r.by_event["mna"]["spearman_ci_high"]) == \
        bootstrap_spearman_ci(g["materiality"], g["abs_ar"])
    assert "By event (5+ filings; Spearman for 20+)" in format_report(r).splitlines()
    assert "mna: " in format_report(r) and "(90% CI +" in format_report(r)


def test_more_ranked_events_widen_each_event_interval():
    df = _frame(signal=1.0, n=400)
    df["event"] = ["mna"] * 200 + ["earnings_guidance"] * 200
    two = evaluate(df).by_event["mna"]
    df["event"] = ["mna"] * 200 + [f"e{i % 8}" for i in range(200)]  # 25 filings each: nine ranked events
    nine = evaluate(df)
    assert nine.event_spearman_k == 9
    wide = nine.by_event["mna"]
    assert wide["spearman_ci_low"] < two["spearman_ci_low"] and wide["spearman_ci_high"] > two["spearman_ci_high"]


def test_a_perfectly_ranked_event_still_clears_0_family_wise():
    df = _frame(signal=1.0, n=400)
    df["event"] = ["mna"] * 50 + [f"e{i % 7}" for i in range(350)]  # eight ranked events
    mna = df["event"] == "mna"
    df.loc[mna, "abs_ar"] = df.loc[mna, "materiality"] / 100  # move rises exactly with the score
    r = evaluate(df)
    assert r.event_spearman_k == 8
    assert r.by_event["mna"]["spearman"] == pytest.approx(1.0)
    assert r.by_event["mna"]["spearman_ci_low"] > 0


def test_no_ranked_event_leaves_the_family_level_undefined():
    df = _frame(signal=1.0, n=200)
    df["event"] = [f"e{i % 20}" for i in range(200)]  # 10 filings each: listed, none ranked
    r = evaluate(df)
    assert r.event_spearman_k == 0 and np.isnan(r.event_ci_level)
    assert _strict_loads(r.to_json())["event_ci_level"] is None


def test_events_under_the_spearman_threshold_get_no_interval():
    df = _frame(signal=1.0, n=200)
    df["event"] = ["mna"] * 170 + ["restructuring"] * 10 + ["legal_regulatory"] * 20
    r = evaluate(df)
    assert np.isnan(r.by_event["restructuring"]["spearman_ci_low"])
    assert np.isnan(r.by_event["restructuring"]["spearman_ci_high"])
    assert np.isfinite(r.by_event["legal_regulatory"]["spearman_ci_low"])
    data = _strict_loads(r.to_json())
    assert data["by_event"]["restructuring"]["spearman_ci_low"] is None


def test_format_report_prints_each_event_spearman_interval():
    df = _frame(signal=1.0, n=200)
    df["event"] = ["mna"] * 170 + ["restructuring"] * 10 + ["legal_regulatory"] * 20
    r = evaluate(df)
    r.by_event["mna"].update(spearman=0.31, spearman_ci_low=0.12, spearman_ci_high=0.48)
    r.by_event["legal_regulatory"].update(spearman=0.2, spearman_ci_low=-0.15, spearman_ci_high=0.52)
    lines = {line.split(":")[0].strip(): line for line in format_report(r).splitlines() if line.startswith("  ")}
    assert "Spearman 0.31 (CI +0.12 to +0.48)  (n=170)" in lines["mna"]
    assert "(CI -0.15 to +0.52, spans 0)" in lines["legal_regulatory"]
    assert "Spearman n/a  (n=10)" in lines["restructuring"]


def test_format_report_says_na_for_an_event_interval_no_resample_defined():
    r = evaluate(_frame(signal=1.0, n=200))
    r.by_event["mna"].update(spearman_ci_low=float("nan"), spearman_ci_high=float("nan"))
    mna = next(line for line in format_report(r).splitlines() if line.startswith("  mna:"))
    assert "(CI n/a)" in mna and "nan" not in mna


@pytest.mark.parametrize(
    ("scored_at", "day", "forward"),
    [
        ("2026-10-06T19:59:59Z", "2026-10-06", True),   # 3:59:59 pm ET, before the close
        ("2026-10-06T20:00:00Z", "2026-10-06", False),  # at the close: the move is known
        ("2026-10-06T23:30:00Z", "2026-10-07", True),   # after hours, judged on the next day
        ("2027-01-15T14:00:00Z", "2026-10-07", False),  # a backfill months later
        ("2026-11-27T17:30:00Z", "2026-11-27", True),   # 12:30 pm on the early close
        ("2026-11-27T18:00:00Z", "2026-11-27", False),  # 1:00 pm, the early close itself
    ],
)
def test_is_forward(scored_at, day, forward):
    assert is_forward(scored_at, day) is forward


def test_load_frame_marks_filings_scored_before_their_close_as_forward(conn):
    for i, scored_at in ((1, "2026-10-07T14:00:00Z"), (2, "2026-12-01T03:00:00Z")):
        f = make_filing(i)
        db.upsert_filing(conn, f)
        db.upsert_score(conn, make_score(f.accession_no))
        conn.execute("UPDATE scores SET scored_at = ? WHERE accession_no = ?", (scored_at, f.accession_no))
        conn.execute("INSERT INTO outcomes VALUES (?, '2026-10-07', 0.05, 0.01, 0.04, 0.04)", (f.accession_no,))
    df = load_frame(conn).sort_values("accession_no")
    assert df["forward"].tolist() == [True, False]


def test_forward_block_is_empty_below_min_outcomes_but_counts():
    df = _frame(signal=2.0)
    df["forward"] = False
    df.loc[df.index[:MIN_OUTCOMES - 1], "forward"] = True
    r = evaluate(df)
    assert r.forward_n == MIN_OUTCOMES - 1 and r.forward == {}
    assert _strict_loads(r.to_json())["forward"] == {}
    assert f"{MIN_OUTCOMES - 1} filings; metrics from {MIN_OUTCOMES}" in format_report(r)


def test_forward_block_repeats_the_headline_metrics_over_forward_filings():
    df = _frame(signal=2.0)
    df["forward"] = np.arange(len(df)) < 100  # 5 on each of the 20 event days
    r = evaluate(df)
    f = r.forward
    assert r.forward_n == f["n"] == 100
    fwd = df[df["forward"]]
    assert f["spearman"] == pytest.approx(spearman(fwd["materiality"], fwd["abs_ar"]))
    assert f["spearman"] > 0.3 and f["gap_ratio"] > 1.5
    assert f["gap_ci_low"] < f["gap_ratio"] < f["gap_ci_high"]
    assert f["spearman_ci_low"] < f["spearman"] < f["spearman_ci_high"]
    # 100 filings over 20 days is 5 a day: no day has more than DAILY_PICKS, so no top-10 rate.
    assert f["top10_days"] == 0 and math.isnan(f["hit_rate_top10_daily"])
    assert _strict_loads(r.to_json())["forward"]["hit_rate_top10_daily"] is None
    text = format_report(r)
    assert "Live forward period (scored before the event day's close): 100 filings" in text
    assert "  Spearman score vs move: " in text.split("Live forward period")[1]


def test_forward_intervals_resample_whole_forward_days():
    df = _frame(signal=2.0)
    df["forward"] = np.arange(len(df)) < 100  # 5 on each of the 20 event days
    r = evaluate(df)
    f, fwd = r.forward, df[df["forward"]].sort_values("accession_no", kind="stable")
    move = winsorize(df.sort_values("accession_no", kind="stable")["abs_ar"])[0].loc[fwd.index]
    assert f["ci_days"] == 20
    assert (f["gap_ci_low"], f["gap_ci_high"]) == pytest.approx(
        bootstrap_gap_ci_by_day(fwd["materiality"], move, fwd["event_day"]))
    assert (f["spearman_ci_low"], f["spearman_ci_high"]) == pytest.approx(
        bootstrap_spearman_ci_by_day(fwd["materiality"], fwd["abs_ar"], fwd["event_day"]))
    assert "90% CI " in format_report(r).split("Live forward period")[1]
    assert " over 20 days" in format_report(r).split("Live forward period")[1]
    # Scrambling the backfill scores (the cap stays put) leaves the forward intervals alone.
    noisy = df.copy()
    back = ~noisy["forward"]
    noisy.loc[back, "materiality"] = np.random.default_rng(9).permutation(noisy.loc[back, "materiality"].to_numpy())
    g = evaluate(noisy).forward
    assert (g["gap_ci_low"], g["spearman_ci_high"]) == (f["gap_ci_low"], f["spearman_ci_high"])


def test_forward_intervals_are_na_on_too_few_forward_days():
    df = _frame(signal=2.0)
    days = df["event_day"].isin(sorted(df["event_day"].unique())[:MIN_CI_DAYS - 1])
    df["forward"] = days  # 20 filings on each of 9 days
    r = evaluate(df)
    assert r.forward["ci_days"] == MIN_CI_DAYS - 1 and math.isfinite(r.forward["gap_ratio"])
    assert math.isnan(r.forward["gap_ci_low"]) and math.isnan(r.forward["spearman_ci_high"])
    assert math.isfinite(r.forward["jev_lift_same_budget"]) and math.isnan(r.forward["lift_diff_ci_low"])
    forward = format_report(r).split("Live forward period")[1]
    assert forward.count("90% CI n/a") == 3 and "nan" not in forward


def test_forward_block_has_a_top10_rate_on_busy_forward_days():
    df = _frame(signal=2.0)
    df["forward"] = True
    r = evaluate(df)
    assert r.forward["top10_days"] == r.top10_days
    assert r.forward["hit_rate_top10_daily"] == pytest.approx(r.hit_rate_top10_daily)
    assert "minus all: 90% CI" in format_report(r).split("Live forward period")[1]


def test_a_frame_without_scored_at_is_all_backfill():
    r = evaluate(_frame(signal=2.0))
    assert r.forward_n == 0 and r.forward == {}


def _day_rows(rows):
    """A small frame from (accession_no, ticker, event_day, materiality, event) tuples."""
    return pd.DataFrame(rows, columns=["accession_no", "ticker", "event_day", "materiality", "event"]).assign(
        abs_ar=0.03, abnormal_return=0.03)


def test_fold_same_day_keeps_the_most_material_filing_of_a_company_day():
    df = _day_rows([("a1", "ABC", "2026-10-06", 2.0, "routine_governance"),
                    ("a2", "ABC", "2026-10-06", 4.5, "earnings_guidance"),
                    ("a3", "ABC", "2026-10-06", 3.0, "leadership_change")])
    kept, folded = fold_same_day(df)
    assert folded == 2
    assert kept[["accession_no", "materiality", "event"]].values.tolist() == [["a2", 4.5, "earnings_guidance"]]


def test_fold_same_day_keeps_other_days_and_other_tickers():
    df = _day_rows([("a1", "ABC", "2026-10-06", 2.0, "other"), ("a2", "ABC", "2026-10-07", 2.0, "other"),
                    ("a3", "XYZ", "2026-10-06", 2.0, "other")])
    kept, folded = fold_same_day(df)
    assert folded == 0 and sorted(kept["accession_no"]) == ["a1", "a2", "a3"]


def test_fold_same_day_breaks_score_ties_by_accession_whatever_the_row_order():
    rows = [("a2", "ABC", "2026-10-06", 3.0, "mna"), ("a1", "ABC", "2026-10-06", 3.0, "other"),
            ("a3", "ABC", "2026-10-06", 1.0, "other")]
    for order in (rows, rows[::-1], [rows[1], rows[2], rows[0]]):
        kept, folded = fold_same_day(_day_rows(order))
        assert folded == 2 and kept["accession_no"].tolist() == ["a1"]


def _items_rows(rows):
    """Like _day_rows, from (accession_no, ticker, event_day, materiality, items) tuples."""
    df = _day_rows([(a, t, d, m, "other") for a, t, d, m, _ in rows])
    return df.assign(items=[i for *_, i in rows])


def test_fold_same_day_keeps_the_union_of_item_codes_for_the_rule():
    # Jev scored the 8.01 press release above the 2.02 earnings filing; the rule must still see the 2.02.
    df = _items_rows([("a1", "ABC", "2026-10-06", 4.0, "8.01,9.01"), ("a2", "ABC", "2026-10-06", 2.0, "2.02,9.01")])
    kept, folded = fold_same_day(df)
    assert folded == 1
    assert kept[["accession_no", "items"]].values.tolist() == [["a1", "2.02,8.01,9.01"]]
    assert rule_flag(kept["items"]).tolist() == [True]


def test_fold_same_day_item_union_is_order_independent_and_deduplicated():
    rows = [("a1", "ABC", "2026-10-06", 3.0, "9.01,5.02"), ("a2", "ABC", "2026-10-06", 1.0, "5.02,1.01"),
            ("a3", "ABC", "2026-10-06", 2.0, "")]
    for order in (rows, rows[::-1], [rows[1], rows[2], rows[0]]):
        kept, _ = fold_same_day(_items_rows(order))
        assert kept["items"].tolist() == ["1.01,5.02,9.01"]


def test_fold_same_day_leaves_a_single_filing_company_days_items_alone():
    df = _items_rows([("a1", "ABC", "2026-10-06", 3.0, "9.01,2.02"), ("a2", "XYZ", "2026-10-06", 1.0, "5.02"),
                      ("a3", "XYZ", "2026-10-06", 2.0, None)])
    kept, folded = fold_same_day(df)
    assert folded == 1
    assert dict(zip(kept["accession_no"], kept["items"], strict=True)) == {"a1": "9.01,2.02", "a3": "5.02"}


def test_fold_same_day_on_an_empty_frame():
    kept, folded = fold_same_day(_day_rows([]))
    assert kept.empty and folded == 0


def test_folded_frame_evaluates_one_row_per_company_day():
    df = _frame(signal=2.0)
    df["ticker"] = [f"T{i}" for i in range(len(df))]
    dup = df.iloc[:30].copy()  # a second, less material filing for 30 of the company-days
    dup["accession_no"] = [f"b{i}" for i in range(30)]
    dup["materiality"] = dup["materiality"] - 0.5
    kept, folded = fold_same_day(pd.concat([df, dup], ignore_index=True))
    assert folded == 30
    assert evaluate(kept).n == len(df)


def test_report_prints_and_writes_the_same_day_fold():
    r = evaluate(_frame(signal=2.0))
    assert "folded" not in format_report(r)
    r.same_day_folded = 3
    assert format_report(r).startswith(
        f"Filings evaluated: {r.n} (3 same-day filings folded into the company's most material one)")
    assert _strict_loads(r.to_json())["same_day_folded"] == 3


def test_forward_block_gets_the_smallest_permutation_p_for_a_perfect_ranking():
    df = _frame(signal=0.0, n=200)
    df["forward"] = np.arange(len(df)) < 60
    # Forward scores rank their own moves exactly; backfill scores are noise.
    fwd = df["forward"]
    df.loc[fwd, "materiality"] = df.loc[fwd, "abs_ar"].rank().to_numpy()
    f = evaluate(df, shuffles=200).forward
    assert f["random_gap_p"] == pytest.approx(1 / 201)
    assert f["random_spearman_p"] == pytest.approx(1 / 201)


def test_forward_permutation_p_ignores_backfill_rows_and_their_order():
    df = _frame(signal=1.0, n=200)
    df["forward"] = np.arange(len(df)) < 50
    # Keep every move under the cap whichever backfill rows are present, so the forward gap is on the same scale.
    df["abs_ar"] = df["abnormal_return"] = np.minimum(df["abs_ar"], 0.02)
    df.loc[df.index[-5:], ["abs_ar", "abnormal_return"]] = 0.5
    base = evaluate(df).forward
    more = pd.concat([df, _frame(signal=0.0, n=150, seed=9).assign(
        accession_no=lambda d: "b" + d["accession_no"], forward=False)], ignore_index=True)
    more = more.sample(frac=1.0, random_state=4)
    after = evaluate(more).forward
    assert after["random_gap_p"] == base["random_gap_p"]
    assert after["random_spearman_p"] == base["random_spearman_p"]
    assert 0 < base["random_spearman_p"] < 1


def test_forward_day_level_skill_passes_the_whole_sample_shuffle_but_not_the_within_day_one():
    df = _day_volatility_frame()
    df["forward"] = True
    f = evaluate(df).forward
    assert f["random_gap_p"] < 0.01 and f["random_spearman_p"] < 0.01
    assert f["day_shuffled_gap_p"] > 0.1 and f["day_shuffled_spearman_p"] > 0.1


def test_forward_within_day_p_is_small_for_a_within_day_ranking():
    df = _frame(signal=0.0, n=200)
    df["forward"] = np.arange(len(df)) < 60  # 3 on each of the 20 event days
    fwd = df["forward"]
    df.loc[fwd, "materiality"] = df.loc[fwd, "abs_ar"].rank().to_numpy()
    f = evaluate(df, shuffles=200).forward
    assert f["day_shuffled_gap_p"] < 0.05 and f["day_shuffled_spearman_p"] == pytest.approx(1 / 201)


def test_forward_within_day_p_ignores_backfill_rows_and_their_order():
    df = _frame(signal=1.0, n=200)
    df["forward"] = np.arange(len(df)) < 50
    df["abs_ar"] = df["abnormal_return"] = np.minimum(df["abs_ar"], 0.02)
    df.loc[df.index[-5:], ["abs_ar", "abnormal_return"]] = 0.5
    base = evaluate(df).forward
    # Backfill on the same event days: a within-day shuffle over all rows would mix them in.
    more = pd.concat([df, _frame(signal=0.0, n=150, seed=9).assign(
        accession_no=lambda d: "b" + d["accession_no"], forward=False)], ignore_index=True)
    more = more.sample(frac=1.0, random_state=4)
    after = evaluate(more).forward
    assert after["day_shuffled_gap_p"] == base["day_shuffled_gap_p"]
    assert after["day_shuffled_spearman_p"] == base["day_shuffled_spearman_p"]
    assert 0 < base["day_shuffled_spearman_p"] < 1


def test_forward_within_day_p_is_undefined_when_no_forward_day_has_two_filings():
    df = _frame(signal=1.0, n=200)
    df["forward"] = np.arange(len(df)) < MIN_OUTCOMES
    # Every forward filing on its own day; backfill shares days with each other but not with forward rows.
    df.loc[df["forward"], "event_day"] = [f"2026-11-{1 + i // 24:02d}T{i % 24:02d}" for i in range(MIN_OUTCOMES)]
    r = evaluate(df)
    assert math.isnan(r.forward["day_shuffled_gap_p"]) and math.isnan(r.forward["day_shuffled_spearman_p"])
    assert _strict_loads(r.to_json())["forward"]["day_shuffled_gap_p"] is None
    assert math.isfinite(r.day_shuffled_gap_p)
    assert "within-day" not in format_report(r).split("Live forward period")[1]


def test_forward_lines_print_the_shuffle_count_with_only_a_within_day_p():
    df = _frame(signal=2.0)
    df["forward"] = np.arange(len(df)) < 100
    r = evaluate(df)
    r.forward.update(random_gap_p=None, day_shuffled_gap_p=0.03)
    assert "(90% CI" in format_report(r) and ", within-day p=0.030 over 2,000 shuffles)" in format_report(r)


def test_forward_lines_print_the_within_day_p_after_the_whole_sample_one():
    df = _frame(signal=2.0)
    df["forward"] = np.arange(len(df)) < 100
    r = evaluate(df)
    r.forward.update(random_gap_p=0.004, day_shuffled_gap_p=0.0901, random_spearman_p=0.5,
                     day_shuffled_spearman_p=0.61)
    forward = format_report(r).split("Live forward period")[1]
    assert ", p=0.004, within-day p=0.090 over 2,000 shuffles)" in forward
    assert ", p=0.500, within-day p=0.610 over 2,000 shuffles)" in forward


def test_forward_lines_print_the_permutation_p():
    df = _frame(signal=2.0)
    df["forward"] = np.arange(len(df)) < 100
    r = evaluate(df)
    r.forward.update(random_gap_p=0.1204, random_spearman_p=0.0101)
    for key in ("day_shuffled_gap_p", "day_shuffled_spearman_p"):  # absent in reports written before them
        del r.forward[key]
    forward = format_report(r).split("Live forward period")[1]
    assert ", p=0.120 over 2,000 shuffles)" in forward and ", p=0.010 over 2,000 shuffles)" in forward
    assert _strict_loads(evaluate(df).to_json())["forward"]["random_spearman_p"] is not None


def test_forward_lines_without_p_values_render_as_before():
    df = _frame(signal=2.0)
    df["forward"] = np.arange(len(df)) < 100
    r = evaluate(df)
    keys = ("random_gap_p", "random_spearman_p", "random_lift_p", "day_shuffled_gap_p", "day_shuffled_spearman_p",
            "day_shuffled_lift_p")
    for key in keys:
        del r.forward[key]
    lines = format_report(r).split("Live forward period")[1].splitlines()
    assert lines[1].endswith(")") and "p=" not in lines[1] and "p=" not in lines[2]
    assert "shuffles" not in lines[1] and "shuffles" not in lines[2]
    r.forward.update(dict.fromkeys(keys[:3], None), **dict.fromkeys(keys[3:], float("nan")))
    assert "p=" not in format_report(r).split("Live forward period")[1]


def test_forward_block_compares_jev_to_the_rule_over_forward_filings():
    df = _frame(signal=2.0)
    df["forward"] = np.arange(len(df)) < 150
    f = evaluate(df).forward
    fwd = df[df["forward"]]
    flag = rule_flag(fwd["items"])
    assert f["rule_flagged"] == int(flag.sum()) and 0 < f["rule_flagged"] < len(fwd)
    assert f["jev_lift_same_budget"] > f["rule_lift"]  # rule flags are random here
    assert f["lift_diff_ci_low"] < f["jev_lift_same_budget"] - f["rule_lift"] < f["lift_diff_ci_high"]
    data = _strict_loads(evaluate(df).to_json())["forward"]
    assert data["rule_lift"] == pytest.approx(f["rule_lift"])
    forward = format_report(evaluate(df)).split("Live forward period")[1]
    k = f["rule_flagged"]
    assert f"  Item-code rule flags {k}: lift " in forward and f"; Jev top {k}: lift " in forward
    assert "Jev minus rule: 90% CI" in forward


def test_forward_lift_diff_interval_resamples_whole_forward_days():
    df = _day_shock_frame()
    df["forward"] = df["event_day"].isin(sorted(df["event_day"].unique())[:15])  # 16 filings on each of 15 days
    f = evaluate(df, shuffles=50).forward
    ordered = df.sort_values("accession_no", kind="stable")
    fwd = ordered[ordered["forward"]]
    move = winsorize(ordered["abs_ar"])[0].loc[fwd.index]
    flag = rule_flag(fwd["items"])
    day_ci = bootstrap_lift_diff_ci_by_day(fwd["materiality"], move, flag, fwd["event_day"])
    assert (f["lift_diff_ci_low"], f["lift_diff_ci_high"]) == pytest.approx(day_ci)
    iid_lo, iid_hi = bootstrap_lift_diff_ci(fwd["materiality"], move, flag)
    assert f["lift_diff_ci_high"] - f["lift_diff_ci_low"] > iid_hi - iid_lo
    # The full-sample interval still resamples single filings.
    r = evaluate(df, shuffles=50)
    assert (r.lift_diff_ci_low, r.lift_diff_ci_high) == pytest.approx(
        bootstrap_lift_diff_ci(ordered["materiality"], winsorize(ordered["abs_ar"])[0], rule_flag(ordered["items"])))


def test_forward_rule_comparison_ignores_backfill_rows_and_their_order():
    df = _frame(signal=1.0, n=200)
    df["forward"] = np.arange(len(df)) < 80
    # Keep every move under the cap whichever backfill rows are present, so the forward lifts are on the same scale.
    df["abs_ar"] = df["abnormal_return"] = np.minimum(df["abs_ar"], 0.02)
    df.loc[df.index[-5:], ["abs_ar", "abnormal_return"]] = 0.5
    base = evaluate(df, shuffles=50).forward
    more = pd.concat([df, _frame(signal=0.0, n=150, seed=9).assign(
        accession_no=lambda d: "b" + d["accession_no"], forward=False, items="2.02")], ignore_index=True)
    more = more.sample(frac=1.0, random_state=4)
    after = evaluate(more, shuffles=50).forward
    for key in ("rule_flagged", "rule_lift", "jev_lift_same_budget", "lift_diff_ci_low", "lift_diff_ci_high"):
        assert after[key] == pytest.approx(base[key]), key


def test_forward_rule_lifts_are_undefined_when_the_rule_flags_no_forward_filing():
    df = _frame(signal=2.0)
    df["forward"] = np.arange(len(df)) < 100
    df.loc[df["forward"], "items"] = "8.01"
    r = evaluate(df, shuffles=50)
    f = r.forward
    assert r.rule_flagged > 0  # the backfill still has rule flags
    assert f["rule_flagged"] == 0 and math.isnan(f["rule_lift"]) and math.isnan(f["jev_lift_same_budget"])
    assert math.isnan(f["lift_diff_ci_low"]) and math.isnan(f["lift_diff_ci_high"])
    data = _strict_loads(r.to_json())["forward"]
    assert data["rule_lift"] is None and data["jev_lift_same_budget"] is None
    forward = format_report(r).split("Live forward period")[1]
    assert "Item-code rule flags 0: lift n/a; Jev top 0: lift n/a; Jev minus rule: 90% CI n/a" in forward


def test_forward_lines_skip_the_rule_comparison_in_older_reports():
    df = _frame(signal=2.0)
    df["forward"] = np.arange(len(df)) < 100
    r = evaluate(df, shuffles=50)
    for key in ("rule_flagged", "rule_lift", "jev_lift_same_budget", "lift_diff_ci_low", "lift_diff_ci_high"):
        del r.forward[key]
    assert "Item-code rule" not in format_report(r).split("Live forward period")[1]


def _signed_forward_frame() -> pd.DataFrame:
    """_frame with signed moves: the 100 forward filings' good labels all rose and their bad ones all fell, while
    backfill labels point either way at random."""
    df = _frame(signal=2.0)
    df["forward"] = np.arange(len(df)) < 100
    rng = np.random.default_rng(3)
    sign = np.where(rng.random(len(df)) < 0.5, 1.0, -1.0)
    called = df["forward"] & df["direction"].isin(["good", "bad"])
    sign[called.to_numpy()] = np.where(df.loc[called, "direction"] == "good", 1.0, -1.0)
    df["abnormal_return"] = df["abs_ar"] * sign
    return df


def test_forward_block_reports_direction_hit_rates_over_forward_filings_only():
    df = _signed_forward_frame()
    r = evaluate(df, shuffles=50)
    f = r.forward
    fwd = df[df["forward"]]
    assert f["by_direction"]["good"]["n"] == int((fwd["direction"] == "good").sum())
    assert f["by_direction"]["good"]["hit_rate"] == 1.0 and f["by_direction"]["bad"]["hit_rate"] == 1.0
    # The base rate is over forward filings, not the whole sample.
    assert f["by_direction"]["good"]["base_rate"] == pytest.approx(float((fwd["abnormal_return"] > 0).mean()))
    assert r.by_direction["good"]["hit_rate"] < 1.0  # the backfill's random labels pull the full sample down
    # good and bad each get a difference; with under MIN_MATERIAL_HIT material forward filings per label no more.
    material = fwd[fwd["materiality"] >= MATERIAL_SCORE]
    extra = sum(int((material["direction"] == label).sum()) >= MIN_MATERIAL_HIT for label in ("good", "bad"))
    assert f["direction_ci_k"] == 2 + extra
    assert f["direction_ci_level"] == pytest.approx(1 - 0.10 / f["direction_ci_k"])
    assert f["by_direction"]["good"]["hit_diff_ci_low"] > 0
    data = _strict_loads(r.to_json())["forward"]["by_direction"]
    assert data["mixed"]["hit_rate"] is None
    forward = format_report(r).split("Live forward period")[1]
    assert f"  By direction ({MIN_GROUP}+ filings" in forward
    assert "    good: " in forward and "100% moved that way" in forward


def test_forward_direction_table_is_empty_when_no_forward_label_reaches_min_group():
    df = _signed_forward_frame()
    # Five labels, MIN_GROUP - 1 forward filings each: enough forward filings for the block, no label for the table.
    labels = ["good", "bad", "mixed", "neutral", "unclear"]
    n = len(labels) * (MIN_GROUP - 1)
    assert n >= MIN_OUTCOMES
    df["forward"] = np.arange(len(df)) < n
    df.loc[df.index[:n], "direction"] = [labels[i % len(labels)] for i in range(n)]
    r = evaluate(df, shuffles=50)
    assert r.forward["n"] == n
    assert r.forward["by_direction"] == {}
    assert r.forward["direction_ci_k"] == 0 and math.isnan(r.forward["direction_ci_level"])
    assert "By direction" not in format_report(r).split("Live forward period")[1]


def test_forward_direction_table_ignores_backfill_rows_and_their_order():
    df = _signed_forward_frame()
    # Keep every move under the cap whichever backfill rows are present, so the forward means are on one scale.
    clipped = np.minimum(df["abs_ar"], 0.02)
    df["abnormal_return"] = np.sign(df["abnormal_return"]) * clipped
    df["abs_ar"] = clipped
    df.loc[df.index[-5:], ["abs_ar", "abnormal_return"]] = 0.5
    base = evaluate(df, shuffles=50).forward
    other = _frame(signal=0.0, n=150, seed=9).assign(accession_no=lambda d: "b" + d["accession_no"], forward=False)
    other["abnormal_return"] = -other["abs_ar"]
    more = pd.concat([df, other], ignore_index=True).sample(frac=1.0, random_state=4)
    after = evaluate(more, shuffles=50).forward
    assert after["direction_ci_k"] == base["direction_ci_k"]
    assert set(after["by_direction"]) == set(base["by_direction"])
    for label, v in base["by_direction"].items():
        for key, value in v.items():
            assert after["by_direction"][label][key] == pytest.approx(value, nan_ok=True), (label, key)


def test_forward_lines_skip_the_direction_table_in_older_reports():
    r = evaluate(_signed_forward_frame(), shuffles=50)
    for key in ("by_direction", "direction_ci_k", "direction_ci_level"):
        del r.forward[key]
    forward = format_report(r).split("Live forward period")[1]
    assert "By direction" not in forward and "Item-code rule" in forward
