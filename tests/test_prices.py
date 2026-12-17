"""YFinancePrices against the frame shapes yf.download returns. yfinance is an optional extra, so a stub
module stands in for it and each test hands back the shape a given release produces."""

import sys
import types
from datetime import date

import numpy as np
import pandas as pd
import pytest

from tape import db
from tape.evaluate import MARKET, PricesUnavailable, YFinancePrices, compute_outcomes
from tests.conftest import make_filing, make_score

START, END = date(2026, 10, 5), date(2026, 10, 7)
INDEX = pd.DatetimeIndex(["2026-10-05", "2026-10-06", "2026-10-07"], name="Date")


@pytest.fixture
def download(monkeypatch):
    """Install a stub yfinance whose download() returns what the test sets and records how it was called."""
    stub = types.ModuleType("yfinance")
    stub.calls = []
    stub.result = None

    def fake_download(tickers, **kwargs):
        stub.calls.append((tickers, kwargs))
        return stub.result

    stub.download = fake_download
    monkeypatch.setitem(sys.modules, "yfinance", stub)
    return stub


def _multi(closes: dict[str, list[float]], index=INDEX) -> pd.DataFrame:
    """What recent releases return: ("Price", "Ticker") MultiIndex columns, even for one ticker."""
    frames = {
        (field, t): v if field == "Close" else [x * 1.01 for x in v]
        for field in ("Close", "Open") for t, v in closes.items()
    }
    df = pd.DataFrame(frames, index=index)
    df.columns.names = ["Price", "Ticker"]
    return df


def test_several_tickers_come_back_one_column_each_indexed_by_date(download):
    download.result = _multi({"AAPL": [1.0, 2.0, 3.0], "SPY": [10.0, 11.0, 12.0]})

    closes = YFinancePrices().closes(["AAPL", "SPY"], START, END)

    assert list(closes.columns) == ["AAPL", "SPY"]
    assert list(closes.index) == [date(2026, 10, 5), date(2026, 10, 6), date(2026, 10, 7)]
    assert closes.at[date(2026, 10, 6), "SPY"] == 11.0
    # yfinance's end is exclusive, so the last day asked for needs one more.
    tickers, kwargs = download.calls[0]
    assert tickers == ["AAPL", "SPY"]
    assert (kwargs["start"], kwargs["end"]) == (START, date(2026, 10, 8))
    assert kwargs["auto_adjust"] is True


def test_one_ticker_in_multiindex_columns_keeps_its_name(download):
    download.result = _multi({"SPY": [10.0, 11.0, 12.0]})

    closes = YFinancePrices().closes(["SPY"], START, END)

    assert list(closes.columns) == ["SPY"]
    assert closes["SPY"].tolist() == [10.0, 11.0, 12.0]


def test_one_ticker_with_flat_columns_is_labelled_with_that_ticker(download):
    # Older releases, and multi_level_index=False: plain columns, so "Close" is a Series.
    download.result = pd.DataFrame({"Open": [9.0, 10.0, 11.0], "Close": [10.0, 11.0, 12.0]}, index=INDEX)

    closes = YFinancePrices().closes(["SPY"], START, END)

    assert list(closes.columns) == ["SPY"]
    assert closes["SPY"].tolist() == [10.0, 11.0, 12.0]


def test_tz_aware_index_becomes_the_exchange_dates(download):
    index = pd.DatetimeIndex(["2026-10-05", "2026-10-06", "2026-10-07"]).tz_localize("America/New_York")
    download.result = _multi({"SPY": [10.0, 11.0, 12.0]}, index=index)

    closes = YFinancePrices().closes(["SPY"], START, END)

    assert list(closes.index) == [date(2026, 10, 5), date(2026, 10, 6), date(2026, 10, 7)]


def test_missing_closes_stay_nan(download):
    download.result = _multi({"AAPL": [1.0, np.nan, 3.0], "SPY": [10.0, 11.0, 12.0]})

    closes = YFinancePrices().closes(["AAPL", "SPY"], START, END)

    assert np.isnan(closes.at[date(2026, 10, 6), "AAPL"])


@pytest.mark.parametrize(
    "empty",
    [
        None,
        pd.DataFrame(),  # no columns at all
        _multi({"AAPL": [], "SPY": []}, index=pd.DatetimeIndex([], name="Date")),  # columns but no rows
    ],
    ids=["none", "no-columns", "no-rows"],
)
def test_an_empty_download_is_an_empty_frame(download, empty):
    # Every ticker failed. Before, a frame with no columns raised KeyError('Close').
    download.result = empty

    closes = YFinancePrices().closes(["AAPL", "SPY"], START, END)

    assert closes.empty
    assert list(closes.columns) == ["AAPL", "SPY"]


def test_a_session_downloaded_twice_comes_back_as_one_row(download):
    # The daily bar plus a live quote for the same session: two timestamps, one date.
    index = pd.DatetimeIndex(["2026-10-05", "2026-10-06", "2026-10-06 15:42"], name="Date")
    download.result = _multi({"AAPL": [1.0, 2.0, 2.5], "SPY": [10.0, 11.0, np.nan]}, index=index)

    closes = YFinancePrices().closes(["AAPL", "SPY"], START, END)

    assert list(closes.index) == [date(2026, 10, 5), date(2026, 10, 6)]
    assert closes.at[date(2026, 10, 6), "AAPL"] == 2.5  # the later close
    assert closes.at[date(2026, 10, 6), "SPY"] == 11.0  # a NaN in the later row doesn't erase it


def test_an_empty_download_says_the_market_prices_are_missing(conn, download):
    download.result = pd.DataFrame()
    f = make_filing(1, ticker="EXMP", accepted_at="2026-10-07T08:00:00-04:00")
    db.upsert_filing(conn, f)
    db.upsert_score(conn, make_score(f.accession_no, 3.0))

    with pytest.raises(PricesUnavailable, match=f"no {MARKET} prices"):
        compute_outcomes(conn, YFinancePrices(), today=date(2026, 10, 14))
