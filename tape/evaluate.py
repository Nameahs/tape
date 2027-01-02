"""Does Jev's materiality score predict next-day stock moves? Measured against two baselines.

Event day: a filing accepted before the 4:00 pm ET close (1:00 pm on NYSE's early-close days) on a
trading day is priced that day; anything later (or on a non-trading day) is priced on the next trading day.
Abnormal return: stock close-to-close return minus SPY's over the same day.
"""

from __future__ import annotations

import json
import logging
import math
import sqlite3
from bisect import bisect_left, bisect_right
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field
from datetime import date, datetime, time, timedelta
from typing import Any, Protocol
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from tape.config import ConfigError
from tape.fmt import fmt_metric, fmt_p
from tape.holidays import nyse_sessions

log = logging.getLogger(__name__)

ET = ZoneInfo("America/New_York")
CLOSE = time(16, 0)
EARLY_CLOSE = time(13, 0)
# Until this time Yahoo's bar for today can still hold the last trade rather than the official
# close, so today's row isn't used for outcomes before it.
SETTLED = time(17, 0)
MARKET = "SPY"
# Item codes a rule-writer would flag without any AI.
RULE_ITEMS = {"1.01", "2.01", "2.02", "5.02"}
BIG_MOVE = 0.03
DAILY_PICKS = 10  # how many of each day's filings the top-10 hit rate assumes someone reads
# Filings older than this are not priced on a normal run. One with a ticker Yahoo can't price
# never gets an outcome, and without a bound it would drag the download window back forever.
PRICE_LOOKBACK_DAYS = 30
MIN_OUTCOMES = 20  # below this the bucket means and the shuffled baseline are mostly noise
# Mean-based metrics use |abnormal return| capped at this percentile of the evaluated sample. One
# biotech readout or bad split adjustment would otherwise set a bucket's mean, or the top decile's,
# on its own. Rank-based metrics (Spearman) and the big-move hit rate use the raw moves.
WINSOR_PCT = 0.99
# Fewest filings an event or direction group needs before its row is reported.
MIN_GROUP = 5
# Fewest filings an event group needs before its Spearman is reported (null below). On 5 to 15 filings a rank
# correlation swings by +/-0.5 between samples: with no signal, |rho| > 0.5 on 8 filings happens about one time in
# five, and a small group's extreme value reads as a strength or weakness of Jev on that kind of news.
MIN_EVENT_SPEARMAN = 20
# Which way a direction label says the stock should move. Mixed and neutral make no call, so they have no hit rate.
DIRECTION_SIGN = {"good": 1, "bad": -1}
# Lowest score counted as material news for the direction backtest: level 3, "real news investors would note".
# Below it the next-day move is mostly market noise, so its sign says little about whether the label was right.
MATERIAL_SCORE = 3.0
# Fewest filings scored MATERIAL_SCORE+ a direction label needs before its material hit rate (and that rate's base
# rate and interval) is reported. On 5 filings a hit rate can only be 0%, 20%, ... 100%, and a coin-flip label lands
# on 80% or more about one time in five; that is the number that decides whether a brief's tone is trusted.
MIN_MATERIAL_HIT = 20
# Fewest filings each side of a confidence split needs. Scores from before confidence was stored have none, so the
# split is left out until enough newer ones have outcomes; below this a half's Spearman or hit rate is mostly noise.
MIN_CONFIDENCE_HALF = MIN_OUTCOMES
# Most bootstrap resamples drawn at once. Each draw is a row of a resamples x n index matrix, and the statistics
# build several more arrays of that shape, so drawing all 1000 together would need gigabytes once the store holds a
# year of outcomes. Chunks come from the same generator in order, so the draws (and the intervals) don't change.
BOOTSTRAP_CHUNK = 100
# Share of bootstrap draws on which a statistic must be defined for its interval to be reported (see _percentile_ci).
MIN_DEFINED_DRAWS = 0.9
# Fewest event days (rows without a day count one each) a day-clustered interval is drawn from. Below this a few
# days decide every resample, and the percentiles of so few distinct draws say little about another sample of days.
MIN_CI_DAYS = 10
# Chance, summed over every event type with a Spearman, that any one event's interval clears 0 when Jev has no skill
# on any of them. Each event's interval is widened to 1 - EVENT_FAMILY_ALPHA / k (Bonferroni over the k events), so
# with eight events the one that clears 0 isn't a coin flip on noise the way eight plain 90% intervals would be.
EVENT_FAMILY_ALPHA = 0.10
# The same for the direction table's hit-rate differences: every label's hit rate minus its base rate, and the
# material one where there is a material hit rate, share 1 - DIRECTION_FAMILY_ALPHA / k between them.
DIRECTION_FAMILY_ALPHA = 0.10


# Scored filings with a ticker and no outcome, accepted at or after an instant. Unpriceable filings
# never leave this set, so the bound is applied in SQL on idx_filings_accepted_jd rather than after
# reading the whole history; the WHERE clause must keep the exact julianday(accepted_at) expression.
UNPRICED_SQL = """
SELECT f.accession_no, f.ticker, f.accepted_at FROM filings f
JOIN scores s USING (accession_no) LEFT JOIN outcomes o USING (accession_no)
WHERE julianday(f.accepted_at) >= julianday(?) AND o.accession_no IS NULL AND f.ticker IS NOT NULL
"""


# Scored filings with no outcome, accepted before an instant, split by whether they have a ticker.
# Read over the whole history: a filing that aged out of PRICE_LOOKBACK_DAYS unpriced is still
# missing from the evaluation, and that's the case worth counting.
NOT_PRICED_SQL = """
SELECT COALESCE(SUM(f.ticker IS NOT NULL), 0) AS unpriced, COALESCE(SUM(f.ticker IS NULL), 0) AS no_ticker
FROM filings f JOIN scores s USING (accession_no) LEFT JOIN outcomes o USING (accession_no)
WHERE o.accession_no IS NULL AND julianday(f.accepted_at) < julianday(?)
"""


class NotEnoughOutcomes(ValueError):
    """Too few filings have next-day prices to evaluate yet; normal for the first weeks after deploy."""

    def __init__(self, have: int, need: int = MIN_OUTCOMES) -> None:
        super().__init__(f"need at least {need} filings with outcomes, have {have}")
        self.have, self.need = have, need


class PricesUnavailable(RuntimeError):
    """The price source failed or returned nothing usable. Filings stay eligible for later runs."""


class PriceSource(Protocol):
    def closes(self, tickers: list[str], start: date, end: date) -> pd.DataFrame:
        """Adjusted closes, indexed by date, one column per ticker. Missing data is NaN."""
        ...


class YFinancePrices:
    def closes(self, tickers: list[str], start: date, end: date) -> pd.DataFrame:
        try:
            import yfinance as yf
        except ImportError as e:
            raise ConfigError('yfinance is not installed; run pip install -e ".[prices]" or pass --skip-prices') from e

        # EDGAR uses '-' for share classes (BRK-B); Yahoo does too.
        data = yf.download(tickers, start=start, end=end + timedelta(days=1), auto_adjust=True,
                           progress=False, group_by="column")
        # When every ticker fails, some releases return a frame with no columns at all, so there is no "Close"
        # to take; an empty frame lets compute_outcomes report the missing market prices instead of a KeyError.
        if data is None or data.empty or "Close" not in data.columns.get_level_values(0):
            return pd.DataFrame(columns=tickers, dtype=float)
        closes = data["Close"]
        if isinstance(closes, pd.Series):
            closes = closes.to_frame(tickers[0])
        closes.index = pd.to_datetime(closes.index).date
        # A live quote appended to the session's daily bar has a different timestamp but the same date.
        return closes.groupby(level=0, sort=True).last()


def market_close(day: date) -> time:
    """NYSE's closing time on `day`, ET: 1:00 pm on its early-close days, 4:00 pm otherwise.

    Daily bars can't tell a shortened session from a full one, so the exchange's standing rules are
    applied here: the Friday after Thanksgiving, and Dec 24 and Jul 3 when they fall Monday to Thursday.
    On a Friday those two are the observed Christmas or Independence Day holiday (or, for Jul 3 with
    Jul 4 on a Sunday, a full day), and full holidays never reach this: they aren't trading days.
    """
    if day.month == 11 and day.weekday() == 4 and 23 <= day.day <= 29:
        # Thanksgiving is the fourth Thursday, Nov 22 to 28, so the day after is Nov 23 to 29.
        return EARLY_CLOSE
    if (day.month, day.day) in ((12, 24), (7, 3)) and day.weekday() < 4:
        return EARLY_CLOSE
    return CLOSE


def event_day(accepted_at: str, trading_days: list[date]) -> date | None:
    ts = datetime.fromisoformat(accepted_at).astimezone(ET)
    d = ts.date()
    if ts.time() < market_close(d):
        i = bisect_left(trading_days, d)  # same day if it trades, else the next one
    else:
        i = bisect_right(trading_days, d)  # strictly after
    return trading_days[i] if i < len(trading_days) else None


def settled(day: date, now: datetime) -> bool:
    """Whether `day`'s close is final as of `now`: an earlier day, or today once SETTLED has passed."""
    now = now.astimezone(ET)
    return day < now.date() or (day == now.date() and now.time() >= SETTLED)


def compute_outcomes(conn: sqlite3.Connection, prices: PriceSource,
                     lookback_days: int = PRICE_LOOKBACK_DAYS, today: date | None = None,
                     now: datetime | None = None, missing: dict[date, int] | None = None,
                     no_prices: list[str] | None = None) -> int:
    """Price scored filings accepted in the last `lookback_days` that have no outcome yet.

    A filing whose event day hasn't settled yet is left for a later run: an outcome is never
    revisited once written, so an intraday return stored now would stay wrong for good.

    If `missing` is given, it is filled with the sessions that have no market close and the number
    of filings each one keeps from being priced (on the session itself or the one after). The newest
    settled session is left out: Yahoo often posts a day's bar late, and that hole fills by itself.
    A session that stays in this map is a partial download that won't heal, or an unscheduled
    closure NYSE_UNSCHEDULED_CLOSURES doesn't list yet.

    If `no_prices` is given, it is extended with the filing tickers the download had no close at all
    for (no column, or only NaN): usually ones Yahoo doesn't carry, such as preferreds, warrants,
    units and delisted names. Their filings stay unpriced until they age out of the lookback.

    Raises PricesUnavailable if the source fails or has no market prices for the window. The
    window always spans trading days, so that means an outage rather than a quiet stretch.
    """
    now = (now or datetime.now(ET)).astimezone(ET)
    cutoff = (today or now.date()) - timedelta(days=lookback_days)
    since = datetime.combine(cutoff, time(), ET).isoformat()
    rows = conn.execute(UNPRICED_SQL, (since,)).fetchall()
    if not rows:
        return 0
    first = min(datetime.fromisoformat(r["accepted_at"]).date() for r in rows) - timedelta(days=7)
    last = max(datetime.fromisoformat(r["accepted_at"]).date() for r in rows) + timedelta(days=7)
    tickers = sorted({r["ticker"] for r in rows} | {MARKET})
    try:
        closes = prices.closes(tickers, first, last).sort_index()
    except ConfigError:
        raise  # a setup mistake won't clear by itself, so it shouldn't pass for an outage
    except Exception as e:  # yfinance raises whatever its HTTP and parsing layers do
        raise PricesUnavailable(f"{type(e).__name__}: {e}") from e
    if closes.empty or MARKET not in closes.columns:
        raise PricesUnavailable(f"no {MARKET} prices between {first} and {last}")
    if closes.index.has_duplicates:
        # Two rows for one session (yfinance sometimes appends a live quote to the daily bar) would
        # break the reindex below. Keep the last close each column has for the day, so a row that only
        # carries some tickers doesn't blank out the rest.
        closes = closes.groupby(level=0, sort=True).last()
    if no_prices is not None:
        priced = set(closes.columns[closes.notna().any(axis=0)])
        no_prices.extend(t for t in tickers if t != MARKET and t not in priced)
    # The calendar is NYSE's scheduled sessions, not the dates the download happens to have: a
    # session missing from every column, or from SPY's, is a partial download rather than a closed
    # market, and dropping it would map filings from it to the next day and fold two days' move
    # into the next day's returns. A date with closes stays too, in case the exchange traded on a
    # day the calendar doesn't expect.
    has_close = closes.notna().any(axis=1)
    calendar = set(nyse_sessions(first, last)) | {d for d in closes.index if has_close.at[d]}
    trading_days = sorted(d for d in calendar if settled(d, now))
    if not trading_days:
        return 0
    # No filling: a missing prior close must leave the return NaN rather than fold several days'
    # move into one (pandas 2.x pads by default, pandas 3 doesn't). That holds for SPY too, so a
    # filing whose event day or prior day lacks a market close waits for a run with full data.
    aligned = closes.reindex(trading_days)
    returns = aligned.pct_change(fill_method=None)

    written = 0
    for r in rows:
        day = event_day(r["accepted_at"], trading_days)
        if day is None or day == trading_days[0] or r["ticker"] not in returns.columns:
            continue  # no next-day price yet, or no prior close to compare to
        stock, market = returns.at[day, r["ticker"]], returns.at[day, MARKET]
        if pd.isna(market) and missing is not None:
            prior = trading_days[bisect_left(trading_days, day) - 1]
            for d in (prior, day):
                if d < trading_days[-1] and pd.isna(aligned.at[d, MARKET]):
                    missing[d] = missing.get(d, 0) + 1
        if pd.isna(stock) or pd.isna(market):
            continue
        ar = float(stock - market)
        conn.execute(
            "INSERT OR REPLACE INTO outcomes VALUES (?, ?, ?, ?, ?, ?)",
            (r["accession_no"], day.isoformat(), float(stock), float(market), ar, abs(ar)),
        )
        written += 1
    conn.commit()
    return written


def not_priced(conn: sqlite3.Connection, now: datetime | None = None) -> tuple[int, int]:
    """Scored filings that should have an outcome by now and don't: (with a ticker, without one).

    A filing counts once it was accepted before the second-newest settled session's close, so its
    event day is at latest that session and both closes it needs have settled. The newest settled
    session is left out because Yahoo often posts a day's bar late. Filings with a ticker missing
    here are usually ones Yahoo doesn't carry (preferreds, warrants, units, delisted names); the
    ones without a ticker are never priced at all.
    """
    now = (now or datetime.now(ET)).astimezone(ET)
    sessions = [d for d in nyse_sessions(now.date() - timedelta(days=14), now.date()) if settled(d, now)]
    if len(sessions) < 2:
        return 0, 0
    cutoff = datetime.combine(sessions[-2], market_close(sessions[-2]), ET).isoformat()
    row = conn.execute(NOT_PRICED_SQL, (cutoff,)).fetchone()
    return int(row["unpriced"]), int(row["no_ticker"])


def is_forward(scored_at: str, day: str) -> bool:
    """Whether a filing was scored before its event day's close, so before the move it is judged on could be known.

    Those are the live forward period: Jev can't have seen the outcome in training. A filing scored after that
    close (a backfill, or a pass that caught up late) is backfill. A reroute keeps the original scored_at, so a
    filing stays on the side it was first scored on.
    """
    d = date.fromisoformat(day)
    return datetime.fromisoformat(scored_at) < datetime.combine(d, market_close(d), ET)


def load_frame(conn: sqlite3.Connection) -> pd.DataFrame:
    df = pd.read_sql_query(
        """
        SELECT f.accession_no, f.ticker, f.items, s.materiality, s.event, s.direction, s.surprise, s.cost_usd,
               s.latency_ms, s.materiality_confidence, s.direction_confidence, s.scored_at, o.event_day,
               o.abnormal_return, o.abs_abnormal_return AS abs_ar
        FROM outcomes o JOIN scores s USING (accession_no) JOIN filings f USING (accession_no)
        """,
        conn,
    )
    df["forward"] = [is_forward(t, d) for t, d in zip(df["scored_at"], df["event_day"], strict=True)]
    return df


def fold_same_day(df: pd.DataFrame) -> tuple[pd.DataFrame, int]:
    """One row per (ticker, event_day), and how many filings were folded into another one that day.

    The outcome is the ticker's move on the event day, so two 8-Ks one company filed that day (an earnings release
    and a separate officer change, say) carry the same abnormal return: one draw, not two. Left in, they weigh a busy
    filer more, narrow every bootstrap interval and can credit one move to a high and a low score at once. The row
    kept is the most material one, what a reader going down Jev's ranking would have opened first, with its own
    event, direction and confidences; ties go to the lower accession number so the choice doesn't depend on row order.

    The kept row's `items` become the union of the item codes filed that company-day. The rule baseline reads them,
    and a programmer watching every filing would have seen a 2.02 even when Jev scored the company's other 8-K
    higher; keeping only the survivor's items would let Jev's ranking decide what the rule gets to flag.
    """
    if df.empty:
        return df, 0
    ranked = df.sort_values(["materiality", "accession_no"], ascending=[False, True], kind="stable")
    kept = ranked.drop_duplicates(["ticker", "event_day"], keep="first")
    if "items" in df.columns and len(kept) < len(df):
        kept = kept.copy()
        groups = df.groupby(["ticker", "event_day"], sort=False)["items"]
        sizes = groups.size()
        unions = groups.agg(_union_items)
        keys = list(zip(kept["ticker"], kept["event_day"], strict=True))
        kept["items"] = [unions[k] if sizes[k] > 1 else own for k, own in zip(keys, kept["items"], strict=True)]
    return kept.sort_index(), len(df) - len(kept)


def _item_key(code: str) -> tuple:
    """Sort key putting item codes in numeric order (2.02 before 10.01), anything unparseable after, by text."""
    parts = code.split(".")
    if all(p.isdigit() for p in parts):
        return (0, tuple(int(p) for p in parts), code)
    return (1, (), code)


def _union_items(values: pd.Series) -> str:
    """The distinct item codes across a company-day's filings, in numeric order and comma-joined like the store."""
    codes = {c.strip() for v in values.dropna() for c in str(v).split(",") if c.strip()}
    return ",".join(sorted(codes, key=_item_key))


def spearman(x: pd.Series, y: pd.Series) -> float:
    """Rank correlation, or NaN when it is undefined.

    A constant side has no rank order to correlate (an event group Jev scored all 1s, say), and
    letting `corr` divide by its zero spread makes numpy print RuntimeWarnings for an expected case.
    """
    if x.nunique() < 2 or y.nunique() < 2:
        return float("nan")
    return float(x.rank().corr(y.rank()))


def _mean_defined(values: list[float]) -> float:
    """Mean of the non-NaN values, or NaN (without numpy's empty-slice warning) when there are none."""
    defined = [v for v in values if not math.isnan(v)]
    return sum(defined) / len(defined) if defined else float("nan")


def _permutation_p(observed: float, shuffled: list[float]) -> float:
    """One-sided permutation p-value: how often a shuffle of the scores does at least as well as `observed`.

    (1 + #{shuffled >= observed}) / (1 + shuffles), counting only the shuffles where the metric is defined, so
    the smallest possible value is 1 / (1 + shuffles) rather than an impossible 0. NaN when `observed` is
    undefined or no shuffle is.
    """
    defined = [v for v in shuffled if not math.isnan(v)]
    if math.isnan(observed) or not defined:
        return float("nan")
    return (1 + sum(v >= observed for v in defined)) / (1 + len(defined))


def rule_flag(items: pd.Series) -> pd.Series:
    return items.fillna("").map(lambda s: bool(RULE_ITEMS & set(s.split(","))))


@dataclass
class Report:
    n: int
    by_score: dict[str, dict[str, float]]
    top10_mean: float
    bottom50_mean: float
    gap_ratio: float
    gap_ci_low: float
    gap_ci_high: float
    spearman: float
    hit_rate_top10_daily: float
    random_gap_ratio: float
    random_spearman: float
    rule_flagged: int
    rule_lift: float
    jev_lift_same_budget: float
    by_event: dict[str, dict[str, float]]
    cost_per_filing_usd: float  # over filings whose score has a known cost; NaN if none does
    median_latency_ms: float
    # Scores stored without a cost because Jev returned no token usage; left out of cost_per_filing_usd.
    cost_unknown: int = 0
    # Event days with more than DAILY_PICKS filings, the only ones hit_rate_top10_daily is computed over.
    top10_days: int = 0
    # Share of every filing on those same days that moved more than BIG_MOVE, picked by Jev or not: what the
    # top-10 hit rate scores against. NaN when there are no such days (and in reports written before it existed).
    big_move_base_rate: float = float("nan")
    # 90% bootstrap interval for hit_rate_top10_daily - big_move_base_rate, resampling whole event days (picks on
    # one day share a market, so they aren't independent draws). NaN when there are no such days (and in reports
    # written before it existed).
    hit_rate_top10_diff_ci_low: float = float("nan")
    hit_rate_top10_diff_ci_high: float = float("nan")
    # 90% bootstrap interval for jev_lift_same_budget - rule_lift, the rule flag count and Jev's top-k recomputed in
    # each resample. Spanning 0 means neither beats the other on this sample. NaN when no resample defines both lifts
    # (and in reports written before it existed).
    lift_diff_ci_low: float = float("nan")
    lift_diff_ci_high: float = float("nan")
    # 90% bootstrap interval for spearman. NaN when no resample has both sides varying (and in reports written
    # before it existed).
    spearman_ci_low: float = float("nan")
    spearman_ci_high: float = float("nan")
    # gap_ci_low/high and spearman_ci_low/high resample whole event days, ci_days of them (each filing without a
    # day counting one), since filings on one day share its market; n/a below MIN_CI_DAYS. 0 in reports written
    # before they did. The *_ci_iid_low/high pairs are the same intervals resampling one filing at a time, as
    # reports before ci_days did, kept for one release so the change in width is visible.
    ci_days: int = 0
    gap_ci_iid_low: float = float("nan")
    gap_ci_iid_high: float = float("nan")
    spearman_ci_iid_low: float = float("nan")
    spearman_ci_iid_high: float = float("nan")
    # Cap applied to |abnormal return| before the mean-based metrics, and how many filings it cut down.
    abs_ar_cap: float = float("nan")
    capped: int = 0
    # Scored filings old enough to price that have no outcome (see not_priced), with and without a
    # ticker. Left out of every metric above, so a large share means they describe a skewed subset.
    unpriced: int = 0
    no_ticker: int = 0
    # Filings folded into a more material filing of the same company on the same event day (see fold_same_day),
    # so n counts company-days. 0 in reports written before the fold existed.
    same_day_folded: int = 0
    # Signed next-day move by Jev's direction label (MIN_GROUP+ filings): n, mean_ar (abnormal return clipped to
    # +/- abs_ar_cap), and hit_rate, the share that moved the way the label says (None for mixed and neutral).
    # material_n and material_hit_rate are the same over filings scored MATERIAL_SCORE or higher; the hit rate is
    # None when fewer than MIN_MATERIAL_HIT of them are left. base_rate and material_base_rate are what a
    # label-blind call would score: the share of all evaluated filings (or all scored MATERIAL_SCORE+) that moved
    # the label's way.
    # hit_diff_ci_low/high and material_hit_diff_ci_low/high are bootstrap intervals for hit rate minus base
    # rate (None where the hit rate is), drawn at direction_ci_level.
    by_direction: dict[str, dict[str, float]] = field(default_factory=dict)
    # Whether Jev's confidence means anything: filings split at the median confidence, below it ("low") and at or
    # above it ("high"). "materiality" gives each half's n, spearman and gap_ratio; "direction" gives each half's n
    # and hit_rate over good and bad labels. Each also has a 90% bootstrap interval for high minus low:
    # spearman_diff_ci_low/high and hit_rate_diff_ci_low/high (null when no resample defines the difference).
    # A key is absent when either half would have fewer than MIN_CONFIDENCE_HALF filings (scores stored before
    # confidence was recorded have none).
    by_confidence: dict[str, dict] = field(default_factory=dict)
    # How many by_event entries have a Spearman (k) and the confidence level each of their intervals is drawn at,
    # 1 - EVENT_FAMILY_ALPHA / k, so that together they miss 0 by chance about EVENT_FAMILY_ALPHA of the time.
    # 0 and NaN when no event has a Spearman (and in reports written before it existed, whose intervals are 90%).
    event_spearman_k: int = 0
    event_ci_level: float = float("nan")
    # How many hit-rate differences by_direction reports (k) and the level each interval is drawn at,
    # 1 - DIRECTION_FAMILY_ALPHA / k. 0 and NaN when no label has a hit rate (and in reports written before it
    # existed, whose intervals are 90%).
    direction_ci_k: int = 0
    direction_ci_level: float = float("nan")
    # The live forward period: filings scored before their event day's close (see is_forward), the ones Jev can't
    # have seen the outcome of in training. forward_n counts them whatever their number; `forward` repeats the
    # headline metrics over just them (n, gap_ratio and gap_ci_low/high, spearman and spearman_ci_low/high,
    # hit_rate_top10_daily, big_move_base_rate, top10_days, hit_rate_top10_diff_ci_low/high,
    # day_shuffled_hit_rate_p, and the rule comparison: rule_flagged, rule_lift, jev_lift_same_budget,
    # lift_diff_ci_low/high, random_lift_p, day_shuffled_lift_p) and is empty below MIN_OUTCOMES forward filings.
    # The gap uses the full sample's cap, so it is on the same scale as gap_ratio. It also holds by_direction over
    # the forward filings (same entries as the top-level one, empty when no label has MIN_GROUP forward filings) with
    # its own direction_ci_k and direction_ci_level, so the family is the forward labels that qualify.
    forward_n: int = 0
    forward: dict[str, Any] = field(default_factory=dict)
    # One-sided permutation p-values for gap_ratio and spearman against the shuffled baseline (see
    # _permutation_p): the share of score shuffles that match or beat Jev. NaN when the metric or every shuffle is
    # undefined (and in reports written before they existed).
    random_gap_p: float = float("nan")
    random_spearman_p: float = float("nan")
    # The same p-values against a stricter null that shuffles scores only among filings with the same event_day
    # (see _day_shuffled). A model that only knows which days are volatile passes the whole-sample shuffle but not
    # this one. NaN when no event day has two or more filings (and in reports written before they existed).
    day_shuffled_gap_p: float = float("nan")
    day_shuffled_spearman_p: float = float("nan")
    # Permutation p-values for jev_lift_same_budget: how often the top rule_flagged filings of a score shuffle
    # (whole-sample, then within-day) match or beat Jev's top-k lift. lift_diff_ci_low/high says how precisely
    # Jev's edge over the rule is measured; these say whether a scorer with no information could have reached
    # Jev's lift at the rule's alert volume. NaN when the rule flags none or all of the filings (and in reports
    # written before they existed).
    random_lift_p: float = float("nan")
    day_shuffled_lift_p: float = float("nan")
    # Permutation p-value for hit_rate_top10_daily: how often shuffling materiality among each top-10 day's filings
    # picks at least as many big movers as Jev's top DAILY_PICKS did (see _top10_shuffled_rates). The interval
    # above says how precisely the edge over big_move_base_rate is measured; this says how often a scorer with no
    # within-day information would reach it. NaN when top10_days is 0 (and in reports written before it existed).
    day_shuffled_hit_rate_p: float = float("nan")
    # How many shuffles each baseline above (and the forward block's) draws, so a reader can tell how finely its
    # p-values resolve: the smallest is 1 / (1 + shuffles). 0 in reports written before it was recorded.
    shuffles: int = 0

    def to_json(self) -> str:
        # Undefined metrics (no rule flags, all scores tied, ...) are NaN in memory. Bare NaN tokens
        # aren't JSON and make strict readers reject the whole file, so they go out as null, and
        # allow_nan=False makes any that slip past fail here instead of in someone else's parser.
        return json.dumps(_finite_or_none(asdict(self)), indent=2, allow_nan=False)


def _finite_or_none(value):
    if isinstance(value, dict):
        return {k: _finite_or_none(v) for k, v in value.items()}
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _ranked(score: pd.Series) -> pd.Index:
    """Index of `score` highest first. Stable, so tied filings keep their row order and every cut
    through a block of equal scores (top 10%, bottom 50%, Jev's top k) picks the same filings.
    """
    return score.sort_values(ascending=False, kind="stable").index


def _gap(score: pd.Series, move: pd.Series) -> float:
    order = _ranked(score)
    n = len(order)
    top = move.loc[order[: max(1, n // 10)]].mean()
    bottom = move.loc[order[n // 2:]].mean()
    return float(top / bottom) if bottom else float("nan")


def bootstrap_gap_ci(score: pd.Series, move: pd.Series, resamples: int = 1000, level: float = 0.90,
                     seed: int = 7) -> tuple[float, float]:
    """Percentile bootstrap interval for the top-10% / bottom-50% gap ratio.

    Rows are resampled with replacement, so a backfill of a few hundred filings shows how much
    the headline ratio could move on a different sample of the same size.
    """
    s, m = score.to_numpy(dtype=float), move.to_numpy(dtype=float)
    n = len(s)
    top_n, bottom_start = max(1, n // 10), n // 2

    def gaps(idx: np.ndarray) -> np.ndarray:
        order = np.argsort(-s[idx], axis=1, kind="stable")
        ranked = np.take_along_axis(m[idx], order, axis=1)
        top = ranked[:, :top_n].mean(axis=1)
        bottom = ranked[:, bottom_start:].mean(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            return np.where(bottom > 0, top / bottom, np.nan)

    return _percentile_ci(_per_resample(np.random.default_rng(seed), n, resamples, gaps), level)


def _percentile_ci(values: np.ndarray, level: float) -> tuple[float, float]:
    """The central `level` interval of the finite bootstrap draws, or NaNs when fewer than MIN_DEFINED_DRAWS of
    them are finite.

    `values` holds one entry per requested draw, NaN where the statistic was undefined. The draws that survive
    aren't a random subset: they are the ones that happened to contain the rare rows the statistic needs (a rule
    flag, a called filing, a non-constant side), so an interval from a small share of them is narrower than the
    sample supports and is reported as n/a instead.
    """
    finite = np.isfinite(values)
    if not len(values) or finite.sum() < MIN_DEFINED_DRAWS * len(values):
        return float("nan"), float("nan")
    values = values[finite]
    tail = (1 - level) / 2 * 100
    low, high = np.percentile(values, [tail, 100 - tail])
    return float(low), float(high)


def _row_ranks(x: np.ndarray) -> np.ndarray:
    """Average ranks (1-based) within each row of a 2-D array, NaN entries left NaN: `DataFrame(x).rank(axis=1)`
    without pandas.

    Each row is sorted once; a run of equal values shares the mean of the positions it covers, so tied scores get
    average ranks as in `spearman`. NaNs sort last and never equal each other, so they don't shift the real
    entries' ranks. The pandas row rank took most of a Spearman bootstrap's time on a year of filings.
    """
    x = np.asarray(x, dtype=float)
    if x.size == 0:
        return x.copy()
    rows, n = x.shape
    order = np.argsort(x, axis=1, kind="stable")
    ordered = np.take_along_axis(x, order, axis=1)
    starts = np.ones((rows, n), dtype=bool)
    starts[:, 1:] = ordered[:, 1:] != ordered[:, :-1]
    group = np.cumsum(starts.ravel()) - 1
    positions = np.tile(np.arange(1, n + 1, dtype=float), rows)
    mean_position = np.bincount(group, weights=positions) / np.bincount(group)
    ranks = np.empty_like(x)
    np.put_along_axis(ranks, order, mean_position[group].reshape(rows, n), axis=1)
    ranks[np.isnan(x)] = np.nan
    return ranks


def _row_spearman(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Spearman of each row of `x` against the same row of `y` (ties get average ranks, as in `spearman`); NaN for
    a row where either side is constant."""
    rx = pd.DataFrame(x).rank(axis=1).to_numpy(copy=True)
    ry = pd.DataFrame(y).rank(axis=1).to_numpy(copy=True)
    rx -= rx.mean(axis=1, keepdims=True)
    ry -= ry.mean(axis=1, keepdims=True)
    num = (rx * ry).sum(axis=1)
    den = np.sqrt((rx * rx).sum(axis=1) * (ry * ry).sum(axis=1))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / den, np.nan)


def bootstrap_spearman_ci(score: pd.Series, move: pd.Series, resamples: int = 1000, level: float = 0.90,
                          seed: int = 7) -> tuple[float, float]:
    """Percentile bootstrap interval for the overall Spearman of `score` against `move`.

    Rows are resampled with replacement, like `bootstrap_gap_ci`; resamples where either side came out constant
    have no rank correlation and are dropped.
    """
    s, m = score.to_numpy(dtype=float), move.to_numpy(dtype=float)
    rhos = _per_resample(np.random.default_rng(seed), len(s), resamples, lambda idx: _row_spearman(s[idx], m[idx]))
    return _percentile_ci(rhos, level)


def _day_clusters(days: pd.Series) -> list[np.ndarray]:
    """Row positions of each event day's filings, days in sorted order, then each row without a day on its own."""
    d = days.to_numpy(dtype=object)
    pos = np.arange(len(d))
    known = pd.notna(d)
    named = pd.Series(pos[known]).groupby(d[known], sort=True).indices.values()
    return [pos[known][g] for g in named] + [np.array([p]) for p in pos[~known]]


def _per_day_resample(rng: np.random.Generator, clusters: list[np.ndarray], resamples: int,
                      stat) -> np.ndarray:
    """`stat` of each of `resamples` day-clustered bootstrap draws, BOOTSTRAP_CHUNK draws at a time.

    A draw picks len(clusters) days with replacement and stacks every filing of each, so draws differ in length.
    `stat` gets a (rows, width) matrix of row positions, padded with -1 past each draw's length, and the lengths.
    """
    sizes = np.array([len(c) for c in clusters])
    parts = []
    for start in range(0, resamples, BOOTSTRAP_CHUNK):
        picks = rng.integers(0, len(clusters), size=(min(BOOTSTRAP_CHUNK, resamples - start), len(clusters)))
        lengths = sizes[picks].sum(axis=1)
        idx = np.full((len(picks), int(lengths.max())), -1)
        for row, chosen in enumerate(picks):
            idx[row, :lengths[row]] = np.concatenate([clusters[c] for c in chosen])
        parts.append(stat(idx, lengths))
    return np.concatenate(parts) if parts else np.empty(0)


def _padded(values: np.ndarray, idx: np.ndarray) -> np.ndarray:
    return np.where(idx >= 0, values[idx], np.nan)


def _padded_gaps(s: np.ndarray, m: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """The top-10% / bottom-50% gap of each row of `s` (scores) and `m` (moves), NaN-padded past `lengths`.

    The cuts follow `_gap` on each row's own length; padding sorts after every real score.
    """
    order = np.argsort(np.where(np.isnan(s), np.inf, -s), axis=1, kind="stable")
    cum = np.cumsum(np.nan_to_num(np.take_along_axis(m, order, axis=1)), axis=1)
    rows = np.arange(len(lengths))
    top_n, half = np.maximum(1, lengths // 10), lengths // 2
    top = cum[rows, top_n - 1] / top_n
    before_half = np.where(half > 0, cum[rows, np.maximum(half, 1) - 1], 0.0)
    bottom = (cum[rows, lengths - 1] - before_half) / (lengths - half)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(bottom > 0, top / bottom, np.nan)


def _padded_spearman(x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """`_row_spearman` over NaN-padded rows: each row's ranks and means use only its real entries."""
    rx = pd.DataFrame(x).rank(axis=1).to_numpy(copy=True)
    ry = pd.DataFrame(y).rank(axis=1).to_numpy(copy=True)
    rx = np.nan_to_num(rx - np.nanmean(rx, axis=1, keepdims=True))
    ry = np.nan_to_num(ry - np.nanmean(ry, axis=1, keepdims=True))
    num = (rx * ry).sum(axis=1)
    den = np.sqrt((rx * rx).sum(axis=1) * (ry * ry).sum(axis=1))
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(den > 0, num / den, np.nan)


def _day_bootstrap_ci(score: pd.Series, move: pd.Series, days: pd.Series, stat, resamples: int, level: float,
                      seed: int) -> tuple[float, float]:
    clusters = _day_clusters(days)
    if len(clusters) < MIN_CI_DAYS:
        return float("nan"), float("nan")
    s, m = score.to_numpy(dtype=float), move.to_numpy(dtype=float)
    draws = _per_day_resample(np.random.default_rng(seed), clusters, resamples,
                              lambda idx, lengths: stat(_padded(s, idx), _padded(m, idx), lengths))
    return _percentile_ci(draws, level)


def bootstrap_gap_ci_by_day(score: pd.Series, move: pd.Series, days: pd.Series, resamples: int = 1000,
                            level: float = 0.90, seed: int = 7) -> tuple[float, float]:
    """Like `bootstrap_gap_ci`, but each resample draws whole event days (`days`) with replacement.

    Filings on one day share its market: a CPI print or a sector selloff moves them together, so resampling them
    one at a time treats a few days' shocks as many independent draws and gives too narrow an interval. Rows
    without a day are their own cluster. NaN below MIN_CI_DAYS clusters, where a few days decide every draw.
    """
    return _day_bootstrap_ci(score, move, days, _padded_gaps, resamples, level, seed)


def bootstrap_spearman_ci_by_day(score: pd.Series, move: pd.Series, days: pd.Series, resamples: int = 1000,
                                 level: float = 0.90, seed: int = 7) -> tuple[float, float]:
    """Like `bootstrap_spearman_ci`, but each resample draws whole event days, as in `bootstrap_gap_ci_by_day`."""
    return _day_bootstrap_ci(score, move, days, lambda s, m, _: _padded_spearman(s, m), resamples, level, seed)


def _resample(rng: np.random.Generator, n: int, resamples: int) -> np.ndarray:
    return rng.integers(0, n, size=(resamples, n))


def _per_resample(rng: np.random.Generator, n: int, resamples: int, stat) -> np.ndarray:
    """`stat` of each of `resamples` bootstrap index rows over `n` rows, drawn BOOTSTRAP_CHUNK rows at a time.

    `stat` takes a (rows, n) index matrix and returns one value per row. The chunks are drawn from `rng` in order,
    which yields exactly the rows one (resamples, n) draw would, so peak memory is BOOTSTRAP_CHUNK x n without
    shifting any interval for a given seed.
    """
    parts = [stat(_resample(rng, n, min(BOOTSTRAP_CHUNK, resamples - start)))
             for start in range(0, resamples, BOOTSTRAP_CHUNK)]
    return np.concatenate(parts) if parts else np.empty(0)


def bootstrap_spearman_diff_ci(low: tuple[pd.Series, pd.Series], high: tuple[pd.Series, pd.Series],
                               resamples: int = 1000, level: float = 0.90, seed: int = 7) -> tuple[float, float]:
    """Percentile bootstrap interval for Spearman(high) - Spearman(low), each a (score, move) pair.

    Rows are resampled within each half, so each half keeps its size. An interval that spans 0 means the two
    halves' rank correlations can't be told apart on this sample.
    """
    rng = np.random.default_rng(seed)
    draws = []
    for x, y in (high, low):
        xs, ys = x.to_numpy(dtype=float), y.to_numpy(dtype=float)
        draws.append(_per_resample(rng, len(xs), resamples,
                                   lambda idx, xs=xs, ys=ys: _row_spearman(xs[idx], ys[idx])))
    return _percentile_ci(draws[0] - draws[1], level)


def bootstrap_rate_diff_ci(low: pd.Series, high: pd.Series, resamples: int = 1000, level: float = 0.90,
                           seed: int = 7) -> tuple[float, float]:
    """Percentile bootstrap interval for mean(high) - mean(low) of two boolean series, resampled within each."""
    rng = np.random.default_rng(seed)
    means = []
    for hits in (high, low):
        h = hits.to_numpy(dtype=float)
        means.append(_per_resample(rng, len(h), resamples, lambda idx, h=h: h[idx].mean(axis=1)))
    return _percentile_ci(means[0] - means[1], level)


def bootstrap_lift_diff_ci(score: pd.Series, move: pd.Series, flag: pd.Series, resamples: int = 1000,
                           level: float = 0.90, seed: int = 7) -> tuple[float, float]:
    """Percentile bootstrap interval for Jev's lift at the rule's alert volume minus the rule's own lift.

    Each resample recounts the rule's flags (k) and takes Jev's top k of the resampled rows, as `evaluate` does on
    the full sample. Resamples where either lift is undefined (no flags, every row flagged, or the unflagged rows
    never moved) are dropped.
    """
    s, m, f = score.to_numpy(dtype=float), move.to_numpy(dtype=float), flag.to_numpy(dtype=bool)
    n = len(s)

    def lift_diffs(idx: np.ndarray) -> np.ndarray:
        ms, fs = m[idx], f[idx]
        k = fs.sum(axis=1)
        order = np.argsort(-s[idx], axis=1, kind="stable")
        ranked = np.take_along_axis(ms, order, axis=1)
        top = np.arange(n) < k[:, None]
        with np.errstate(divide="ignore", invalid="ignore"):
            return _lift_rows(ranked, top, k, n) - _lift_rows(ms, fs, k, n)

    return _percentile_ci(_per_resample(np.random.default_rng(seed), n, resamples, lift_diffs), level)


def _padded_lift_diffs(s: np.ndarray, m: np.ndarray, f: np.ndarray, lengths: np.ndarray) -> np.ndarray:
    """Jev's top-k lift minus the rule's for each NaN-padded row, k being that row's own flag count.

    `s` and `m` are padded with NaN and `f` with False past `lengths`; padding sorts after every real score and
    adds nothing to either mean, so each row matches `bootstrap_lift_diff_ci`'s statistic on its real entries.
    """
    ms = np.nan_to_num(m)
    k = f.sum(axis=1)
    order = np.argsort(np.where(np.isnan(s), np.inf, -s), axis=1, kind="stable")
    ranked = np.take_along_axis(ms, order, axis=1)
    top = np.arange(s.shape[1]) < k[:, None]
    with np.errstate(divide="ignore", invalid="ignore"):
        return _lift_rows(ranked, top, k, lengths) - _lift_rows(ms, f, k, lengths)


def bootstrap_lift_diff_ci_by_day(score: pd.Series, move: pd.Series, flag: pd.Series, days: pd.Series,
                                  resamples: int = 1000, level: float = 0.90, seed: int = 7) -> tuple[float, float]:
    """Like `bootstrap_lift_diff_ci`, but each resample draws whole event days, as in `bootstrap_gap_ci_by_day`.

    The rule's flags and Jev's top k on one day ride the same market, so a day with a large shock lifts both sides
    at once. Each draw recounts the rule's flags over the days it drew. NaN below MIN_CI_DAYS clusters.
    """
    clusters = _day_clusters(days)
    if len(clusters) < MIN_CI_DAYS:
        return float("nan"), float("nan")
    s, m, f = score.to_numpy(dtype=float), move.to_numpy(dtype=float), flag.to_numpy(dtype=bool)
    draws = _per_day_resample(
        np.random.default_rng(seed), clusters, resamples,
        lambda idx, lengths: _padded_lift_diffs(_padded(s, idx), _padded(m, idx), (idx >= 0) & f[idx], lengths))
    return _percentile_ci(draws, level)


def bootstrap_hit_diff_ci(called: pd.Series, hit: pd.Series, within: pd.Series | None = None,
                          resamples: int = 1000, level: float = 0.90, seed: int = 7) -> tuple[float, float]:
    """Percentile bootstrap interval for a label's hit rate minus its base rate.

    The hit rate is the share of `called` rows (those within `within`, when given) that are `hit`; the base rate
    is the share of all rows within `within` that are. Every row is resampled, not just the called ones, so the
    base rate moves with each draw as well; resamples with no called row are dropped.
    """
    h = hit.to_numpy(dtype=bool)
    w = np.ones(len(h), dtype=bool) if within is None else within.to_numpy(dtype=bool)
    c = called.to_numpy(dtype=bool) & w

    def diffs(idx: np.ndarray) -> np.ndarray:
        hi, ci, wi = h[idx], c[idx], w[idx]
        n_called, n_within = ci.sum(axis=1), wi.sum(axis=1)
        with np.errstate(divide="ignore", invalid="ignore"):
            rate = (hi & ci).sum(axis=1) / n_called
            base = (hi & wi).sum(axis=1) / n_within
        return np.where((n_called > 0) & (n_within > 0), rate - base, np.nan)

    return _percentile_ci(_per_resample(np.random.default_rng(seed), len(h), resamples, diffs), level)


def bootstrap_top10_diff_ci(hits: Sequence[int], picks: Sequence[int], movers: Sequence[int], filings: Sequence[int],
                            resamples: int = 1000, level: float = 0.90, seed: int = 7) -> tuple[float, float]:
    """Percentile bootstrap interval for the pooled top-10 hit rate minus the pooled base rate.

    Each argument has one entry per qualifying event day: the top picks that moved, how many picks, the day's
    filings that moved, and how many filings. Days are resampled with replacement and both rates re-pooled in each
    draw, so a few volatile days can't pass for many independent picks. NaNs when there are no days.
    """
    h, p, m, f = (np.asarray(a, dtype=float) for a in (hits, picks, movers, filings))
    if not len(h):
        return float("nan"), float("nan")

    def diffs(idx: np.ndarray) -> np.ndarray:
        return h[idx].sum(axis=1) / p[idx].sum(axis=1) - m[idx].sum(axis=1) / f[idx].sum(axis=1)

    return _percentile_ci(_per_resample(np.random.default_rng(seed), len(h), resamples, diffs), level)


def _lift_rows(move: np.ndarray, flag: np.ndarray, k: np.ndarray, n: int | np.ndarray) -> np.ndarray:
    """`_lift` for each row: mean move of the k flagged over mean move of the rest, NaN where undefined.

    `n` is the row length, or one length per row for NaN-padded rows.
    """
    flagged = (move * flag).sum(axis=1) / k
    rest = (move * ~flag).sum(axis=1) / (n - k)
    return np.where((k > 0) & (k < n) & (rest > 0), flagged / rest, np.nan)


def _lift(flag: pd.Series, move: pd.Series) -> float:
    if flag.all() or not flag.any():
        return float("nan")
    rest = move[~flag].mean()
    return float(move[flag].mean() / rest) if rest else float("nan")


def winsorize(move: pd.Series, pct: float = WINSOR_PCT) -> tuple[pd.Series, float, int]:
    """`move` capped at its `pct` quantile, the cap, and how many values were above it."""
    cap = float(move.quantile(pct))
    over = int((move > cap).sum())
    return move.clip(upper=cap), cap, over


# Shuffles per permutation baseline. At 2,000 the p-values' own Monte Carlo error is about 0.005 near p = 0.05
# (it was 0.015 at 200, as large as the gaps between printed p-values) and the smallest is 1/2,001, which leaves
# room for the family-wise corrections that divide alpha further.
SHUFFLES = 2000
SHUFFLE_BATCH = 250  # permutations scored per matrix, so 2,000 shuffles of a few thousand rows stay a few MB


def _batch_gaps(fake: np.ndarray, move: np.ndarray) -> np.ndarray:
    """`_gap` for each row of `fake` (a matrix of permuted scores) against the same `move`.

    The same cut as `_gap`: a stable sort highest first, so tied scores keep their row order, and NaN where the
    bottom half's mean is zero.
    """
    n = fake.shape[1]
    order = np.argsort(-fake, axis=1, kind="stable")
    ranked = move[order]
    top = ranked[:, : max(1, n // 10)].mean(axis=1)
    bottom = ranked[:, n // 2:].mean(axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return np.where(bottom != 0, top / bottom, np.nan)


def _batch_top_k_lifts(fake: np.ndarray, move: np.ndarray, k: int) -> np.ndarray:
    """`_lift` of the top `k` of each row of `fake` (a matrix of permuted scores) against the same `move`.

    The same cut as Jev's top k in `_rule_comparison`: a stable sort highest first, so tied scores keep their row
    order. NaN where the lift is undefined (k of 0 or every row, or a zero mean over the rest).
    """
    rows, n = fake.shape
    if not 0 < k < n:
        return np.full(rows, np.nan)
    flag = np.zeros(fake.shape, dtype=bool)
    np.put_along_axis(flag, np.argsort(-fake, axis=1, kind="stable")[:, :k], True, axis=1)
    with np.errstate(divide="ignore", invalid="ignore"):
        return _lift_rows(move[None, :], flag, np.full(rows, k), n)


def _shuffle_stats(score: pd.Series, move: pd.Series, raw_move: pd.Series, draw, shuffles: int,
                   k: int = 0) -> tuple[list[float], list[float], list[float]]:
    """The gap (on `move`), Spearman (on `raw_move`) and lift of the top `k` (on `move`) for `shuffles`
    rearrangements of `score`, each given by `draw()` as an array of row positions. The lifts are NaN when `k` is
    0 (the rule flagged nothing) or every row.

    Scored SHUFFLE_BATCH at a time: one pandas sort and rank correlation per shuffle made a few thousand shuffles
    take seconds. A rearrangement of the scores rearranges their (average, tie-aware) ranks the same way, so the
    ranks are computed once and each shuffle's Spearman is a dot product, matching `spearman` on the shuffled
    scores; it is NaN when either side is constant.
    """
    values = score.to_numpy(dtype=float)
    m = move.to_numpy(dtype=float)
    rs = score.rank().to_numpy(dtype=float, copy=True)
    rm = raw_move.rank().to_numpy(dtype=float, copy=True)
    rs -= rs.mean()
    rm -= rm.mean()
    den = math.sqrt(float((rs * rs).sum() * (rm * rm).sum()))
    gaps: list[float] = []
    rhos: list[float] = []
    lifts: list[float] = []
    for start in range(0, shuffles, SHUFFLE_BATCH):
        idx = np.stack([draw() for _ in range(min(SHUFFLE_BATCH, shuffles - start))])
        fake = values[idx]
        gaps.extend(_batch_gaps(fake, m).tolist())
        rhos.extend((rs[idx] @ rm / den).tolist() if den > 0 else [float("nan")] * len(idx))
        lifts.extend(_batch_top_k_lifts(fake, m, k).tolist())
    return gaps, rhos, lifts


def _shuffled(score: pd.Series, move: pd.Series, raw_move: pd.Series, shuffles: int, seed: int,
              k: int = 0) -> tuple[list[float], list[float], list[float]]:
    """The gap (on the capped `move`), the Spearman (on `raw_move`) and the top-`k` lift (on `move`) for
    `shuffles` permutations of `score`.

    Its own generator per call, so the shuffles of one set of rows don't depend on what else was drawn first.
    """
    rng = np.random.default_rng(seed)
    n = len(score)
    return _shuffle_stats(score, move, raw_move, lambda: rng.permutation(n), shuffles, k)


def _day_shuffled(score: pd.Series, move: pd.Series, raw_move: pd.Series, days: pd.Series, shuffles: int,
                  seed: int, k: int = 0) -> tuple[list[float], list[float], list[float]]:
    """Like _shuffled, but each permutation moves scores only among filings with the same `days` value.

    The whole-sample shuffle also breaks the link between a score and its day, so a model that scores filings higher
    on heavy market days looks skilled against it even if it can't rank the filings within any one day, which is
    what the daily picks and routing rely on. Days with a single filing (and rows without a day) keep their score.
    Empty lists when no day has two or more filings: there is no within-day ranking to test.
    """
    values = score.to_numpy()
    groups = [pos for pos in days.reset_index(drop=True).groupby(days.to_numpy(), sort=True).indices.values()
              if len(pos) > 1]
    if not groups:
        return [], [], []
    rng = np.random.default_rng(seed)
    identity = np.arange(len(values))

    def draw() -> np.ndarray:
        idx = identity.copy()
        for pos in groups:
            idx[pos] = rng.permutation(pos)
        return idx

    return _shuffle_stats(score, move, raw_move, draw, shuffles, k)


def evaluate(df: pd.DataFrame, shuffles: int = SHUFFLES, seed: int = 7) -> Report:
    if len(df) < MIN_OUTCOMES:
        raise NotEnoughOutcomes(len(df))
    # A fixed row order, so the tie-breaking in the cuts below (and the shuffled baseline) doesn't
    # depend on how SQLite happened to return the rows.
    df = df.sort_values("accession_no", kind="stable").reset_index(drop=True)
    score, raw_move = df["materiality"], df["abs_ar"]
    move, cap, capped = winsorize(raw_move)

    # Round half up so each bucket covers [k - 0.5, k + 0.5). Series.round() rounds halves to even,
    # which sends 2.5 down to 2 and 3.5 up to 4 and makes the middle buckets uneven.
    bucket = np.floor(score + 0.5).clip(1, 5).astype(int)
    by_score = {
        str(k): {"n": int(len(g)), "mean_abs_ar": float(g.mean())} for k, g in move.groupby(bucket)
    }
    order = _ranked(score)
    n = len(df)

    top10 = _top10(df, seed, shuffles)

    rule = _rule_comparison(score, move, df["items"], seed)
    k = int(rule["rule_flagged"])
    rand_gaps, rand_rhos, rand_lifts = _shuffled(score, move, raw_move, shuffles, seed, k)
    day_gaps, day_rhos, day_lifts = _day_shuffled(score, move, raw_move, df["event_day"], shuffles, seed, k)
    days = df["event_day"]
    ci_low, ci_high = bootstrap_gap_ci_by_day(score, move, days, seed=seed)
    rho_low, rho_high = bootstrap_spearman_ci_by_day(score, raw_move, days, seed=seed)
    iid_low, iid_high = bootstrap_gap_ci(score, move, seed=seed)
    iid_rho_low, iid_rho_high = bootstrap_spearman_ci(score, raw_move, seed=seed)

    by_event, event_k, event_level = _by_event(df, move, seed)
    by_direction, direction_k, direction_level = _by_direction(df["direction"], df["abnormal_return"],
                                                               df["materiality"], cap, seed)
    by_confidence = _by_confidence(df, move, seed)
    # Frames built by hand (and stores read before scored_at was loaded) have no forward column: all backfill.
    forward = df["forward"].astype(bool) if "forward" in df else pd.Series(False, index=df.index)

    gap_ratio, rho = _gap(score, move), spearman(score, raw_move)

    return Report(
        n=n,
        by_score=by_score,
        top10_mean=float(move.loc[order[: max(1, n // 10)]].mean()),
        bottom50_mean=float(move.loc[order[n // 2:]].mean()),
        gap_ratio=gap_ratio,
        gap_ci_low=ci_low,
        gap_ci_high=ci_high,
        spearman=rho,
        hit_rate_top10_daily=top10["hit_rate_top10_daily"],
        random_gap_ratio=_mean_defined(rand_gaps),
        random_spearman=_mean_defined(rand_rhos),
        rule_flagged=int(rule["rule_flagged"]),
        rule_lift=rule["rule_lift"],
        jev_lift_same_budget=rule["jev_lift_same_budget"],
        by_event=by_event,
        # An unknown cost is not a zero one: averaging it in as free would pull the per-filing cost down.
        cost_per_filing_usd=float(df["cost_usd"].mean()) if df["cost_usd"].notna().any() else float("nan"),
        median_latency_ms=float(df["latency_ms"].median()),
        cost_unknown=int(df["cost_usd"].isna().sum()),
        top10_days=int(top10["top10_days"]),
        big_move_base_rate=top10["big_move_base_rate"],
        hit_rate_top10_diff_ci_low=top10["hit_rate_top10_diff_ci_low"],
        hit_rate_top10_diff_ci_high=top10["hit_rate_top10_diff_ci_high"],
        lift_diff_ci_low=rule["lift_diff_ci_low"],
        lift_diff_ci_high=rule["lift_diff_ci_high"],
        spearman_ci_low=rho_low,
        spearman_ci_high=rho_high,
        ci_days=len(_day_clusters(days)),
        gap_ci_iid_low=iid_low,
        gap_ci_iid_high=iid_high,
        spearman_ci_iid_low=iid_rho_low,
        spearman_ci_iid_high=iid_rho_high,
        abs_ar_cap=cap,
        capped=capped,
        by_direction=by_direction,
        by_confidence=by_confidence,
        event_spearman_k=event_k,
        event_ci_level=event_level,
        direction_ci_k=direction_k,
        direction_ci_level=direction_level,
        forward_n=int(forward.sum()),
        forward=_forward_block(df[forward], move, seed, shuffles, cap),
        random_gap_p=_permutation_p(gap_ratio, rand_gaps),
        random_spearman_p=_permutation_p(rho, rand_rhos),
        day_shuffled_gap_p=_permutation_p(gap_ratio, day_gaps),
        day_shuffled_spearman_p=_permutation_p(rho, day_rhos),
        random_lift_p=_permutation_p(rule["jev_lift_same_budget"], rand_lifts),
        day_shuffled_lift_p=_permutation_p(rule["jev_lift_same_budget"], day_lifts),
        day_shuffled_hit_rate_p=top10["day_shuffled_hit_rate_p"],
        shuffles=shuffles,
    )


def _rule_comparison(score: pd.Series, move: pd.Series, items: pd.Series, seed: int,
                     days: pd.Series | None = None) -> dict[str, float]:
    """Jev against the item-code rule at the same alert volume: the rule's flag count k, its lift, the lift of
    Jev's top k by score, and the 90% bootstrap interval for Jev's lift minus the rule's. Both lifts are NaN (not
    zero) when the rule flags none or all of the rows. Given `days`, the interval resamples whole event days
    (`bootstrap_lift_diff_ci_by_day`); otherwise single filings.
    """
    flag = rule_flag(items)
    k = int(flag.sum())
    jev_flag = pd.Series(False, index=score.index)
    jev_flag.loc[_ranked(score)[:k]] = True
    if days is None:
        low, high = bootstrap_lift_diff_ci(score, move, flag, seed=seed)
    else:
        low, high = bootstrap_lift_diff_ci_by_day(score, move, flag, days, seed=seed)
    return {
        "rule_flagged": k,
        "rule_lift": _lift(flag, move),
        "jev_lift_same_budget": _lift(jev_flag, move),
        "lift_diff_ci_low": low,
        "lift_diff_ci_high": high,
    }


def _top10(df: pd.DataFrame, seed: int, shuffles: int = SHUFFLES) -> dict[str, float]:
    """The top-10 daily hit rate, its base rate, how many days it pools, the 90% interval for the difference and
    the within-day permutation p-value for the hit rate.

    Only days with more filings than picks: on a thinner day the "top 10" is every filing, so Jev chose
    nothing and the day would just pull the rate toward the base rate. Picks are pooled across days,
    so a day with one filing can't weigh as much as a busy one.
    The base rate pools every filing on the same days: busy 8-K days skew small-cap and volatile, so a large
    share of them clears BIG_MOVE whatever Jev scored them.
    """
    day_hits, day_picks, day_movers, day_filings = [], [], [], []
    scores, movers = [], []
    for _, g in df.groupby("event_day"):
        if len(g) <= DAILY_PICKS:
            continue
        top = g.nlargest(DAILY_PICKS, "materiality")
        big = (g["abs_ar"] > BIG_MOVE).to_numpy()
        day_hits.append(int((top["abs_ar"] > BIG_MOVE).sum()))
        day_picks.append(len(top))
        day_movers.append(int(big.sum()))
        day_filings.append(len(g))
        scores.append(g["materiality"].to_numpy(dtype=float))
        movers.append(big)
    hits, picks, n_movers, filings = sum(day_hits), sum(day_picks), sum(day_movers), sum(day_filings)
    low, high = bootstrap_top10_diff_ci(day_hits, day_picks, day_movers, day_filings, seed=seed)
    rate = hits / picks if picks else float("nan")
    return {
        "hit_rate_top10_daily": rate,
        "big_move_base_rate": n_movers / filings if filings else float("nan"),
        "top10_days": len(day_picks),
        "hit_rate_top10_diff_ci_low": low,
        "hit_rate_top10_diff_ci_high": high,
        "day_shuffled_hit_rate_p": _permutation_p(rate, _top10_shuffled_rates(scores, movers, shuffles, seed)),
    }


def _top10_shuffled_rates(scores: list[np.ndarray], movers: list[np.ndarray], shuffles: int,
                          seed: int) -> list[float]:
    """The pooled top-DAILY_PICKS hit rate for `shuffles` within-day permutations of the scores.

    `scores[d]` and `movers[d]` are day d's materiality and big-mover flags in row order. Each shuffle moves the
    scores among that day's filings and picks its top DAILY_PICKS with nlargest's tie rule (the earlier row wins),
    so the days, their filings and their movers stay fixed and only the picks change: the null the hit rate is
    tested against. One permutation matrix per day rather than one pandas sort per shuffle and day. Empty when
    there are no days.
    """
    if not scores:
        return []
    rng = np.random.default_rng(seed)
    hits = np.zeros(shuffles, dtype=np.int64)
    for values, big in zip(scores, movers, strict=True):
        perm = np.argsort(rng.random((shuffles, len(values))), axis=1)
        picked = np.argsort(-values[perm], axis=1, kind="stable")[:, :DAILY_PICKS]
        hits += big[picked].sum(axis=1)
    return (hits / (DAILY_PICKS * len(scores))).tolist()


def _forward_block(fwd: pd.DataFrame, move: pd.Series, seed: int, shuffles: int = SHUFFLES,
                   cap: float = float("nan")) -> dict[str, Any]:
    """The headline metrics over the forward-period rows `fwd`, or {} below MIN_OUTCOMES of them.

    `move` is the full sample's capped |abnormal return|: recapping at the forward rows' own 99th percentile would
    put the two gaps on different scales, and on a few dozen filings would cap little more than the largest one.
    The permutation p-values shuffle scores among the forward filings only, so backfill rows can't move them. The
    within-day ones shuffle only among forward filings on the same event day: the forward period covers few days,
    so a handful of heavy market days can carry most of its large moves, and scoring those days higher isn't the
    within-day ranking the digest uses. NaN when no forward day has two or more filings.
    The gap, Spearman and Jev-minus-rule intervals resample whole forward event days (`ci_days` of them, each
    filing without a day counting one), since the forward period's few days each move many filings together; n/a
    below MIN_CI_DAYS. The rule comparison (rule_flagged, rule_lift, jev_lift_same_budget, lift_diff_ci_low/high) is
    recomputed over the forward rows alone, k being the rule's forward flags: if Jev's full-sample edge over the
    rule came from outcomes it saw in training, this is where it would disappear.
    by_direction repeats the direction table over the forward rows, its mean clipped at the full sample's `cap` and
    its base rates over forward filings only. The direction label is the output most exposed to memorized outcomes
    (for a backfilled filing Jev may simply know whether the stock rose), so this is the hit rate a live brief's
    tone can be judged by. Its family-wise level is set by the forward labels that qualify (direction_ci_k).
    """
    if len(fwd) < MIN_OUTCOMES:
        return {}
    score, capped, raw, days = fwd["materiality"], move.loc[fwd.index], fwd["abs_ar"], fwd["event_day"]
    gap_low, gap_high = bootstrap_gap_ci_by_day(score, capped, days, seed=seed)
    rho_low, rho_high = bootstrap_spearman_ci_by_day(score, raw, days, seed=seed)
    gap, rho = _gap(score, capped), spearman(score, raw)
    rule = _rule_comparison(score, capped, fwd["items"], seed, days)
    k = int(rule["rule_flagged"])
    rand_gaps, rand_rhos, rand_lifts = _shuffled(score, capped, raw, shuffles, seed, k)
    day_gaps, day_rhos, day_lifts = _day_shuffled(score, capped, raw, fwd["event_day"], shuffles, seed, k)
    by_direction, direction_k, direction_level = _by_direction(fwd["direction"], fwd["abnormal_return"], score,
                                                               cap, seed)
    return {
        "n": int(len(fwd)),
        "gap_ratio": gap,
        "gap_ci_low": gap_low,
        "gap_ci_high": gap_high,
        "random_gap_p": _permutation_p(gap, rand_gaps),
        "spearman": rho,
        "spearman_ci_low": rho_low,
        "spearman_ci_high": rho_high,
        "ci_days": len(_day_clusters(days)),
        "random_spearman_p": _permutation_p(rho, rand_rhos),
        "day_shuffled_gap_p": _permutation_p(gap, day_gaps),
        "day_shuffled_spearman_p": _permutation_p(rho, day_rhos),
        **rule,
        "random_lift_p": _permutation_p(rule["jev_lift_same_budget"], rand_lifts),
        "day_shuffled_lift_p": _permutation_p(rule["jev_lift_same_budget"], day_lifts),
        **_top10(fwd, seed, shuffles),
        "by_direction": by_direction,
        "direction_ci_k": direction_k,
        "direction_ci_level": direction_level,
    }


def _by_event(df: pd.DataFrame, move: pd.Series, seed: int) -> tuple[dict[str, dict[str, float]], int, float]:
    """`by_event`, the number k of its events with a Spearman, and the level their intervals are drawn at.

    Each interval is a family-wise one: at 1 - EVENT_FAMILY_ALPHA / k rather than a plain 90%, so reading the one
    event whose interval clears 0 out of eight isn't acting on noise more than about one time in ten. With a single
    event that is the plain 90% interval.
    """
    by_event = {ev: _event_entry(g, move) for ev, g in df.groupby("event") if len(g) >= MIN_GROUP}
    ranked = [ev for ev, v in by_event.items() if math.isfinite(v["spearman"])]
    if not ranked:
        return by_event, 0, float("nan")
    level = 1 - EVENT_FAMILY_ALPHA / len(ranked)
    for ev in ranked:
        g = df[df["event"] == ev]
        by_event[ev]["spearman_ci_low"], by_event[ev]["spearman_ci_high"] = bootstrap_spearman_ci(
            g["materiality"], g["abs_ar"], level=level, seed=seed)
    return by_event, len(ranked), level


def _event_entry(g: pd.DataFrame, move: pd.Series) -> dict[str, float]:
    """One event type's row of `by_event`, its interval still NaN (see _by_event). The Spearman is left NaN under
    MIN_EVENT_SPEARMAN filings: at that size a rank correlation is mostly noise, and so is the spread of its
    resamples."""
    entry = {"n": int(len(g)), "mean_abs_ar": float(move.loc[g.index].mean()),
             "spearman": float("nan"), "spearman_ci_low": float("nan"), "spearman_ci_high": float("nan")}
    if len(g) >= MIN_EVENT_SPEARMAN:
        entry["spearman"] = spearman(g["materiality"], g["abs_ar"])
    return entry


def _by_direction(direction: pd.Series, ar: pd.Series, materiality: pd.Series,
                  cap: float, seed: int = 7) -> tuple[dict[str, dict[str, float]], int, float]:
    """Mean signed abnormal return and hit rate for each direction label with MIN_GROUP or more filings, and the
    hit rate again over just the filings scored MATERIAL_SCORE or higher (once there are MIN_MATERIAL_HIT of them;
    material_n is kept below that so a reader sees why the rate is missing). Each hit rate comes with its base rate:
    the share of every evaluated filing (or every material one) that moved the label's way, whatever its label.

    The mean clips both tails at the cap used for the absolute moves, for the same reason: one buyout or
    collapse would otherwise set a group's average. A filing that moved exactly 0 counts as a miss.
    The material hit rate is the one that says whether a brief's tone can be trusted: briefs go out for material
    filings, and a label that is right on those and random on routine ones would otherwise read as barely better
    than a coin flip.
    The base rate is the bar a hit rate has to clear, not 50%: the share of filings that beat SPY on their event
    day drifts with the sample (dilutive financings push it down, a small-cap rally up), so a 58% hit rate for
    good is little skill if 56% of all filings rose anyway.
    Each hit rate minus its base rate also gets a bootstrap interval (hit_diff_ci_low/high and
    material_hit_diff_ci_low/high, NaN where the rate is): a few points over the base rate on a few dozen filings
    is what a label with no skill produces. The intervals are family-wise over the k differences reported, each at
    1 - DIRECTION_FAMILY_ALPHA / k, so one "material bad" interval clearing 0 among eight isn't read off noise
    more than about one time in ten; with a single difference that is the plain 90% interval. Returns
    by_direction, k and that level (0 and NaN when no label has a hit rate).
    """
    signed = ar.clip(lower=-cap, upper=cap) if math.isfinite(cap) else ar
    moved_all = np.sign(ar)
    is_material = materiality >= MATERIAL_SCORE
    out = {}
    # (label, key prefix, rows the base rate is over) for each difference to bracket, so k is known first.
    diffs: list[tuple[str, str, pd.Series | None]] = []
    for label, g in signed.groupby(direction):
        if len(g) < MIN_GROUP:
            continue
        sign = DIRECTION_SIGN.get(label)
        moved = np.sign(ar.loc[g.index])
        material = materiality.loc[g.index] >= MATERIAL_SCORE
        material_n = int(material.sum())
        if sign:
            diffs.append((label, "hit_diff_ci", None))
            if material_n >= MIN_MATERIAL_HIT:
                diffs.append((label, "material_hit_diff_ci", is_material))
        out[str(label)] = {
            "n": int(len(g)),
            "mean_ar": float(g.mean()),
            "hit_rate": float((moved == sign).mean()) if sign else float("nan"),
            "material_n": material_n,
            "material_hit_rate": (float((moved[material] == sign).mean())
                                  if sign and material_n >= MIN_MATERIAL_HIT else float("nan")),
            "base_rate": float((moved_all == sign).mean()) if sign else float("nan"),
            "material_base_rate": (float((moved_all[is_material] == sign).mean())
                                   if sign and material_n >= MIN_MATERIAL_HIT else float("nan")),
            "hit_diff_ci_low": float("nan"),
            "hit_diff_ci_high": float("nan"),
            "material_hit_diff_ci_low": float("nan"),
            "material_hit_diff_ci_high": float("nan"),
        }
    if not diffs:
        return out, 0, float("nan")
    level = 1 - DIRECTION_FAMILY_ALPHA / len(diffs)
    for label, key, within in diffs:
        called, hit = direction == label, moved_all == DIRECTION_SIGN[label]
        out[str(label)][f"{key}_low"], out[str(label)][f"{key}_high"] = bootstrap_hit_diff_ci(
            called, hit, within, level=level, seed=seed)
    return out, len(diffs), level


def _confidence_split(conf: pd.Series) -> tuple[float, pd.Index, pd.Index] | None:
    """The median of the known confidences and the rows below it and at or above it, or None when either side
    would be smaller than MIN_CONFIDENCE_HALF. Ties at the median go to the high side, so a confidence Jev gives
    to most filings can leave the halves uneven; each half reports its own n.
    """
    known = conf.dropna()
    if len(known) < 2 * MIN_CONFIDENCE_HALF:
        return None
    median = float(known.median())
    low, high = known.index[known < median], known.index[known >= median]
    if min(len(low), len(high)) < MIN_CONFIDENCE_HALF:
        return None
    return median, low, high


def _confidence_column(df: pd.DataFrame, name: str) -> pd.Series:
    """A confidence column as floats, all NaN when the frame doesn't carry it."""
    if name not in df:
        return pd.Series(np.nan, index=df.index)
    return pd.to_numeric(df[name], errors="coerce")


def _by_confidence(df: pd.DataFrame, move: pd.Series, seed: int = 7) -> dict[str, dict]:
    """Ranking quality on each side of the median materiality confidence, and the direction hit rate on each side
    of the median direction confidence. If confidence means anything, the high half should rank better and call
    the sign more often; if it doesn't, passing it to the agent only adds noise to the briefs.

    `move` is the capped |abnormal return| the overall gap uses; Spearman uses the raw moves, as it does overall.
    Each split also carries a 90% bootstrap interval for high minus low (Spearman for materiality, hit rate for
    direction): each half has only about half the filings, so a gap between them can easily be sampling noise.
    """
    out: dict[str, dict] = {}
    split = _confidence_split(_confidence_column(df, "materiality_confidence"))
    if split:
        median, *halves = split
        out["materiality"] = {"median": median} | {
            name: {"n": int(len(idx)), "spearman": spearman(df.loc[idx, "materiality"], df.loc[idx, "abs_ar"]),
                   "gap_ratio": _gap(df.loc[idx, "materiality"], move.loc[idx])}
            for name, idx in zip(("low", "high"), halves, strict=True)
        }
        low, high = ((df.loc[idx, "materiality"], df.loc[idx, "abs_ar"]) for idx in halves)
        ci = bootstrap_spearman_diff_ci(low, high, seed=seed)
        out["materiality"] |= {"spearman_diff_ci_low": ci[0], "spearman_diff_ci_high": ci[1]}
    called = df["direction"].isin(list(DIRECTION_SIGN))
    split = _confidence_split(_confidence_column(df, "direction_confidence")[called])
    if split:
        median, *halves = split
        sign = df["direction"].map(DIRECTION_SIGN)
        hit = np.sign(df["abnormal_return"]) == sign
        out["direction"] = {"median": median} | {
            name: {"n": int(len(idx)), "hit_rate": float(hit.loc[idx].mean())}
            for name, idx in zip(("low", "high"), halves, strict=True)
        }
        low_idx, high_idx = halves
        ci = bootstrap_rate_diff_ci(hit.loc[low_idx], hit.loc[high_idx], seed=seed)
        out["direction"] |= {"hit_rate_diff_ci_low": ci[0], "hit_rate_diff_ci_high": ci[1]}
    return out


def format_report(r: Report) -> str:
    lines = [
        f"Filings evaluated: {r.n}{_coverage_text(r)}",
        _cap_text(r),
        "",
        "Mean |abnormal return| by materiality score",
        *(f"  {k}: {v['mean_abs_ar']:.2%}  (n={v['n']})" for k, v in sorted(r.by_score.items())),
        *_by_event_lines(r.by_event, r.event_spearman_k),
        *_by_direction_lines(r.by_direction, r.direction_ci_k),
        *_by_confidence_lines(r.by_confidence),
        "",
        f"Top 10% vs bottom 50%:  {r.top10_mean:.2%} vs {r.bottom50_mean:.2%}  = {fmt_metric(r.gap_ratio, '.2f', 'x')}"
        f"  ({_ci_text(r)}; random {fmt_metric(r.random_gap_ratio, '.2f', 'x')}{_p_text(r.random_gap_p)}"
        f"{_p_text(r.day_shuffled_gap_p, 'within-day p')}{_shuffles_text(r, r.random_gap_p)})",
        f"Spearman score vs move: {fmt_metric(r.spearman, '.3f')}"
        f"  ({_spearman_ci_text(r)}; random {fmt_metric(r.random_spearman, '.3f')}{_p_text(r.random_spearman_p)}"
        f"{_p_text(r.day_shuffled_spearman_p, 'within-day p')}{_shuffles_text(r, r.random_spearman_p)})",
        f"Top-{DAILY_PICKS} daily picks moving > {BIG_MOVE:.0%}: {fmt_metric(r.hit_rate_top10_daily, '.0%')}"
        f"{_vs_all_text(r.big_move_base_rate)}  ({r.top10_days} days with more than {DAILY_PICKS} filings)"
        f"{_top10_diff_text(r)}",
        f"Item-code rule flags {r.rule_flagged}: lift {fmt_metric(r.rule_lift, '.2f', 'x')}; "
        f"Jev top {r.rule_flagged}: lift {fmt_metric(r.jev_lift_same_budget, '.2f', 'x')}"
        f"{_lift_p_text(r, r.random_lift_p, r.day_shuffled_lift_p)}; "
        f"Jev minus rule: {_diff_ci_text(r.lift_diff_ci_low, r.lift_diff_ci_high, '+.2f')}",
        f"Jev cost per filing: {_cost_text(r)}, median latency {fmt_metric(r.median_latency_ms, '.0f', ' ms')}",
        *_forward_lines(r),
    ]
    return "\n".join(lines)


def _p_text(p: float, label: str = "p") -> str:
    """", p=0.03" after a shuffled baseline, or nothing when the p-value is undefined."""
    return f", {label}={fmt_p(p)}" if math.isfinite(p) else ""


def _shuffles_text(r: Report, *ps: float | None) -> str:
    """" over 2,000 shuffles" after the printed p-values `ps`, so their resolution is on the page; nothing when none
    of them is printed or the report predates the count."""
    printed = any(math.isfinite(_number_or_nan(p)) for p in ps)
    return f" over {r.shuffles:,} shuffles" if r.shuffles and printed else ""


def _lift_p_text(r: Report, random_p: float | None, day_p: float | None) -> str:
    """" (p=0.003, within-day p=0.02 over 2,000 shuffles)" after Jev's top-k lift, or nothing when neither p-value
    is defined (the rule flagged nothing, or the report predates them)."""
    whole, day = _number_or_nan(random_p), _number_or_nan(day_p)
    if not (math.isfinite(whole) or math.isfinite(day)):
        return ""
    text = (_p_text(whole) + _p_text(day, "within-day p")).removeprefix(", ")
    return f" ({text}{_shuffles_text(r, whole, day)})"


def _number_or_nan(value: float | None) -> float:
    """A metric read back from a report dict: None (missing, or null in JSON) becomes NaN."""
    return float("nan") if value is None else float(value)


def _forward_lines(r: Report) -> list[str]:
    """The live forward period on its own: always its size, and the headline metrics once there are enough."""
    title = f"Live forward period (scored before the event day's close): {r.forward_n:,} filings"
    f = r.forward
    if not f:
        return ["", f"{title}; metrics from {MIN_OUTCOMES}"]
    days = f.get("ci_days")  # absent in reports written before the forward intervals resampled days
    over = f" over {days:,} days" if isinstance(days, int) else ""
    gap_ci, rho_ci = (_interval_text(f.get(f"{k}_ci_low"), f.get(f"{k}_ci_high"), spec, over)
                      for k, spec in (("gap", ".2f"), ("spearman", ".2f")))
    lines = [
        "",
        title,
        f"  Top 10% vs bottom 50%: {fmt_metric(f.get('gap_ratio'), '.2f', 'x')}  ({gap_ci}"
        f"{_p_text(_number_or_nan(f.get('random_gap_p')))}"
        f"{_p_text(_number_or_nan(f.get('day_shuffled_gap_p')), 'within-day p')}"
        f"{_shuffles_text(r, f.get('random_gap_p'), f.get('day_shuffled_gap_p'))})",
        f"  Spearman score vs move: {fmt_metric(f.get('spearman'), '.3f')}  ({rho_ci}"
        f"{_p_text(_number_or_nan(f.get('random_spearman_p')))}"
        f"{_p_text(_number_or_nan(f.get('day_shuffled_spearman_p')), 'within-day p')}"
        f"{_shuffles_text(r, f.get('random_spearman_p'), f.get('day_shuffled_spearman_p'))})",
        f"  Top-{DAILY_PICKS} daily picks moving > {BIG_MOVE:.0%}: {fmt_metric(f.get('hit_rate_top10_daily'), '.0%')}"
        f"{_vs_all_text(f.get('big_move_base_rate', float('nan')))}  ({f.get('top10_days', 0)} days with more than "
        f"{DAILY_PICKS} filings)",
    ]
    if f.get("top10_days"):
        p = _number_or_nan(f.get("day_shuffled_hit_rate_p"))  # absent in older reports
        lines[-1] += ("; minus all: " + _diff_ci_text(f.get("hit_rate_top10_diff_ci_low"),
                                                      f.get("hit_rate_top10_diff_ci_high"), "+.0%")
                      + _p_text(p, "within-day p") + _shuffles_text(r, p))
    if "rule_flagged" in f:  # absent in reports written before the forward rule comparison
        k = f["rule_flagged"]
        lines.append(f"  Item-code rule flags {k}: lift {fmt_metric(f.get('rule_lift'), '.2f', 'x')}; "
                     f"Jev top {k}: lift {fmt_metric(f.get('jev_lift_same_budget'), '.2f', 'x')}"
                     f"{_lift_p_text(r, f.get('random_lift_p'), f.get('day_shuffled_lift_p'))}; "
                     f"Jev minus rule: {_diff_ci_text(f.get('lift_diff_ci_low'), f.get('lift_diff_ci_high'), '+.2f')}")
    # Absent in reports written before the forward direction table; indented under the forward title.
    k = f.get("direction_ci_k")
    lines += [f"  {line}" if line else line
              for line in _by_direction_lines(f.get("by_direction") or {}, k if isinstance(k, int) else 0)[1:]]
    return lines


def _interval_text(low: float | None, high: float | None, spec: str, suffix: str = "") -> str:
    """"90% CI 0.12 to 0.40" and `suffix`, or "90% CI n/a" when either bound is missing or undefined."""
    if low is None or high is None or not (math.isfinite(low) and math.isfinite(high)):
        return "90% CI n/a"
    return f"90% CI {low:{spec}} to {high:{spec}}{suffix}"


def _by_event_lines(by_event: dict[str, dict[str, float]], k: int = 0) -> list[str]:
    """Rank correlation within each event type, biggest groups first. The overall Spearman mixes
    kinds of news with very different typical moves; this says whether Jev ranks within one. With more than one
    ranked event the intervals are family-wise over the k of them (see _by_event), and the header says so.
    """
    if not by_event:
        return []
    events = sorted(by_event.items(), key=lambda kv: (-kv[1]["n"], kv[0]))
    family = f"; CIs 90% family-wise over {k} events" if k > 1 else ""
    label = "CI" if k > 1 else "90% CI"
    return ["", f"By event ({MIN_GROUP}+ filings; Spearman for {MIN_EVENT_SPEARMAN}+{family})", *(
        f"  {ev}: {v['mean_abs_ar']:.2%} mean move, Spearman {fmt_metric(v['spearman'], '.2f')}"
        f"{_event_ci_text(v, label)}  (n={v['n']})"
        for ev, v in events
    )]


def _event_ci_text(v: dict[str, float], label: str = "90% CI") -> str:
    """" (90% CI +0.05 to +0.48)" after an event's Spearman, flagged when it spans 0 so the event Jev seems to rank
    best doesn't read as one it ranks at all; nothing when the event has no Spearman to bracket."""
    if not math.isfinite(v["spearman"]):
        return ""
    low, high = v.get("spearman_ci_low"), v.get("spearman_ci_high")
    if low is None or high is None or not (math.isfinite(low) and math.isfinite(high)):
        return f" ({label} n/a)"
    return f" ({label} {low:+.2f} to {high:+.2f}{', spans 0' if low <= 0 <= high else ''})"


def _by_direction_lines(by_direction: dict[str, dict[str, float]], k: int = 0) -> list[str]:
    """Signed move by direction label, in a fixed order. A good label should average a rise and a bad one a fall;
    the hit rate says how often the single filing went the way its label said, and the base rate after it how often
    any filing did. With more than one hit-rate difference the intervals are family-wise over the k of them (see
    _by_direction), and the header says so; older reports keep the plain 90% labels."""
    if not by_direction:
        return []
    order = {label: i for i, label in enumerate(("good", "bad", "mixed", "neutral"))}
    labels = sorted(by_direction, key=lambda label: (order.get(label, len(order)), label))
    family = f"; CIs 90% family-wise over {k} differences" if k > 1 else ""
    label_ci = "CI" if k > 1 else "90% CI"
    lines = ["", f"By direction ({MIN_GROUP}+ filings; scored {MATERIAL_SCORE:g}+ hit rate for {MIN_MATERIAL_HIT}+"
             f"{family})"]
    for label in labels:
        v = by_direction[label]
        hit_text = ""
        if label in DIRECTION_SIGN:
            hit_text = f", {fmt_metric(v.get('hit_rate'), '.0%')} moved that way{_base_text(v.get('base_rate'), 'all')}"
            material_hit = v.get("material_hit_rate")
            if material_hit is not None and math.isfinite(material_hit):
                hit_text += (f" ({material_hit:.0%} of {v['material_n']} scored {MATERIAL_SCORE:g}+"
                             f"{_base_text(v.get('material_base_rate'), f'all scored {MATERIAL_SCORE:g}+')})")
        lines.append(f"  {label}: {v['mean_ar']:+.2%} mean move{hit_text}  (n={v['n']})")
        if label in DIRECTION_SIGN:
            lines.append(_hit_diff_line(v, label_ci))
    return lines


def _hit_diff_line(v: dict, label: str = "90% CI") -> str:
    """The interval for a label's hit rate minus its base rate, and the material one when there is a material
    hit rate."""
    def ci(key: str) -> str:
        return _diff_ci_text(v.get(f"{key}_low"), v.get(f"{key}_high"), "+.0%", label)

    text = f"    minus all filings: {ci('hit_diff_ci')}"
    material_hit = v.get("material_hit_rate")
    if material_hit is not None and math.isfinite(material_hit):
        text += f"; scored {MATERIAL_SCORE:g}+ minus all scored {MATERIAL_SCORE:g}+: {ci('material_hit_diff_ci')}"
    return text


def _vs_all_text(rate: float) -> str:
    """" vs 38% of all filings those days" after the top-10 hit rate, or nothing when there is no base rate."""
    if not math.isfinite(rate):
        return ""
    return f" vs {rate:.0%} of all filings those days"


def _top10_diff_text(r: Report) -> str:
    """"; minus all, 90% CI ..., within-day p=..." after the top-10 line, or nothing when there are no qualifying
    days."""
    if r.top10_days == 0:
        return ""
    return (f"; minus all: {_diff_ci_text(r.hit_rate_top10_diff_ci_low, r.hit_rate_top10_diff_ci_high, '+.0%')}"
            f"{_p_text(r.day_shuffled_hit_rate_p, 'within-day p')}{_shuffles_text(r, r.day_shuffled_hit_rate_p)}")


def _base_text(rate: float | None, over: str) -> str:
    """", 56% of all did" after a hit rate, or nothing when there is no base rate to compare it with."""
    if rate is None or not math.isfinite(rate):
        return ""
    return f", {rate:.0%} of {over} did"


def _by_confidence_lines(by_confidence: dict[str, dict]) -> list[str]:
    """Each confidence split as two lines, below the median and at or above it."""
    if not by_confidence:
        return []
    lines = ["", "By Jev's confidence (split at the median)"]
    m = by_confidence.get("materiality")
    if m:
        for name, label in (("low", f"below {m['median']:.2f}"), ("high", f"{m['median']:.2f}+")):
            v = m[name]
            lines.append(f"  materiality {label}: Spearman {fmt_metric(v['spearman'], '.2f')}, "
                         f"top 10% vs bottom 50% {fmt_metric(v['gap_ratio'], '.2f', 'x')}  (n={v['n']})")
        lines.append(f"  materiality high minus low Spearman: "
                     f"{_diff_ci_text(m.get('spearman_diff_ci_low'), m.get('spearman_diff_ci_high'), '+.2f')}")
    d = by_confidence.get("direction")
    if d:
        for name, label in (("low", f"below {d['median']:.2f}"), ("high", f"{d['median']:.2f}+")):
            v = d[name]
            lines.append(f"  direction {label}: {fmt_metric(v['hit_rate'], '.0%')} of good and bad calls "
                         f"moved that way  (n={v['n']})")
        lines.append(f"  direction high minus low hit rate: "
                     f"{_diff_ci_text(d.get('hit_rate_diff_ci_low'), d.get('hit_rate_diff_ci_high'), '+.0%')}")
    return lines


def _diff_ci_text(low: float | None, high: float | None, spec: str, label: str = "90% CI") -> str:
    """"90% CI +0.12 to +0.40", flagged when it spans 0 so it reads as no evidence either way; n/a when missing
    (reports written before the interval, or no resample defined the difference). `label` replaces "90% CI" where
    a header gives a family-wise level instead."""
    if low is None or high is None or not (math.isfinite(low) and math.isfinite(high)):
        return f"{label} n/a"
    text = f"{label} {low:{spec}} to {high:{spec}}"
    return text + " (no clear difference)" if low <= 0 <= high else text


def _coverage_text(r: Report) -> str:
    parts = []
    if r.same_day_folded:
        parts.append(f"{r.same_day_folded:,} same-day filing{'s' if r.same_day_folded != 1 else ''}"
                     " folded into the company's most material one")
    if r.unpriced:
        parts.append(f"{r.unpriced:,} scored filing{'s' if r.unpriced != 1 else ''} not priced")
    if r.no_ticker:
        parts.append(f"{r.no_ticker:,} with no ticker")
    return f" ({', '.join(parts)})" if parts else ""


def _cap_text(r: Report) -> str:
    if not math.isfinite(r.abs_ar_cap):
        return "Means use uncapped |abnormal return|"
    return (f"Means cap |abnormal return| at the {WINSOR_PCT * 100:.0f}th percentile ({r.abs_ar_cap:.2%}); "
            f"{r.capped:,} filing{'s' if r.capped != 1 else ''} capped")


def _days_text(r: Report) -> str:
    """" over 240 days" after a day-clustered interval, or nothing for a report written before they were."""
    return f" over {r.ci_days:,} days" if r.ci_days else ""


def _ci_text(r: Report) -> str:
    if not (math.isfinite(r.gap_ci_low) and math.isfinite(r.gap_ci_high)):
        return "90% CI n/a"
    return f"90% CI {r.gap_ci_low:.2f}-{r.gap_ci_high:.2f}x{_days_text(r)}"


def _spearman_ci_text(r: Report) -> str:
    # "to" rather than a dash: either bound can be negative.
    if not (math.isfinite(r.spearman_ci_low) and math.isfinite(r.spearman_ci_high)):
        return "90% CI n/a"
    return f"90% CI {r.spearman_ci_low:.2f} to {r.spearman_ci_high:.2f}{_days_text(r)}"


def _cost_text(r: Report) -> str:
    if r.cost_unknown >= r.n:
        return "unknown"
    text = f"${r.cost_per_filing_usd:.6f}"
    if r.cost_unknown:
        text += f" (cost unknown for {r.cost_unknown:,} of {r.n:,})"
    return text
