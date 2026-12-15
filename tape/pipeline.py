"""One pass of the pipeline: discover new 8-Ks, fetch and clean them, score with Jev, route."""

from __future__ import annotations

import logging
import sqlite3
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from time import monotonic
from typing import NamedTuple

import httpx

from tape import db
from tape.config import Settings
from tape.edgar import (
    EDGAR_DAILY_INDEX_START,
    ET,
    DeadlineExceeded,
    Edgar,
    EdgarBlockedError,
    EmptyFilingError,
    FeedPage,
    FilingRef,
    IndexPageError,
)
from tape.edgar import is_outage as is_edgar_outage
from tape.holidays import is_federal_holiday
from tape.route import route
from tape.score import SystemOneClient, is_outage, score_many

log = logging.getLogger(__name__)

# How far back to look for filings stored without a ticker. Most 8-K filers without one never get
# one, so the window keeps each pass from rechecking the whole history.
TICKER_BACKFILL_DAYS = 7

# How long before a daily index's date a filing it lists can have been accepted: an 8-K accepted on
# Friday evening is in the next business day's index, which is Tuesday after a Monday holiday.
INDEX_LAG_DAYS = 4

# How many filings in a row can fail with an EDGAR outage error before ingest stops for this pass. Each one
# has already waited out Edgar.get's backoff, so going on would only stretch the pass past the next one.
# More than one so that a single filing EDGAR always answers with a 5xx can't hold back the filings behind it.
FETCH_OUTAGE_STOP_AFTER = 3
# The most time one ingest call may spend on fetches that failed as outages before it stops, counted across
# the whole call rather than in a row. A filing whose request trickles up to the deadline costs about two
# minutes even with its single retry, and a few of them, interleaved with filings that fetch, would
# otherwise stretch a pass well past the 5-minute schedule and make the next ones skip on the run lock.
# A slow EDGAR that still serves most filings never comes near this; healthy fetches don't count.
# Only scheduled passes use it: backfill() passes no budget to ingest().
FETCH_OUTAGE_BUDGET = 180.0

_monotonic = monotonic  # the outage budget's clock; tests replace it


@dataclass
class PassStats:
    discovered: int = 0
    fetched: int = 0
    fetch_errors: int = 0
    scored: int = 0
    routes: Counter = field(default_factory=Counter)
    cost_usd: float = 0.0
    # Scores Jev returned no token usage for: their cost is unknown and not in cost_usd.
    cost_unknown: int = 0
    # EDGAR blocked us mid-pass, so some discovered filings were left for a later pass.
    blocked: bool = False
    # The feed may have moved on past filings we never saw; see feed_gap().
    feed_gap: bool = False
    # Weekdays a backfill found no daily index for, federal holidays aside: filings it could not read.
    missing_days: int = 0
    # EDGAR failed to serve some filings and never showed it was up for the others (see _flag_outage),
    # so they were left for a later pass.
    outage: bool = False

    def summary(self) -> str:
        r = self.routes
        text = (
            f"discovered={self.discovered} fetched={self.fetched} errors={self.fetch_errors} "
            f"scored={self.scored} now={r['now']} digest={r['digest']} log={r['log']} cost=${self.cost_usd:.4f}"
        )
        if self.cost_unknown:
            text += f" cost_unknown={self.cost_unknown}"
        if self.missing_days:
            text += f" missing_days={self.missing_days}"
        if self.outage:
            text += " outage"
        if self.feed_gap:
            text += " gap"
        return text + " blocked" if self.blocked else text


@contextmanager
def recorded(conn: sqlite3.Connection, kind: str) -> Iterator[PassStats]:
    """Yield fresh PassStats and store them in the runs table when the block ends, including on failure."""
    stats = PassStats()
    run_id = db.start_run(conn, kind)
    error = None
    try:
        yield stats
    except BaseException as e:
        error = f"{type(e).__name__}: {e}"
        if isinstance(e, EdgarBlockedError):
            # A block raised outside ingest (a backfill's daily index) never reached stats.blocked.
            stats.blocked = True
        raise
    finally:
        try:
            db.finish_run(conn, run_id, discovered=stats.discovered, fetched=stats.fetched,
                          fetch_errors=stats.fetch_errors, scored=stats.scored, routes=stats.routes,
                          cost_usd=stats.cost_usd, blocked=stats.blocked, feed_gap=stats.feed_gap,
                          missing_days=stats.missing_days, outage=stats.outage, error=error)
        except Exception:
            # Bookkeeping must never mask the pass's own result or exception.
            log.exception("could not record run %s", run_id)


def ingest(conn: sqlite3.Connection, edgar: Edgar, refs: Iterable[FilingRef], settings: Settings,
           stats: PassStats, outage_budget: float | None = FETCH_OUTAGE_BUDGET,
           edgar_up: bool = False) -> Exception | None:
    """Fetch and store the new filings in `refs`.

    Returns the error that cut the pass short, if EDGAR blocked us, looks to be down, or has used up
    `outage_budget` seconds on failures (None for no limit); the filings not yet fetched are left for a
    later pass.

    `edgar_up` says the caller has just had a good answer from EDGAR (the feed, a daily index), so a
    document that trickled past the deadline in a call where nothing else fetched still counts against
    its filing; see _was_serving.
    """
    refs = list(refs)
    stats.discovered += len(refs)
    accessions = [r.accession_no for r in refs]
    # Filings EDGAR has failed to give us text for MAX_FETCH_ATTEMPTS times are skipped too: the feed keeps
    # them for hours, and refetching every pass only spends fair-access budget and floods the log.
    skip = db.known_accessions(conn, accessions) | {r["accession_no"] for r in db.fetch_given_up(conn, accessions)}
    outages_in_a_row = 0
    outage_seconds = 0.0
    # Filings that failed as outages, held until we know whether EDGAR was serving other filings. Once a
    # later fetch succeeds, EDGAR was evidently up, so the failure was about the filing's own documents (one
    # that always trickles past the deadline, say) and counts towards fetch_given_up like any other.
    # Otherwise such a filing is retried at full cost on every pass for as long as the feed lists it.
    unconfirmed: list[tuple[str, Exception]] = []
    served = False
    for ref in refs:
        if ref.accession_no in skip:
            continue
        started = _monotonic()
        try:
            filing = edgar.fetch(ref, settings.max_chars)
        except EdgarBlockedError as e:
            # The block covers the whole host, not this filing: every remaining fetch would fail the
            # same way, keep the block alive and use up the filings' attempts until fetch_given_up
            # dropped them for good. Stop here and leave them all for the next pass.
            stats.blocked = True
            log.warning("EDGAR is blocking requests; leaving the remaining filings for the next pass",
                        exc_info=True)
            _flag_outage(stats, unconfirmed)
            return e
        except Exception as e:
            stats.fetch_errors += 1
            if is_edgar_outage(e):
                # Possibly not this filing's fault, so it only counts towards fetch_given_up once another
                # filing fetches (see unconfirmed): a long enough outage would drop every filing on the feed.
                outages_in_a_row += 1
                log.warning("EDGAR failed to serve %s; leaving it for a later pass: %s", ref.accession_no, e)
                outage_seconds += _monotonic() - started
                unconfirmed.append((ref.accession_no, e))
                if outages_in_a_row >= FETCH_OUTAGE_STOP_AFTER:
                    log.warning("EDGAR looks to be down; leaving the remaining filings for a later pass")
                    _flag_outage(stats, unconfirmed)
                    return e
                if outage_budget is not None and outage_seconds >= outage_budget:
                    log.warning("spent %.0fs on EDGAR failures this pass; leaving the remaining filings for "
                                "a later pass", outage_seconds)
                    _flag_outage(stats, unconfirmed)
                    return e
                continue
            outages_in_a_row = 0
            with db.transaction(conn):
                attempts = db.record_fetch_failure(conn, ref.accession_no, f"{type(e).__name__}: {e}")
            if isinstance(e, (EmptyFilingError, IndexPageError)):
                log.warning("skipped: %s", e)
            else:
                log.exception("fetch failed for %s", ref.accession_no)
            if attempts >= db.MAX_FETCH_ATTEMPTS:
                log.warning("giving up on fetching %s after %d failed attempts", ref.accession_no, attempts)
            continue
        outages_in_a_row = 0
        with db.transaction(conn):
            db.upsert_filing(conn, filing)
            db.clear_fetch_failure(conn, ref.accession_no)
        stats.fetched += 1
        served = True
        _charge_unconfirmed(conn, unconfirmed)
    if served:
        # The pass ran to the end with EDGAR serving filings, so failures after the last good fetch were
        # not the start of an outage either. A pass cut short above leaves them uncounted, as #135 needs.
        _charge_unconfirmed(conn, unconfirmed)
    elif edgar_up:
        # Nothing else fetched (outside market hours the feed's other filings are mostly stored already),
        # but the caller's own request just got through. A filing whose documents were still arriving at
        # the deadline was being served, slowly; left uncharged it would be retried at two deadline-length
        # requests a pass, and flag each pass as an outage, for as long as the feed lists it.
        _charge_unconfirmed(conn, unconfirmed, _was_serving)
    _flag_outage(stats, unconfirmed)
    return None


def _flag_outage(stats: PassStats, unconfirmed: list[tuple[str, Exception]]) -> None:
    """Mark the pass as an EDGAR outage if any outage failure is still held when ingest returns.

    Held failures that were charged to their filings were the filings' own problems (EDGAR served others
    in the same call), so they leave `stats.outage` alone: one slow exhibit on the feed would otherwise
    mark every pass that lists it as an outage. Never cleared here, since backfill shares stats across
    several ingest calls.
    """
    if unconfirmed:
        stats.outage = True


def _was_serving(e: Exception) -> bool:
    """Whether an outage failure still shows EDGAR answering: a document cut off at REQUEST_DEADLINE was
    arriving, just too slowly. A 5xx, a connect error or a read that never started could be the host going
    down after the caller's last good request, so those stay held.
    """
    return isinstance(e, DeadlineExceeded)


def _charge_unconfirmed(conn: sqlite3.Connection, unconfirmed: list[tuple[str, Exception]],
                        which: Callable[[Exception], bool] | None = None) -> None:
    """Count the outage failures in `unconfirmed` (those `which` accepts, if given) against their filings,
    now that EDGAR was shown to be up. Charged failures are removed from `unconfirmed`; the rest stay held.
    """
    held = [(a, e) for a, e in unconfirmed if which is not None and not which(e)]
    for accession_no, e in unconfirmed:
        if which is not None and not which(e):
            continue
        with db.transaction(conn):
            attempts = db.record_fetch_failure(conn, accession_no, f"{type(e).__name__}: {e}")
        if attempts >= db.MAX_FETCH_ATTEMPTS:
            log.warning("giving up on fetching %s after %d failed attempts; EDGAR served other filings each time",
                        accession_no, attempts)
        else:
            # Correct the "EDGAR failed to serve" line logged when it failed: the problem is this filing's.
            log.warning("fetch failed for %s (attempt %d of %d), though EDGAR served other filings: %s",
                        accession_no, attempts, db.MAX_FETCH_ATTEMPTS, e)
    unconfirmed[:] = held


def feed_gap(conn: sqlite3.Connection, page: FeedPage) -> bool:
    """Whether filings may have scrolled off the feed since the last pass.

    The feed is newest first, so one entry we already hold means everything newer is on the page. A
    full page with none of them means the older entries were cut off somewhere after the last filing
    we saw. An empty store is just a first pass.
    """
    if not page.full or not page.refs:
        return False
    if db.known_accessions(conn, [r.accession_no for r in page.refs]):
        return False
    return db.has_filings(conn)


def score_and_route(conn: sqlite3.Connection, jev: SystemOneClient, settings: Settings, stats: PassStats) -> None:
    rows = db.unscored(conn)
    if not rows:
        return

    outages: list[Exception] = []
    unsent = 0

    def stopped(count: int) -> None:
        nonlocal unsent
        unsent = count

    def failed(row, exc: Exception) -> None:
        outage = is_outage(exc)
        with db.transaction(conn):
            attempts = db.record_score_failure(conn, row["accession_no"], f"{type(exc).__name__}: {exc}",
                                               count=not outage)
        if outage:
            outages.append(exc)
        elif attempts >= db.MAX_SCORE_ATTEMPTS:
            log.warning("giving up on %s after %d failed scoring attempts", row["accession_no"], attempts)

    for s in score_many(jev, rows, settings.jev_model, settings.jev_input_price_per_m, on_failure=failed,
                        on_stop=stopped):
        with db.transaction(conn):
            db.upsert_score(conn, s)
            db.clear_score_failure(conn, s.accession_no)
            r = route(s, settings.thresholds)
            db.set_route(conn, s.accession_no, r)
        stats.scored += 1
        stats.routes[r] += 1
        if s.cost_usd is None:
            stats.cost_unknown += 1
        else:
            stats.cost_usd += s.cost_usd
    if stats.cost_unknown:
        # runs.cost_usd only holds the known part, so say it undercounts where someone will see it.
        log.warning("Jev returned no token usage for %d score(s); their cost is not in the run's total",
                    stats.cost_unknown)
    if outages:
        log.warning("Jev is unavailable; left %d filing(s) for a later pass, %d of them not sent (last error: %s)",
                    len(outages) + unsent, unsent, outages[-1])


def fill_missing_tickers(conn: sqlite3.Connection, edgar: Edgar, now: datetime | None = None,
                         days: int | None = None) -> int:
    """Give recent filings stored without a ticker one, now that the ticker map may be available.

    A filing is never refetched once stored, so one fetched while the ticker map couldn't be
    downloaded would otherwise keep a NULL ticker and drop out of pricing and the digest's labels.
    """
    window = timedelta(days=TICKER_BACKFILL_DAYS if days is None else days)
    since = ((now or datetime.now(UTC)) - window).isoformat()
    filled = 0
    with db.transaction(conn):
        for row in db.missing_tickers(conn, since):
            ticker = edgar.ticker_for(row["cik"])
            if ticker:
                db.set_ticker(conn, row["accession_no"], ticker)
                filled += 1
    if filled:
        log.info("filled in tickers for %d filings", filled)
    return filled


def run_pass(conn: sqlite3.Connection, edgar: Edgar, jev: SystemOneClient, settings: Settings) -> PassStats:
    with recorded(conn, "pass") as stats:
        feed_error: httpx.HTTPError | None = None
        stopped: Exception | None = None
        try:
            page = edgar.latest_8k()
        except EdgarBlockedError:
            # Scoring doesn't touch EDGAR, so filings stored on an earlier pass (say, after a Jev
            # timeout) still get scored and routed instead of waiting out the block.
            stats.blocked = True
            log.warning("EDGAR is blocking requests; skipping the feed this pass", exc_info=True)
        except httpx.HTTPError as e:
            # The same goes for a timeout or a 5xx, except that the pass still ends as a failure below.
            feed_error = e
        else:
            if feed_gap(conn, page):
                stats.feed_gap = True
                log.warning("none of the %d filings on a full feed are stored; older filings may have been "
                            "missed until the next tape backfill", len(page.refs))
            # The feed just came back from EDGAR, so a lone filing that trickles past the deadline is charged.
            stopped = ingest(conn, edgar, page.refs, settings, stats, edgar_up=True)
        if not stats.blocked and feed_error is None and stopped is None:
            # The ticker map is another EDGAR download; asking for it now would only prolong the block
            # or wait out the same retries the feed just did.
            fill_missing_tickers(conn, edgar)
        score_and_route(conn, jev, settings, stats)
        if feed_error is not None:
            raise feed_error
    return stats


def today_et(now: datetime | None = None) -> date:
    """Today on EDGAR's calendar. Daily indexes are keyed by Eastern-time business days, and the
    host clock (UTC on Agent37) is a day ahead of New York every evening from 8pm ET."""
    return (now or datetime.now(UTC)).astimezone(ET).date()


def backfill(conn: sqlite3.Connection, edgar: Edgar, jev: SystemOneClient, settings: Settings,
             days: int, end: date | None = None) -> PassStats:
    end = end or today_et()
    with recorded(conn, "backfill") as stats:
        # Days before EDGAR's first daily index would each cost a request and read as a missing day,
        # burying any real gap in the range that matters.
        skipped = max(0, (EDGAR_DAILY_INDEX_START - (end - timedelta(days=days))).days)
        if skipped:
            log.warning("backfill window starts before EDGAR's first daily index (%s); skipping %d earlier days",
                        EDGAR_DAILY_INDEX_START, skipped)
        index_failures = 0
        for offset in range(days - skipped, 0, -1):
            day = end - timedelta(days=offset)
            if day.weekday() >= 5:
                continue
            try:
                refs = edgar.daily_8k(day)
            except EdgarBlockedError:
                raise
            except httpx.HTTPError as e:
                # Edgar.get has already retried. One bad index file must not leave every later day unread (the
                # window runs oldest first, so a rerun would stop at the same file); several in a row is EDGAR
                # being down, and walking on would only fail the rest of the window the same way.
                stats.missing_days += 1
                index_failures += 1
                if index_failures >= FETCH_OUTAGE_STOP_AFTER:
                    stats.outage = True
                    raise
                log.warning("daily index for %s failed (%s); its filings were not read", day, e)
                continue
            index_failures = 0
            if refs is None and is_federal_holiday(day):
                # EDGAR is closed. Still asked, so an index EDGAR did publish on a holiday is read.
                log.info("no daily index for %s, a federal holiday", day)
            elif refs is None:
                # Weekends and holidays never get here, so this index is late or refused, or EDGAR closed
                # without notice. Counted, so a real hole in the backfill doesn't pass unnoticed.
                stats.missing_days += 1
                log.warning("no daily index for %s; its filings were not read", day)
            # No outage budget: it keeps a scheduled pass inside its 5-minute interval, and a once-a-day
            # backfill has no such limit. Stopping on a day's few slow documents would leave every later
            # day unread; FETCH_OUTAGE_STOP_AFTER still ends the backfill when EDGAR is really down.
            # A daily index read is EDGAR answering, the same evidence the feed gives a scheduled pass.
            stopped = ingest(conn, edgar, refs or [], settings, stats, outage_budget=None,
                             edgar_up=refs is not None)
            # Score as we go so a long backfill can be interrupted without losing work.
            score_and_route(conn, jev, settings, stats)
            log.info("%s %s", day, stats.summary())
            if stopped:
                # Moving on to the next day would only extend a block or wait out the same outage, and
                # finishing quietly would report a backfill that skipped filings as a success.
                raise stopped
        # Known filings are skipped above, so this is the only way a rerun repairs a stretch fetched while
        # the ticker map was down. The pass's own fill only looks back TICKER_BACKFILL_DAYS. A block returns
        # before this: the map is another EDGAR download.
        fill_missing_tickers(conn, edgar, now=datetime.combine(end, time.min, ET), days=days + INDEX_LAG_DAYS)
    return stats


@dataclass
class RerouteReport:
    """What re-applying thresholds did, or would do: the route every scored filing ends up on, and the
    filings whose route changed. A move from None is a scored filing that had no route yet.
    """

    totals: Counter = field(default_factory=Counter)
    moves: Counter = field(default_factory=Counter)

    @property
    def changed(self) -> int:
        return sum(self.moves.values())


class _Routing(NamedTuple):
    materiality: float
    surprise: float
    boilerplate: float
    event: str | None


def rescore_routes(conn: sqlite3.Connection, settings: Settings, *, dry_run: bool = False) -> RerouteReport:
    """Re-apply thresholds to stored scores (after tuning) without calling Jev again. With dry_run the
    report is computed against the stored routes and nothing is written, so a cutoff can be previewed.
    """
    report = RerouteReport()
    # Only what route() reads: raw_json holds Jev's whole response for every score, and a reroute over a
    # backfilled store would otherwise load all of it to look at four numbers.
    rows = conn.execute(
        """
        SELECT s.accession_no, s.materiality, s.surprise, s.boilerplate, s.event, b.route AS old_route
        FROM scores s LEFT JOIN briefs b USING (accession_no)
        """
    ).fetchall()
    for row in rows:
        s = _Routing(row["materiality"], row["surprise"], row["boilerplate"], row["event"])
        r = route(s, settings.thresholds)
        report.totals[r] += 1
        if r != row["old_route"]:
            report.moves[(row["old_route"], r)] += 1
            if not dry_run:
                db.set_route(conn, row["accession_no"], r)
    if not dry_run:
        conn.commit()
    return report


@dataclass
class RefetchReport:
    """What `refetch_cut` did with the deadline-cut filings it was given."""

    full: int = 0  # fetched past the cut, stored, and left for the next pass to score
    unchanged: int = 0  # fetched past the cut with the same text, so the flag is cleared and the score stands
    cut_again: int = 0  # cut off at the deadline again, so the stored text and score stand
    failed: int = 0  # the fetch failed; nothing changed
    left: int = 0  # not tried, because EDGAR looked to be down


def refetch_cut(conn: sqlite3.Connection, edgar: Edgar, settings: Settings,
                rows: Iterable[sqlite3.Row]) -> RefetchReport:
    """Fetch again the filings in `rows` (from db.cut_at_deadline_since), stored from a document cut off at
    the download deadline. One that comes back whole replaces the stored text and loses its score and route,
    so the next pass scores it from the whole document; one that comes back whole with the same text only
    loses its cut flag; anything else leaves the stored filing as it was.

    Fetch failures don't count towards fetch_given_up: the filing is already stored. An EDGAR block is
    raised, and FETCH_OUTAGE_STOP_AFTER outage failures in a row leave the rest for another try.
    """
    rows = list(rows)
    report = RefetchReport()
    outages_in_a_row = 0
    for i, row in enumerate(rows):
        ref = FilingRef(row["accession_no"], row["cik"], row["company"], row["form"], row["url"])
        try:
            filing = edgar.fetch(ref, settings.max_chars)
        except EdgarBlockedError:
            raise
        except Exception as e:
            report.failed += 1
            log.warning("could not fetch %s again: %s", ref.accession_no, e)
            outages_in_a_row = outages_in_a_row + 1 if is_edgar_outage(e) else 0
            if outages_in_a_row >= FETCH_OUTAGE_STOP_AFTER:
                report.left = len(rows) - i - 1
                log.warning("EDGAR looks to be down; leaving %d filing(s) for another try", report.left)
                break
            continue
        outages_in_a_row = 0
        with db.transaction(conn):
            result = db.replace_cut_text(conn, filing)
        if result == "full":
            report.full += 1
            log.info("fetched %s in full; it will be scored again", ref.accession_no)
        elif result == "unchanged":
            report.unchanged += 1
            log.info("fetched %s in full with the same text; its score stands", ref.accession_no)
        else:
            report.cut_again += 1
    return report
