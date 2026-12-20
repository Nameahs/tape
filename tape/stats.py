"""Per-day activity summary for a quick look from a terminal."""

from __future__ import annotations

import sqlite3
from dataclasses import dataclass, field
from datetime import UTC, date, datetime, time, timedelta
from zoneinfo import ZoneInfo

from tape import db

ET = ZoneInfo("America/New_York")
ROUTES = ("now", "digest", "log")

# The window's filings with their score and route, bucketed by day in collect(). filings is the largest table, so
# the WHERE clause must keep the exact julianday(f.accepted_at) expression for SQLite to seek on
# idx_filings_accepted_jd rather than scan it; tests check the plan.
FILINGS_SQL = """
SELECT f.accepted_at, f.truncated, f.cut_at_deadline, s.accession_no IS NOT NULL AS scored, s.cost_usd, b.route
FROM filings f LEFT JOIN scores s USING (accession_no) LEFT JOIN briefs b USING (accession_no)
WHERE julianday(f.accepted_at) >= julianday(?) AND julianday(f.accepted_at) < julianday(?)
"""

# Window spend. The WHERE clause must keep the exact julianday(scored_at) expression so SQLite can seek on
# idx_scores_scored_jd; tests check the plan.
SPEND_SQL = """
SELECT COUNT(*) AS n, COALESCE(SUM(cost_usd), 0) AS cost, COALESCE(SUM(cost_usd IS NULL), 0) AS unknown
FROM scores
WHERE julianday(scored_at) >= julianday(?) AND julianday(scored_at) < julianday(?)
"""

# The runs queries below must keep the exact julianday(started_at) expression so SQLite can use
# idx_runs_started_jd; tests check the plans.
RUNS_SQL = """
SELECT COUNT(*) AS n, COALESCE(SUM(blocked), 0) AS blocked, COALESCE(SUM(feed_gap), 0) AS feed_gaps,
    COALESCE(SUM(missing_days), 0) AS missing_days, COALESCE(SUM(outage), 0) AS outages,
    COALESCE(SUM(error IS NOT NULL AND NOT blocked), 0) AS failed,
    COALESCE(SUM(finished_at IS NULL AND julianday(started_at) < julianday(?)), 0) AS unfinished
FROM runs
WHERE julianday(started_at) >= julianday(?) AND julianday(started_at) < julianday(?)
"""

# The newest error among the window's failed runs, for a hint at what keeps breaking. Same filter as `failed`.
LAST_ERROR_SQL = """
SELECT error FROM runs
WHERE julianday(started_at) >= julianday(?) AND julianday(started_at) < julianday(?)
    AND error IS NOT NULL AND NOT blocked
ORDER BY julianday(started_at) DESC LIMIT 1
"""

ERROR_PREVIEW_CHARS = 120

# A run with no finished_at that started longer ago than this was killed or crashed rather than still going.
UNFINISHED_GRACE = timedelta(hours=1)

# The newest run of any kind, for collect(run_in_progress=True): the pipeline lock lets only one run go at a time, so
# while it is held the newest run is the live one. Same index walk as LAST_PASS_SQL.
NEWEST_RUN_SQL = """
SELECT started_at, finished_at FROM runs ORDER BY julianday(started_at) DESC LIMIT 1
"""

# Most recent scheduled pass, inside the window or not: a schedule that stopped firing shows up as a stale
# time here even while older runs still fill the window. Backfills are run by hand, so they don't count.
# SQLite walks idx_runs_started_jd newest first and stops at the first pass, so the occasional backfill row
# costs one extra step rather than a sort of the whole table.
LAST_PASS_SQL = """
SELECT started_at FROM runs WHERE kind = 'pass' ORDER BY julianday(started_at) DESC LIMIT 1
"""

# Passes run every few minutes on weekdays and the nightly dashboard build follows the last one by about an hour,
# so more than this much scheduled time without a pass means the schedule stopped (or it's a holiday). Shared by
# `tape stats` and the dashboard through pass_is_stale so both call the same pass stale.
STALE_AFTER = timedelta(hours=2)

# When the scheduled pass fires (deploy/agent37.md): every few minutes from 7:00 am to 8:00 pm ET, Monday to Friday.
PASS_HOURS = (time(7, 0), time(20, 0))
PASS_DAYS = range(5)


def scheduled_time_between(start: datetime, end: datetime, *, limit: timedelta | None = None) -> timedelta:
    """How much of [start, end] falls inside the pass schedule. With `limit`, stops counting once the total
    passes it, so a pass from months ago costs a few days of arithmetic rather than one step per day."""
    total = timedelta()
    day = start.astimezone(ET).date()
    last_day = end.astimezone(ET).date()
    while day <= last_day:
        if day.weekday() in PASS_DAYS:
            open_at = datetime.combine(day, PASS_HOURS[0], tzinfo=ET)
            close_at = datetime.combine(day, PASS_HOURS[1], tzinfo=ET)
            overlap = min(end, close_at) - max(start, open_at)
            if overlap > timedelta():
                total += overlap
            if limit is not None and total > limit:
                break
        day += timedelta(days=1)
    return total


def pass_is_stale(last_pass_at: datetime, now: datetime) -> bool:
    """Whether the schedule should have run a pass more than STALE_AFTER ago and none has run since. Only time
    inside the schedule counts, so Friday's last pass isn't stale on Saturday or before 9 am Monday; a holiday
    still reads as stale, since the schedule doesn't know about them."""
    return scheduled_time_between(last_pass_at, now, limit=STALE_AFTER) > STALE_AFTER


@dataclass
class DayStats:
    day: date
    filings: int = 0
    scored: int = 0
    routes: dict[str, int] = field(default_factory=lambda: dict.fromkeys(ROUTES, 0))
    cost_usd: float = 0.0


@dataclass
class Stats:
    days: list[DayStats]
    spend_usd: float  # Jev cost of every score made in the window, whatever day the filing is from
    calls: int
    # Of those calls, how many Jev returned no token usage for; their cost is unknown and not in spend_usd.
    cost_unknown: int = 0
    # Filings scoring gave up on (any day, not just the window): they need a look, and stay unscored
    # until `tape retry --score` clears them.
    given_up: int = 0
    # Filings ingest stopped fetching (no text, or EDGAR kept erroring); never stored, so not in `days`.
    fetch_given_up: int = 0
    # Pipeline runs started in the window, and how many of them EDGAR's rate limit cut short.
    runs: int = 0
    blocked_runs: int = 0
    # Of those, how many found the feed had moved on past filings they never saw.
    feed_gap_runs: int = 0
    # Weekdays those runs found no daily index for, federal holidays aside, summed per run: overlapping backfills
    # count a day twice.
    missing_index_days: int = 0
    # Of those, how many EDGAR failed to serve filings to; a later pass or backfill fetches them.
    outage_runs: int = 0
    # Of those, how many raised (a bad Jev key, a schema problem, a bug), and the newest such error. A run
    # EDGAR blocked also records its exception, but blocked_runs already reports it, so it isn't counted here.
    failed_runs: int = 0
    last_error: str | None = None
    # Runs that never recorded a finish (the process was killed or died) and started over UNFINISHED_GRACE ago.
    unfinished_runs: int = 0
    # When the most recent pass started (any day, not just the window); None if no pass ever ran.
    last_pass_at: datetime | None = None
    # When the stats were collected, to judge whether last_pass_at is stale; None skips the check.
    now: datetime | None = None
    # Routed filings no digest has reported: those the default digest window still covers, and those it
    # has aged past, which the scheduled digest will never report. Counted only when collect() is given
    # the window, and like given_up, across all days rather than the stats window.
    digest_window_hours: int | None = None
    undigested: int = 0
    undigested_expired: int = 0
    # Of the undigested, those a reader claimed (tape digest --json) over the claim window ago and never marked:
    # the agent sent or dropped them but its --mark didn't land, so each digest lists them again. Counted only
    # when collect() is given the claim window.
    unmarked_claims: int = 0
    # Filings routed 'now' that `tape pending --claim` handed out over the brief claim window ago and that still
    # have no brief saved: the turn died, or its `tape brief` failed after the send. Counted only when collect()
    # is given the brief claim window.
    unsaved_brief_claims: int = 0
    # Filings in the window whose text came from a body or exhibit cut off at the download deadline or the size
    # cap, so their scores may have missed what came after the cut.
    truncated: int = 0
    # Of those, the ones cut at the deadline: a slow EDGAR, which `tape retry --truncated` can fetch again. The
    # rest hit the size cap and come out the same on every fetch. Filings flagged before migration 15 recorded
    # no kind (cut_at_deadline = 0), so they count as size cuts.
    cut_at_deadline: int = 0


def collect(conn: sqlite3.Connection, days: int = 7, today: date | None = None, *,
            digest_window_hours: int | None = None, now: datetime | None = None,
            run_in_progress: bool = False, digest_claim_minutes: int | None = None,
            brief_claim_minutes: int | None = None) -> Stats:
    """Filings, scores and routes for the last `days` days (today included), bucketed by EDGAR's
    acceptance date in Eastern time so a filing lands on the day the market saw it.

    Backfills score old filings, so spend per filing day understates what was paid this week; the
    window total is taken from scored_at instead.

    `now` (default: the current time) decides which unfinished runs are old enough to count as crashed.
    `run_in_progress` says a run holds the pipeline lock (lock.is_locked), so the newest run is alive however
    long it has been going, as a multi-week backfill often is, and isn't counted as crashed.

    With `digest_window_hours`, also counts routed filings no digest has reported, split at that many
    hours before `now` (the digest's lookback), so a delivery outage that outlasts it doesn't drop
    filings silently. Backfilled history, scored after it had already left that window, is not counted as
    dropped (see db.undigested_counts).

    With `digest_claim_minutes`, also counts filings whose digest claim is older than that and still unmarked
    (db.stale_digest_claims), so a digest task that never runs --mark doesn't read as an ordinary backlog.
    `brief_claim_minutes` does the same for `tape pending --claim` claims with no brief saved
    (db.stale_brief_claims).
    """
    if days < 1:
        raise ValueError("days must be at least 1")
    today = today or datetime.now(ET).date()
    first = today - timedelta(days=days - 1)
    start_utc = datetime.combine(first, time(), ET).astimezone(UTC)
    end_utc = datetime.combine(today + timedelta(days=1), time(), ET).astimezone(UTC)

    buckets = {first + timedelta(days=i): DayStats(first + timedelta(days=i)) for i in range(days)}
    truncated = cut_at_deadline = 0
    rows = conn.execute(FILINGS_SQL, (start_utc.isoformat(), end_utc.isoformat()))
    for r in rows:
        d = buckets.get(datetime.fromisoformat(r["accepted_at"]).astimezone(ET).date())
        if d is None:
            continue
        d.filings += 1
        truncated += r["truncated"]
        cut_at_deadline += r["truncated"] and r["cut_at_deadline"]
        d.scored += r["scored"]
        d.cost_usd += r["cost_usd"] or 0.0
        if r["route"] in d.routes:
            d.routes[r["route"]] += 1

    window = (start_utc.isoformat(), end_utc.isoformat())
    spend = conn.execute(SPEND_SQL, window).fetchone()
    now = now or datetime.now(UTC)
    runs = conn.execute(RUNS_SQL, ((now - UNFINISHED_GRACE).isoformat(), *window)).fetchone()
    unfinished = int(runs["unfinished"])
    if run_in_progress and unfinished:
        unfinished -= _live_run_counted(conn.execute(NEWEST_RUN_SQL).fetchone(), start_utc, end_utc, now)
    last_pass = conn.execute(LAST_PASS_SQL).fetchone()
    last_error = conn.execute(LAST_ERROR_SQL, window).fetchone() if runs["failed"] else None
    undigested = expired = 0
    if digest_window_hours is not None:
        cutoff = now - timedelta(hours=digest_window_hours)
        undigested, expired = db.undigested_counts(conn, cutoff.isoformat(), digest_window_hours)
    unmarked_claims = 0
    if digest_claim_minutes is not None:
        unmarked_claims = db.stale_digest_claims(conn, (now - timedelta(minutes=digest_claim_minutes)).isoformat())
    unsaved_brief_claims = 0
    if brief_claim_minutes is not None:
        unsaved_brief_claims = db.stale_brief_claims(conn, (now - timedelta(minutes=brief_claim_minutes)).isoformat())
    return Stats(days=[buckets[k] for k in sorted(buckets)], spend_usd=float(spend["cost"]), calls=int(spend["n"]),
                 cost_unknown=int(spend["unknown"]),
                 given_up=len(db.given_up(conn)), fetch_given_up=len(db.fetch_given_up(conn)),
                 runs=int(runs["n"]), blocked_runs=int(runs["blocked"]), feed_gap_runs=int(runs["feed_gaps"]),
                 missing_index_days=int(runs["missing_days"]), outage_runs=int(runs["outages"]),
                 unfinished_runs=unfinished, failed_runs=int(runs["failed"]),
                 last_error=last_error["error"] if last_error else None,
                 last_pass_at=datetime.fromisoformat(last_pass["started_at"]) if last_pass else None, now=now,
                 digest_window_hours=digest_window_hours, undigested=undigested, undigested_expired=expired,
                 unmarked_claims=unmarked_claims, unsaved_brief_claims=unsaved_brief_claims,
                 truncated=truncated, cut_at_deadline=cut_at_deadline)


def _live_run_counted(newest, start_utc: datetime, end_utc: datetime, now: datetime) -> int:
    """1 if the newest run, known to be alive, is among the ones RUNS_SQL counted as unfinished, else 0."""
    if newest is None or newest["finished_at"] is not None:
        return 0
    started = datetime.fromisoformat(newest["started_at"])
    return int(start_utc <= started < end_utc and started < now - UNFINISHED_GRACE)


def format_stats(s: Stats) -> str:
    header = f"{'day':<10}  {'filings':>7}  {'scored':>6}  {'now':>4}  {'digest':>6}  {'log':>5}  {'cost':>8}"
    lines = [header]
    for d in s.days:
        lines.append(
            f"{d.day.isoformat():<10}  {d.filings:>7,}  {d.scored:>6,}  {d.routes['now']:>4,}  "
            f"{d.routes['digest']:>6,}  {d.routes['log']:>5,}  {f'${d.cost_usd:.2f}':>8}"
        )
    total_filings = sum(d.filings for d in s.days)
    total_scored = sum(d.scored for d in s.days)
    totals = {r: sum(d.routes[r] for d in s.days) for r in ROUTES}
    # Cost stays blank: per-filing-day cost misses backfill spend, and the window spend line below is the true total.
    lines.append(
        f"{'total':<10}  {total_filings:>7,}  {total_scored:>6,}  {totals['now']:>4,}  "
        f"{totals['digest']:>6,}  {totals['log']:>5,}"
    )
    spend = f"Jev spend in window: ${s.spend_usd:.2f} over {s.calls:,} calls"
    if s.cost_unknown:
        spend += f" (cost unknown for {s.cost_unknown:,} score(s))"
    lines.append(spend)
    lines.append(_last_pass_line(s))
    if not s.runs:
        lines.append("No pipeline runs in window (is the scheduled job still running?)")
    if s.failed_runs:
        lines.append(f"{s.failed_runs:,} of {s.runs:,} runs in window failed (last error: {_preview(s.last_error)})")
    if s.unfinished_runs:
        lines.append(f"{s.unfinished_runs:,} run(s) in window never finished (process killed or crashed)")
    if s.blocked_runs:
        lines.append(f"EDGAR rate-limited {s.blocked_runs:,} of {s.runs:,} runs in window")
    if s.outage_runs:
        lines.append(f"EDGAR failed to serve filings to {s.outage_runs:,} of {s.runs:,} runs in window")
    if s.feed_gap_runs:
        lines.append(
            f"Feed may have dropped filings before {s.feed_gap_runs:,} of {s.runs:,} runs in window "
            "(tape backfill --days N picks them up)"
        )
    if s.missing_index_days:
        lines.append(
            f"Backfills found no daily index {s.missing_index_days:,} time(s) in window; each backfill covering "
            "a day counts it; federal holidays don't count (tape backfill --days N retries them)"
        )
    if s.given_up:
        lines.append(
            f"Gave up scoring {s.given_up:,} filing(s) after {db.MAX_SCORE_ATTEMPTS} failed attempts "
            "(tape retry lists them; tape retry --score retries them)"
        )
    if s.fetch_given_up:
        lines.append(
            f"Gave up fetching {s.fetch_given_up:,} filing(s) after {db.MAX_FETCH_ATTEMPTS} failed attempts "
            "(tape retry lists them; tape retry --fetch retries them)"
        )
    if s.cut_at_deadline:
        lines.append(
            f"{s.cut_at_deadline:,} filing(s) in window have text cut off at the download deadline because EDGAR "
            "was slow (tape retry lists them; tape retry --truncated fetches them again)"
        )
    if size_cuts := s.truncated - s.cut_at_deadline:
        lines.append(f"{size_cuts:,} filing(s) in window have text from a document over the size cap")
    if s.undigested or s.undigested_expired:
        line = f"{s.undigested + s.undigested_expired:,} routed filing(s) not yet in a digest"
        if s.undigested_expired:
            line += (f"; {s.undigested_expired:,} older than the {s.digest_window_hours}h digest window will not "
                     "be reported (tape digest --hours N catches up)")
        lines.append(line)
    if s.unmarked_claims:
        lines.append(
            f"{s.unmarked_claims:,} filing(s) handed to the agent's digest but never marked; check that the digest "
            "task runs tape digest --mark"
        )
    if s.unsaved_brief_claims:
        lines.append(
            f"{s.unsaved_brief_claims:,} filing(s) handed to the agent to brief but no brief saved; check that each "
            "brief sent is saved with tape brief"
        )
    return "\n".join(lines)


def _last_pass_line(s: Stats) -> str:
    """When the last pass started, with its age and a hint once it is stale (pass_is_stale): a schedule that
    stopped mid-week still has runs in the window, so the no-runs line alone can miss it for days."""
    if s.last_pass_at is None:
        return "Last pass started never"
    line = f"Last pass started {s.last_pass_at.astimezone(ET):%Y-%m-%d %H:%M} ET"
    if s.now is None or not pass_is_stale(s.last_pass_at, s.now):
        return line
    return (f"{line}, {describe_age(s.now - s.last_pass_at)} ago; if that isn't a weekend or holiday, check that "
            "the scheduled job is still running")


def describe_age(age: timedelta) -> str:
    """How long ago something happened, in whole hours up to two days and in days after that."""
    hours = age.total_seconds() / 3600
    return f"{hours:.0f} hours" if hours < 48 else f"{hours / 24:.0f} days"


def _preview(error: str | None) -> str:
    """The first line of a stored error, cut short enough to keep the report one line per item."""
    lines = (error or "").strip().splitlines()
    first = lines[0] if lines else "none recorded"
    return first if len(first) <= ERROR_PREVIEW_CHARS else first[:ERROR_PREVIEW_CHARS - 3] + "..."
