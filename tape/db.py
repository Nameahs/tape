"""SQLite store. Every table is keyed on the EDGAR accession number so each stage is safe to rerun."""

from __future__ import annotations

import logging
import sqlite3
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Literal

SCHEMA = """
CREATE TABLE IF NOT EXISTS filings (
    accession_no TEXT PRIMARY KEY,
    cik          TEXT NOT NULL,
    ticker       TEXT,
    company      TEXT NOT NULL,
    form         TEXT NOT NULL,
    items        TEXT NOT NULL DEFAULT '',   -- comma separated, e.g. "2.02,9.01"
    accepted_at  TEXT NOT NULL,              -- ISO 8601 with UTC offset, as EDGAR reports it (ET)
    url          TEXT NOT NULL,
    clean_text   TEXT,
    ingested_at  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);

CREATE TABLE IF NOT EXISTS scores (
    accession_no TEXT PRIMARY KEY REFERENCES filings(accession_no),
    model        TEXT NOT NULL,
    materiality  REAL NOT NULL,              -- 1 to 5
    event        TEXT NOT NULL,
    direction    TEXT NOT NULL,
    surprise     REAL NOT NULL,
    boilerplate  REAL NOT NULL,
    raw_json     TEXT NOT NULL,
    input_tokens INTEGER,
    cost_usd     REAL,
    latency_ms   REAL,
    scored_at    TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%SZ', 'now'))
);

CREATE TABLE IF NOT EXISTS briefs (
    accession_no TEXT PRIMARY KEY REFERENCES filings(accession_no),
    route        TEXT NOT NULL CHECK (route IN ('now', 'digest', 'log')),
    brief_text   TEXT,
    sent_at      TEXT
);

CREATE TABLE IF NOT EXISTS outcomes (
    accession_no        TEXT PRIMARY KEY REFERENCES filings(accession_no),
    event_day           TEXT NOT NULL,
    stock_return        REAL NOT NULL,
    market_return       REAL NOT NULL,
    abnormal_return     REAL NOT NULL,
    abs_abnormal_return REAL NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_filings_accepted ON filings(accepted_at);
CREATE INDEX IF NOT EXISTS idx_briefs_route ON briefs(route, sent_at);
"""

# Schema changes after the first release. SCHEMA above is version 0 and is never edited; each entry here
# moves an existing database one version forward. PRAGMA user_version records how far a file has got, so
# a workspace that predates a change picks it up the next time any command connects.
MIGRATIONS: list[str] = [
    # 1: Jev's confidence per answer, and the materiality level probabilities as a JSON list (levels 1..5),
    # so uncertain scores can be reviewed or routed differently without re-parsing raw_json.
    """
    ALTER TABLE scores ADD COLUMN materiality_confidence REAL;
    ALTER TABLE scores ADD COLUMN event_confidence REAL;
    ALTER TABLE scores ADD COLUMN direction_confidence REAL;
    ALTER TABLE scores ADD COLUMN materiality_probs TEXT;
    """,
    # 2: one row per pipeline pass or backfill. finished_at stays NULL if the process died mid-pass, so gaps
    # and crashes are visible; error holds the exception when a pass failed but could record it.
    """
    CREATE TABLE runs (
        id           INTEGER PRIMARY KEY,
        kind         TEXT NOT NULL CHECK (kind IN ('pass', 'backfill')),
        started_at   TEXT NOT NULL,
        finished_at  TEXT,
        discovered   INTEGER NOT NULL DEFAULT 0,
        fetched      INTEGER NOT NULL DEFAULT 0,
        fetch_errors INTEGER NOT NULL DEFAULT 0,
        scored       INTEGER NOT NULL DEFAULT 0,
        routed_now   INTEGER NOT NULL DEFAULT 0,
        routed_digest INTEGER NOT NULL DEFAULT 0,
        routed_log   INTEGER NOT NULL DEFAULT 0,
        cost_usd     REAL NOT NULL DEFAULT 0,
        error        TEXT
    );
    CREATE INDEX idx_runs_started ON runs(started_at);
    """,
    # 3: filings Jev failed to score. A transient error clears on the next pass; a filing Jev rejects every
    # time would otherwise be resent on every pass forever. After MAX_SCORE_ATTEMPTS, unscored() stops
    # offering it until `tape retry --score` clears the row.
    """
    CREATE TABLE score_failures (
        accession_no    TEXT PRIMARY KEY REFERENCES filings(accession_no) ON DELETE CASCADE,
        attempts        INTEGER NOT NULL,
        last_error      TEXT NOT NULL,
        last_attempt_at TEXT NOT NULL
    );
    """,
    # 4: filings EDGAR failed to give us text for (no 8-K or EX-99 document, only images, or a permanent
    # HTTP error). These are never stored in filings, so without a record ingest would treat them as new
    # and fetch them again on every pass. No foreign key: the filing row usually doesn't exist.
    """
    CREATE TABLE fetch_failures (
        accession_no    TEXT PRIMARY KEY,
        attempts        INTEGER NOT NULL,
        last_error      TEXT NOT NULL,
        last_attempt_at TEXT NOT NULL
    );
    """,
    # 5: date-range queries compare julianday(accepted_at), since EDGAR's offsets vary (-04:00/-05:00) and a
    # plain text comparison would misorder them. idx_filings_accepted is on the bare column, so those
    # queries scanned the whole table; an index on the same expression lets them seek instead.
    """
    CREATE INDEX idx_filings_accepted_jd ON filings(julianday(accepted_at));
    """,
    # 6: the same for scores. `tape stats` and the dashboard's daily volume chart filter on
    # julianday(scored_at) and only want the last week or two; without this they read every score ever made.
    """
    CREATE INDEX idx_scores_scored_jd ON scores(julianday(scored_at));
    """,
    # 7: whether EDGAR's rate-limit block cut the run short. A blocked pass otherwise looks like a quiet one
    # with fewer fetches, and `tape stats` couldn't say how often it happens.
    """
    ALTER TABLE runs ADD COLUMN blocked INTEGER NOT NULL DEFAULT 0;
    """,
    # 8: whether the feed had moved on past filings we hadn't seen. Those filings leave no other trace, so
    # this is the only record that a stretch of filings needs a backfill.
    """
    ALTER TABLE runs ADD COLUMN feed_gap INTEGER NOT NULL DEFAULT 0;
    """,
    # 9: weekdays a backfill found no daily index for. Its log line is gone by the time anyone asks why a
    # day has no filings, and `tape stats` otherwise shows the hole as a quiet day.
    """
    ALTER TABLE runs ADD COLUMN missing_days INTEGER NOT NULL DEFAULT 0;
    """,
    # 10: whether EDGAR failed to serve filings during the run. They stay unstored and leave no fetch_failures
    # row, so `tape stats` otherwise couldn't tell an outage from a quiet stretch.
    """
    ALTER TABLE runs ADD COLUMN outage INTEGER NOT NULL DEFAULT 0;
    """,
    # 11: before migration 10's change to ingest, an EDGAR outage counted against every filing it touched, so
    # a long enough one left them in fetch_given_up for good and no pass or backfill would fetch them again.
    # Forget the failures that were about EDGAR rather than the filing: transport errors (the names of
    # httpx.TransportError and its subclasses) and the statuses edgar.RETRY_STATUSES retries. A 404, an empty
    # filing or an unreadable page is still about the filing and stays given up.
    """
    DELETE FROM fetch_failures
    WHERE substr(last_error, 1, instr(last_error, ':') - 1) IN (
            'TransportError', 'TimeoutException', 'ConnectTimeout', 'ReadTimeout', 'WriteTimeout',
            'PoolTimeout', 'NetworkError', 'ConnectError', 'ReadError', 'WriteError', 'CloseError',
            'ProxyError', 'UnsupportedProtocol', 'ProtocolError', 'LocalProtocolError', 'RemoteProtocolError')
        OR last_error LIKE 'HTTPStatusError: Client error ''429 %'
        OR last_error LIKE 'HTTPStatusError: Server error ''500 %'
        OR last_error LIKE 'HTTPStatusError: Server error ''502 %'
        OR last_error LIKE 'HTTPStatusError: Server error ''503 %'
        OR last_error LIKE 'HTTPStatusError: Server error ''504 %';
    """,
    # 12: when a routed filing went out in an evening digest. The digest used to be a window on acceptance time,
    # so a filing accepted before one digest but routed after it (a backfill, a Friday evening pass, a Jev
    # outage) fell outside the next window and was never reported. NULL means not reported yet.
    """
    ALTER TABLE briefs ADD COLUMN digested_at TEXT;
    """,
    # 13: the same julianday index as 5 and 6, for runs. `tape stats` and the dashboard filter and sort runs on
    # julianday(started_at), so idx_runs_started (on the bare column) went unused and every call read the
    # whole table, which gains a row per scheduled pass and is never pruned.
    """
    CREATE INDEX idx_runs_started_jd ON runs(julianday(started_at));
    """,
    # 14: whether the filing's text came from a document cut off at the download deadline or the size cap. The
    # cut was only in a log line, which rotates on Agent37, so there was no way to find the filings whose score
    # may have missed the part that mattered, or to see how often EDGAR is slow enough for it to happen.
    """
    ALTER TABLE filings ADD COLUMN truncated INTEGER NOT NULL DEFAULT 0;
    """,
    # 15: whether that cut was at the download deadline, as opposed to the size cap. A size cut comes out the
    # same on every fetch, but EDGAR serves a deadline cut in full once it is less busy, so only those are worth
    # fetching again (`tape retry --truncated`). Filings flagged before this are left at 0: which cut they had
    # was never recorded.
    """
    ALTER TABLE filings ADD COLUMN cut_at_deadline INTEGER NOT NULL DEFAULT 0;
    """,
    # 16: when an agent's `tape digest --json` last handed the filing out to be sent. The agent reads and marks
    # in two separate calls, which no process lock can span, so a second read inside the claim window skips
    # filings another turn is already sending. NULL means unclaimed; an old claim just expires.
    """
    ALTER TABLE briefs ADD COLUMN digest_claimed_at TEXT;
    """,
    # 17: when an agent's `tape pending` last handed the filing out to be briefed. Like the digest claim: the
    # agent reads, sends and saves the brief in separate calls, so a second turn inside the claim window skips
    # filings another turn is already briefing. NULL means unclaimed; an old claim just expires.
    """
    ALTER TABLE briefs ADD COLUMN brief_claimed_at TEXT;
    """,
]

# Failed scoring attempts before a filing is left out of unscored(). Few enough that a filing Jev always
# rejects stops costing requests. Only failures about the filing itself count; see score.is_outage().
MAX_SCORE_ATTEMPTS = 3

# Failed fetches before ingest stops asking EDGAR for a filing. The latest-filings feed holds a bad filing
# for hours, so this caps the cost at a few requests instead of one round per pass.
MAX_FETCH_ATTEMPTS = 3

# Longest error text kept per failure; enough for the exception type and its message.
MAX_ERROR_CHARS = 500


@dataclass(frozen=True)
class Filing:
    accession_no: str
    cik: str
    company: str
    form: str
    accepted_at: str
    url: str
    items: tuple[str, ...] = ()
    ticker: str | None = None
    clean_text: str | None = None
    # Whether the body or exhibit was cut off (at edgar.REQUEST_DEADLINE or edgar.MAX_DOCUMENT_BYTES) before
    # clean_text was made from it, so the score may have missed what came after the cut.
    truncated: bool = False
    # Whether that cut was at edgar.REQUEST_DEADLINE, so a later fetch may get the whole document.
    cut_at_deadline: bool = False


@dataclass(frozen=True)
class ScoreRow:
    accession_no: str
    model: str
    materiality: float
    event: str
    direction: str
    surprise: float
    boilerplate: float
    raw_json: str
    input_tokens: int | None = None
    cost_usd: float | None = None
    latency_ms: float | None = None
    materiality_confidence: float | None = None
    event_confidence: float | None = None
    direction_confidence: float | None = None
    materiality_probs: str | None = None  # JSON list, probability of levels 1..5


class StoreNotFound(Exception):
    """connect(create=False) found no database at the path."""


class StoreTooNew(Exception):
    """The store's schema is newer than any this version of Tape knows: a newer Tape has migrated it.

    Running on would read and write columns this code was never tested against, so callers should stop and
    report the mismatch (usually a rolled-back deploy) instead.
    """

    def __init__(self, version: int, known: int) -> None:
        super().__init__(f"store schema is version {version}, but this Tape only knows up to {known}")
        self.version = version
        self.known = known


def connect(path: Path | str, create: bool = True) -> sqlite3.Connection:
    """Open the store and bring its schema up to date. With create=False a missing database raises
    StoreNotFound instead of being created, along with any folders leading to it.
    """
    path = Path(path)
    if str(path) != ":memory:":
        if not create and not path.is_file():
            raise StoreNotFound(str(path))
        path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path)
    try:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA foreign_keys = ON")
        # Before SCHEMA: its CREATE IF NOT EXISTS would put back a table a newer Tape had dropped.
        _check_version(conn)
        conn.execute("PRAGMA journal_mode = WAL")
        conn.executescript(SCHEMA)
        migrate(conn)
    except BaseException:
        conn.close()
        raise
    return conn


def close(conn: sqlite3.Connection) -> None:
    """Refresh the planner's statistics where they are missing or stale, then close the store.

    Nothing else runs ANALYZE, and without sqlite_stat1 SQLite can pick a plan that walks every route
    ever stored instead of seeking on the julianday indexes. The 0x10000 bit checks every table, not
    only those this connection queried (older SQLite only looked at those), and analysis_limit keeps
    the first run cheap on a large store. Best effort: a store that is busy or read-only still closes.
    """
    try:
        conn.execute("PRAGMA analysis_limit = 400")
        conn.execute("PRAGMA optimize = 0x10002")
    except sqlite3.Error:
        logging.getLogger(__name__).info("PRAGMA optimize failed; closing without it", exc_info=True)
    finally:
        conn.close()


def migrate(conn: sqlite3.Connection) -> int:
    """Apply any MIGRATIONS this database hasn't seen yet. Returns the resulting schema version.

    Raises StoreTooNew, changing nothing, if a newer Tape has already taken the store past MIGRATIONS.
    """
    version = _check_version(conn)
    for target, script in enumerate(MIGRATIONS[version:], start=version + 1):
        # executescript commits first, so wrap each step ourselves: a failed ALTER leaves the version alone.
        conn.executescript(f"BEGIN;\n{script}\nPRAGMA user_version = {target};\nCOMMIT;")
    return len(MIGRATIONS)


def _check_version(conn: sqlite3.Connection) -> int:
    """The store's schema version; StoreTooNew if it is past the last migration this code has."""
    version = conn.execute("PRAGMA user_version").fetchone()[0]
    if version > len(MIGRATIONS):
        raise StoreTooNew(version, len(MIGRATIONS))
    return version


@contextmanager
def transaction(conn: sqlite3.Connection) -> Iterator[sqlite3.Connection]:
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise


def _batches(conn: sqlite3.Connection, values: list[str], reserved: int = 0) -> Iterator[list[str]]:
    """`values` in runs short enough to bind as one IN list next to `reserved` other parameters.

    SQLite caps the bound variables in one statement. The cap is 32766 since 3.32 but 999 before, and
    distro Pythons still link those older builds; a busy day's 8-K index lists more filings than that.
    """
    size = max(conn.getlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER) - reserved, 1)
    for start in range(0, len(values), size):
        yield values[start:start + size]


def known_accessions(conn: sqlite3.Connection, accessions: list[str]) -> set[str]:
    found: set[str] = set()
    for batch in _batches(conn, accessions):
        marks = ",".join("?" * len(batch))
        rows = conn.execute(f"SELECT accession_no FROM filings WHERE accession_no IN ({marks})", batch)
        found.update(r[0] for r in rows)
    return found


def has_filings(conn: sqlite3.Connection) -> bool:
    return conn.execute("SELECT EXISTS (SELECT 1 FROM filings)").fetchone()[0] == 1


def upsert_filing(conn: sqlite3.Connection, f: Filing) -> None:
    conn.execute(
        """
        INSERT INTO filings (accession_no, cik, ticker, company, form, items, accepted_at, url, clean_text,
                             truncated, cut_at_deadline)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(accession_no) DO UPDATE SET
            ticker = COALESCE(excluded.ticker, filings.ticker),
            clean_text = COALESCE(excluded.clean_text, filings.clean_text),
            -- the flag describes whichever text is kept
            truncated = CASE WHEN excluded.clean_text IS NULL THEN filings.truncated ELSE excluded.truncated END,
            cut_at_deadline = CASE WHEN excluded.clean_text IS NULL THEN filings.cut_at_deadline
                                   ELSE excluded.cut_at_deadline END
        """,
        (f.accession_no, f.cik, f.ticker, f.company, f.form, ",".join(f.items), f.accepted_at, f.url,
         f.clean_text, int(f.truncated), int(f.cut_at_deadline)),
    )


def missing_tickers(conn: sqlite3.Connection, since_iso: str) -> list[sqlite3.Row]:
    """Filings accepted at or after `since_iso` that were stored without a ticker."""
    return conn.execute(
        """
        SELECT accession_no, cik FROM filings
        WHERE ticker IS NULL AND julianday(accepted_at) >= julianday(?)
        ORDER BY accepted_at
        """,
        (since_iso,),
    ).fetchall()


def set_ticker(conn: sqlite3.Connection, accession_no: str, ticker: str) -> None:
    conn.execute("UPDATE filings SET ticker = ? WHERE accession_no = ? AND ticker IS NULL", (ticker, accession_no))


def upsert_score(conn: sqlite3.Connection, s: ScoreRow) -> None:
    conn.execute(
        """
        INSERT OR REPLACE INTO scores (accession_no, model, materiality, event, direction, surprise,
            boilerplate, raw_json, input_tokens, cost_usd, latency_ms, materiality_confidence,
            event_confidence, direction_confidence, materiality_probs)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """,
        (s.accession_no, s.model, s.materiality, s.event, s.direction, s.surprise, s.boilerplate,
         s.raw_json, s.input_tokens, s.cost_usd, s.latency_ms, s.materiality_confidence, s.event_confidence,
         s.direction_confidence, s.materiality_probs),
    )


def set_route(conn: sqlite3.Connection, accession_no: str, route: str) -> None:
    conn.execute(
        """
        INSERT INTO briefs (accession_no, route) VALUES (?, ?)
        ON CONFLICT(accession_no) DO UPDATE SET route = excluded.route
        """,
        (accession_no, route),
    )


class BriefRefused(Exception):
    """`save_brief` would not save: the filing exists and is routed, but not as one to brief now."""


class AlreadyBriefed(BriefRefused):
    """The filing already has a brief; saving again would replace what was sent and when."""


class NotRoutedNow(BriefRefused):
    """The filing is routed 'digest' or 'log', so it is never briefed on its own."""


# The blank test pending_briefs and digest_since use: a whitespace-only brief, saved before briefs were
# checked, counts as none.
_HAS_BRIEF = "trim(COALESCE(brief_text, ''), ' ' || char(9, 10, 13)) <> ''"


def save_brief(conn: sqlite3.Connection, accession_no: str, text: str, sent_at: str | None,
               replace: bool = False) -> None:
    """Save the brief sent for a filing routed 'now'.

    A filing that already has a brief raises AlreadyBriefed, so a retried agent step or a mistyped
    accession number can't silently rewrite what the user received. `replace=True` is for a deliberate
    correction: it changes the text and keeps the first `sent_at`. A filing routed 'digest' or 'log'
    raises NotRoutedNow; one never routed raises KeyError.
    """
    if not text.strip():
        raise ValueError(f"empty brief for {accession_no}")
    row = conn.execute(
        f"SELECT route, {_HAS_BRIEF} AS briefed FROM briefs WHERE accession_no = ?", (accession_no,)
    ).fetchone()
    if row is None:
        raise KeyError(f"no routed filing {accession_no}")
    if row["route"] != "now":
        raise NotRoutedNow(f"{accession_no} is routed {row['route']}, not now")
    if row["briefed"]:
        if not replace:
            raise AlreadyBriefed(f"{accession_no} already has a brief")
        conn.execute(
            "UPDATE briefs SET brief_text = ?, sent_at = COALESCE(sent_at, ?) WHERE accession_no = ?",
            (text, sent_at, accession_no),
        )
        return
    conn.execute(
        "UPDATE briefs SET brief_text = ?, sent_at = ? WHERE accession_no = ?", (text, sent_at, accession_no)
    )


def one_line(text: str) -> str:
    """Collapse runs of whitespace, newlines included, to single spaces.

    `tape retry` prints one row per failure, and some exception messages (httpx's HTTPStatusError) span lines.
    """
    return " ".join(text.split())


def _utc_now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def start_run(conn: sqlite3.Connection, kind: str, started_at: str | None = None) -> int:
    with transaction(conn):
        cur = conn.execute("INSERT INTO runs (kind, started_at) VALUES (?, ?)", (kind, started_at or _utc_now()))
    if cur.lastrowid is None:
        raise RuntimeError("runs insert returned no row id")
    return cur.lastrowid


def finish_run(conn: sqlite3.Connection, run_id: int, *, discovered: int = 0, fetched: int = 0,
               fetch_errors: int = 0, scored: int = 0, routes: Mapping[str, int] | None = None,
               cost_usd: float = 0.0, blocked: bool = False, feed_gap: bool = False,
               missing_days: int = 0, outage: bool = False, error: str | None = None,
               finished_at: str | None = None) -> None:
    routes = routes or {}
    with transaction(conn):
        conn.execute(
            """
            UPDATE runs SET finished_at = ?, discovered = ?, fetched = ?, fetch_errors = ?, scored = ?,
                routed_now = ?, routed_digest = ?, routed_log = ?, cost_usd = ?, blocked = ?, feed_gap = ?,
                missing_days = ?, outage = ?, error = ?
            WHERE id = ?
            """,
            (finished_at or _utc_now(), discovered, fetched, fetch_errors, scored, routes.get("now", 0),
             routes.get("digest", 0), routes.get("log", 0), cost_usd, int(blocked), int(feed_gap), missing_days,
             int(outage), error, run_id),
        )


def unscored(conn: sqlite3.Connection, max_attempts: int = MAX_SCORE_ATTEMPTS) -> list[sqlite3.Row]:
    """Filings with text that Jev hasn't scored yet. Blank text (stored before fetch rejected it) is skipped,
    and so is any filing that has already failed `max_attempts` times (see given_up()).

    Newest first, compared as instants, so a backlog left by an interrupted backfill or a long Jev outage
    is scored after the filings that just came in rather than ahead of them: those are the ones that may
    route 'now', and if Jev fails again partway through the pass they are not the ones left unsent.
    """
    return conn.execute(
        """
        SELECT f.* FROM filings f LEFT JOIN scores s USING (accession_no)
        LEFT JOIN score_failures sf USING (accession_no)
        WHERE s.accession_no IS NULL AND trim(COALESCE(f.clean_text, ''), ' ' || char(9, 10, 13)) != ''
          AND COALESCE(sf.attempts, 0) < ?
        ORDER BY julianday(f.accepted_at) DESC, f.accession_no
        """,
        (max_attempts,),
    ).fetchall()


def record_score_failure(conn: sqlite3.Connection, accession_no: str, error: str,
                         at: str | None = None, count: bool = True) -> int:
    """Store a failed scoring attempt for a filing. Returns the attempts so far.

    With count=False the error is kept for inspection but doesn't move the filing towards being given up on.
    """
    row = conn.execute(
        """
        INSERT INTO score_failures (accession_no, attempts, last_error, last_attempt_at) VALUES (?, ?, ?, ?)
        ON CONFLICT (accession_no) DO UPDATE SET
            attempts = attempts + excluded.attempts, last_error = excluded.last_error,
            last_attempt_at = excluded.last_attempt_at
        RETURNING attempts
        """,
        (accession_no, int(count), one_line(error)[:MAX_ERROR_CHARS], at or _utc_now()),
    ).fetchone()
    return int(row["attempts"])


def clear_score_failure(conn: sqlite3.Connection, accession_no: str) -> None:
    conn.execute("DELETE FROM score_failures WHERE accession_no = ?", (accession_no,))


def given_up(conn: sqlite3.Connection, max_attempts: int = MAX_SCORE_ATTEMPTS) -> list[sqlite3.Row]:
    """Unscored filings that unscored() no longer offers. retry_given_up() puts them back in the queue."""
    return conn.execute(
        """
        SELECT sf.* FROM score_failures sf LEFT JOIN scores s USING (accession_no)
        WHERE s.accession_no IS NULL AND sf.attempts >= ?
        ORDER BY sf.last_attempt_at
        """,
        (max_attempts,),
    ).fetchall()


def retry_given_up(conn: sqlite3.Connection, accession_no: str | None = None,
                   max_attempts: int = MAX_SCORE_ATTEMPTS) -> int:
    """Forget the failures of filings scoring gave up on (only `accession_no`, if given), so the next pass
    sends them to Jev again with a fresh set of attempts. Returns how many were cleared.

    Rows below the limit are left alone: those filings are still being retried, and their count is the
    only thing that stops a filing Jev always rejects from being sent forever.
    """
    only = "AND sf.accession_no = ?" if accession_no is not None else ""
    return conn.execute(
        f"""
        DELETE FROM score_failures WHERE accession_no IN (
            SELECT sf.accession_no FROM score_failures sf LEFT JOIN scores s USING (accession_no)
            WHERE s.accession_no IS NULL AND sf.attempts >= ? {only})
        """,
        (max_attempts, *(() if accession_no is None else (accession_no,))),
    ).rowcount


def record_fetch_failure(conn: sqlite3.Connection, accession_no: str, error: str,
                         at: str | None = None) -> int:
    """Count one more failed fetch for a filing. Returns the attempts so far."""
    row = conn.execute(
        """
        INSERT INTO fetch_failures (accession_no, attempts, last_error, last_attempt_at) VALUES (?, 1, ?, ?)
        ON CONFLICT (accession_no) DO UPDATE SET
            attempts = attempts + 1, last_error = excluded.last_error, last_attempt_at = excluded.last_attempt_at
        RETURNING attempts
        """,
        (accession_no, one_line(error)[:MAX_ERROR_CHARS], at or _utc_now()),
    ).fetchone()
    return int(row["attempts"])


def clear_fetch_failure(conn: sqlite3.Connection, accession_no: str) -> None:
    conn.execute("DELETE FROM fetch_failures WHERE accession_no = ?", (accession_no,))


def fetch_given_up(conn: sqlite3.Connection, accessions: list[str] | None = None,
                   max_attempts: int = MAX_FETCH_ATTEMPTS) -> list[sqlite3.Row]:
    """Filings ingest no longer fetches, oldest attempt first; with `accessions`, only those among them.
    Filings stored since (fetched by hand, say) are left out. retry_fetch_given_up() lets ingest try again.
    """
    if accessions is None:
        return _fetch_given_up(conn, None, max_attempts)
    rows = [row for batch in _batches(conn, accessions, reserved=1)
            for row in _fetch_given_up(conn, batch, max_attempts)]
    # Each batch comes back in order; merge them by the same text comparison the query's ORDER BY makes.
    return sorted(rows, key=lambda r: r["last_attempt_at"])


def _fetch_given_up(conn: sqlite3.Connection, accessions: list[str] | None,
                    max_attempts: int) -> list[sqlite3.Row]:
    only = f"AND ff.accession_no IN ({','.join('?' * len(accessions))})" if accessions else ""
    return conn.execute(
        f"""
        SELECT ff.* FROM fetch_failures ff LEFT JOIN filings f USING (accession_no)
        WHERE f.accession_no IS NULL AND ff.attempts >= ? {only}
        ORDER BY ff.last_attempt_at
        """,
        (max_attempts, *(accessions or ())),
    ).fetchall()


def retry_fetch_given_up(conn: sqlite3.Connection, accession_no: str | None = None,
                         max_attempts: int = MAX_FETCH_ATTEMPTS) -> int:
    """Forget the failures of filings ingest gave up fetching (only `accession_no`, if given). The next
    pass or backfill that sees them fetches them again. Returns how many were cleared.
    """
    only = "AND ff.accession_no = ?" if accession_no is not None else ""
    return conn.execute(
        f"""
        DELETE FROM fetch_failures WHERE accession_no IN (
            SELECT ff.accession_no FROM fetch_failures ff LEFT JOIN filings f USING (accession_no)
            WHERE f.accession_no IS NULL AND ff.attempts >= ? {only})
        """,
        (max_attempts, *(() if accession_no is None else (accession_no,))),
    ).rowcount


# A filing already in front of the user: a brief went out for it, or a digest listed it. Its score decided
# what they saw, so `tape retry --truncated` leaves it alone rather than re-score it under what was sent.
_REPORTED = ("(b.digested_at IS NOT NULL OR b.sent_at IS NOT NULL"
             " OR trim(COALESCE(b.brief_text, ''), ' ' || char(9, 10, 13)) <> '')")


def cut_at_deadline_since(conn: sqlite3.Connection, since_iso: str | None,
                          accessions: list[str] | None = None) -> list[sqlite3.Row]:
    """Filings accepted at or after `since_iso` (any time, if None) whose text came from a document cut off
    at the download deadline and that no brief or digest has reported yet, oldest first; with `accessions`,
    only those among them. Each row has what `Edgar.fetch` needs to fetch the filing again.
    """
    if accessions is not None and not accessions:
        return []
    only = f"AND f.accession_no IN ({','.join('?' * len(accessions))})" if accessions else ""
    window = "" if since_iso is None else "AND julianday(f.accepted_at) >= julianday(?)"
    return conn.execute(
        f"""
        SELECT f.accession_no, f.cik, f.company, f.form, f.url, f.accepted_at
        FROM filings f LEFT JOIN briefs b USING (accession_no)
        WHERE f.cut_at_deadline = 1 {window}
          AND NOT COALESCE({_REPORTED}, 0) {only}
        ORDER BY julianday(f.accepted_at), f.accession_no
        """,
        (*(() if since_iso is None else (since_iso,)), *(accessions or ())),
    ).fetchall()


def replace_cut_text(conn: sqlite3.Connection, f: Filing) -> Literal["full", "unchanged"] | None:
    """Store `f`, a fresh fetch of a filing stored from a document cut off at the deadline, if it got past
    the cut, and drop the score and route made from the old text so the next pass scores it again.

    Returns "full" when the text changed and the filing was queued to be scored again. Returns "unchanged"
    when the refetch got past the cut but its text is the same as the stored text (the cut came after the
    part that is scored): the flag is cleared but the score, route and any brief stand, so Jev isn't paid
    twice for the same input and the route can't flip on a fresh score.

    Returns None, changing nothing, when `f` was cut at the deadline again or the stored filing is not one
    `cut_at_deadline_since` would offer (never cut, already reported, or not stored). A size cut in `f` is
    kept and flagged: it comes out the same on every fetch, and the rest of the text is still new.
    """
    if f.cut_at_deadline:
        return None
    row = conn.execute(
        f"""
        SELECT f.cut_at_deadline, f.clean_text, COALESCE({_REPORTED}, 0) AS reported
        FROM filings f LEFT JOIN briefs b USING (accession_no) WHERE f.accession_no = ?
        """,
        (f.accession_no,),
    ).fetchone()
    if row is None or not row["cut_at_deadline"] or row["reported"]:
        return None
    if row["clean_text"] == f.clean_text:
        conn.execute(
            "UPDATE filings SET truncated = ?, cut_at_deadline = 0, ticker = COALESCE(?, ticker) "
            "WHERE accession_no = ?",
            (int(f.truncated), f.ticker, f.accession_no),
        )
        return "unchanged"
    conn.execute(
        """
        UPDATE filings SET clean_text = ?, items = ?, truncated = ?, cut_at_deadline = 0,
                           ticker = COALESCE(?, ticker)
        WHERE accession_no = ?
        """,
        (f.clean_text, ",".join(f.items), int(f.truncated), f.ticker, f.accession_no),
    )
    for table in ("briefs", "scores", "score_failures"):
        conn.execute(f"DELETE FROM {table} WHERE accession_no = ?", (f.accession_no,))
    return "full"


def pending_briefs(conn: sqlite3.Connection, since_iso: str | None = None,
                   claimed_after: str | None = None) -> list[sqlite3.Row]:
    """Filings routed 'now' with no brief yet (a blank brief_text, saved before briefs were checked,
    counts as none). With `since_iso`, only those EDGAR accepted at or after it:
    a backfill or reroute marks old filings 'now' too, and those are not news any more.
    Most material first, ties newest first and then by accession number, as in `digest_since`.

    With `claimed_after`, filings `claim_briefs` handed out after that instant are left out too: another
    turn is briefing them. Older claims have expired and no longer hide anything.
    """
    return conn.execute(*_pending_briefs_query(since_iso, claimed_after)).fetchall()


def claim_briefs(conn: sqlite3.Connection, accessions: Iterable[str], at_iso: str) -> int:
    """Record that these filings were just handed to a turn to brief, so `pending_briefs` with a
    `claimed_after` before `at_iso` skips them. Filings that already have a brief are left alone, and a new
    claim replaces an expired one. Returns how many were claimed.
    """
    return sum(
        conn.execute(
            "UPDATE briefs SET brief_claimed_at = ? WHERE accession_no = ?"
            " AND trim(COALESCE(brief_text, ''), ' ' || char(9, 10, 13)) = ''",
            (at_iso, acc),
        ).rowcount
        for acc in accessions
    )


def held_by_brief_claims(conn: sqlite3.Connection, since_iso: str | None, claimed_after: str) -> int:
    """Filings `pending_briefs(since_iso)` would list but `pending_briefs(since_iso, claimed_after)` leaves
    out: another turn claimed them after `claimed_after` and is still briefing them."""
    return len(pending_briefs(conn, since_iso)) - len(pending_briefs(conn, since_iso, claimed_after))


def _pending_briefs_query(since_iso: str | None,
                          claimed_after: str | None = None) -> tuple[str, tuple[str, ...]]:
    # The date filter is added only when asked for. Written as `? IS NULL OR julianday(...) >= ...`
    # it kept SQLite from seeking on idx_filings_accepted_jd, so every pass walked the whole history
    # of 'now' routes instead of just the window.
    # With a window, CROSS JOIN pins the join order to start from filings. Left to the planner, a store
    # without sqlite_stat1 (nothing runs ANALYZE) starts from idx_briefs_route instead and reads every
    # 'now' route ever stored. Without a window, starting from the briefs is the right plan.
    since_clause = ""
    params: tuple[str, ...] = ()
    source = "briefs b JOIN filings f USING (accession_no)"
    if since_iso is not None:
        since_clause, params = "AND julianday(f.accepted_at) >= julianday(?)", (since_iso,)
        source = "filings f CROSS JOIN briefs b USING (accession_no)"
    claim_clause = ""
    if claimed_after is not None:
        claim_clause = ("AND (b.brief_claimed_at IS NULL"
                        " OR julianday(b.brief_claimed_at) <= julianday(?))")
        params += (claimed_after,)
    sql = f"""
        SELECT f.accession_no, f.ticker, f.company, f.items, f.accepted_at, f.url,
               s.materiality, s.event, s.direction, s.surprise, s.materiality_confidence
        FROM {source} JOIN scores s USING (accession_no)
        WHERE b.route = 'now' AND trim(COALESCE(b.brief_text, ''), ' ' || char(9, 10, 13)) = ''
          {since_clause}
          {claim_clause}
        ORDER BY s.materiality DESC, julianday(f.accepted_at) DESC, f.accession_no
        """
    return sql, params


def digest_since(conn: sqlite3.Connection, since_iso: str,
                 claimed_after: str | None = None) -> list[sqlite3.Row]:
    """Filings routed 'now' or 'digest' that no digest has reported yet and EDGAR accepted at or after
    `since_iso`, most material first. The acceptance bound keeps a reroute or a long backfill from
    flooding the digest with old filings. Jev's scores are often round numbers, so ties are broken newest
    first (compared as instants, since acceptance times carry their own offsets) and then by accession
    number, which keeps the order stable.

    Each row also has its `accepted_at`, so a digest covering several days can say when an older filing
    came out, and its `route` and `briefed`, 1 when a brief was already sent for the filing (the same
    blank test as `pending_briefs`), so the digest can tell those apart from filings it is the first to
    report: 'digest' routes and 'now' routes left over the per-run brief cap.

    With `claimed_after`, filings `claim_digest` handed out after that instant are left out too: another
    reader is sending them. Older claims have expired and no longer hide anything.
    """
    claim_clause = ""
    params: tuple[str, ...] = (since_iso,)
    if claimed_after is not None:
        claim_clause = ("AND (b.digest_claimed_at IS NULL"
                        " OR julianday(b.digest_claimed_at) <= julianday(?))")
        params += (claimed_after,)
    return conn.execute(
        f"""
        SELECT f.accession_no, f.ticker, f.company, f.url, f.accepted_at, s.materiality, s.event, s.direction,
               b.route,
               trim(COALESCE(b.brief_text, ''), ' ' || char(9, 10, 13)) <> '' AS briefed
        FROM briefs b JOIN filings f USING (accession_no) JOIN scores s USING (accession_no)
        WHERE b.route IN ('now', 'digest') AND b.digested_at IS NULL
          AND julianday(f.accepted_at) >= julianday(?)
          {claim_clause}
        ORDER BY s.materiality DESC, julianday(f.accepted_at) DESC, f.accession_no
        """,
        params,
    ).fetchall()


def claim_digest(conn: sqlite3.Connection, accessions: Iterable[str], at_iso: str) -> int:
    """Record that these filings were just handed to a reader to send, so `digest_since` with a
    `claimed_after` before `at_iso` skips them. Filings already digested are left alone, and a new claim
    replaces an expired one. Returns how many were claimed.
    """
    return sum(
        conn.execute(
            "UPDATE briefs SET digest_claimed_at = ? WHERE accession_no = ? AND digested_at IS NULL", (at_iso, acc)
        ).rowcount
        for acc in accessions
    )


def held_by_claims(conn: sqlite3.Connection, since_iso: str, claimed_after: str) -> int:
    """Filings `digest_since(since_iso)` would list but `digest_since(since_iso, claimed_after)` leaves out:
    another reader claimed them after `claimed_after` and is still sending them. Lets a reader whose list
    came back empty tell "nothing to report" from "someone else is reporting it".
    """
    row = conn.execute(
        """
        SELECT COUNT(*) AS n
        FROM briefs b JOIN filings f USING (accession_no) JOIN scores s USING (accession_no)
        WHERE b.route IN ('now', 'digest') AND b.digested_at IS NULL
          AND julianday(f.accepted_at) >= julianday(?)
          AND julianday(b.digest_claimed_at) > julianday(?)
        """,
        (since_iso, claimed_after),
    ).fetchone()
    return int(row["n"])


def undigested_counts(conn: sqlite3.Connection, since_iso: str, window_hours: float) -> tuple[int, int]:
    """Filings routed 'now' or 'digest' that no digest has reported yet, as (inside, outside): those EDGAR
    accepted at or after `since_iso`, which `digest_since` with the same bound still lists, and older ones
    a digest over that window will never report. Same joins as `digest_since`, so the first count matches
    what the next digest would list.

    `window_hours` is the digest's lookback (normally the span from `since_iso` to now). The outside count
    only takes filings scored, and so routed, less than that long after EDGAR accepted them: a digest was
    due to report those and missed them. A backfill scores months-old filings that no digest was ever meant
    to list, and counting them would leave the line non-zero for good and hide a real delivery outage. A
    reroute keeps the original scored_at, so it is judged by when the filing was first scored.
    """
    row = conn.execute(
        """
        SELECT COALESCE(SUM(julianday(f.accepted_at) >= julianday(?)), 0) AS inside,
               COALESCE(SUM(julianday(f.accepted_at) < julianday(?)
                            AND julianday(s.scored_at) - julianday(f.accepted_at) < ? / 24.0), 0) AS outside
        FROM briefs b JOIN filings f USING (accession_no) JOIN scores s USING (accession_no)
        WHERE b.route IN ('now', 'digest') AND b.digested_at IS NULL
        """,
        (since_iso, since_iso, window_hours),
    ).fetchone()
    return int(row["inside"]), int(row["outside"])


def stale_digest_claims(conn: sqlite3.Connection, claimed_before_iso: str) -> int:
    """Routed filings a reader claimed at or before `claimed_before_iso` (see `claim_digest`) and never
    marked: the claim expired with no `mark_digested`. A reader that sends the digest but whose mark keeps
    failing leaves these behind, and every later digest lists them again once the claim lapses.

    Unlike `undigested_counts` there is no acceptance bound: a filing claimed and never marked is worth
    reporting however old it is.
    """
    row = conn.execute(
        """
        SELECT COUNT(*) AS n FROM briefs
        WHERE route IN ('now', 'digest') AND digested_at IS NULL
          AND digest_claimed_at IS NOT NULL AND julianday(digest_claimed_at) <= julianday(?)
        """,
        (claimed_before_iso,),
    ).fetchone()
    return int(row["n"])


def stale_brief_claims(conn: sqlite3.Connection, claimed_before_iso: str) -> int:
    """Filings routed 'now' that a turn claimed at or before `claimed_before_iso` (see `claim_briefs`) and
    still have no brief saved: the turn died, or sent the brief and its `tape brief` never landed. Either
    way the next `tape pending --claim` hands the filing out again once the claim lapses.
    """
    row = conn.execute(
        """
        SELECT COUNT(*) AS n FROM briefs
        WHERE route = 'now' AND trim(COALESCE(brief_text, ''), ' ' || char(9, 10, 13)) = ''
          AND brief_claimed_at IS NOT NULL AND julianday(brief_claimed_at) <= julianday(?)
        """,
        (claimed_before_iso,),
    ).fetchone()
    return int(row["n"])


def digest_routed(conn: sqlite3.Connection, accessions: Iterable[str]) -> set[str]:
    """Those of `accessions` routed 'now' or 'digest', the filings a digest can list, marked or not."""
    return {
        acc for acc in accessions
        if conn.execute(
            "SELECT 1 FROM briefs WHERE accession_no = ? AND route IN ('now', 'digest')", (acc,)
        ).fetchone()
    }


def mark_digested(conn: sqlite3.Connection, accessions: Iterable[str], at_iso: str) -> int:
    """Record that these filings went out in a digest, so later digests leave them out.
    Filings already marked keep their first time. Returns how many were marked.
    """
    return sum(
        conn.execute(
            "UPDATE briefs SET digested_at = ? WHERE accession_no = ? AND digested_at IS NULL", (at_iso, acc)
        ).rowcount
        for acc in accessions
    )
