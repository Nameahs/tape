"""`tape` command line."""

from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from collections import Counter
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from tape import db
from tape.config import ConfigError, Settings, require_contact
from tape.files import write_atomic

log = logging.getLogger(__name__)

# sysexits.h EX_TEMPFAIL: the scheduler should simply try again later.
EXIT_TEMPFAIL = 75

# How far back `tape digest` looks for filings no digest has reported. It has to reach past the last
# digest a filing could have missed: Tuesday's after a Monday holiday has to see Friday's filings that
# were only routed by the weekend's passes or Tuesday's backfill. Older ones are left out so a reroute or
# a long backfill doesn't flood the digest.
DIGEST_LOOKBACK_HOURS = 120
# How long filings handed out by `tape digest --json` stay hidden from the next reader. Long enough for an
# agent turn to format, send and mark them; short enough that one that died only delays them a little.
DIGEST_CLAIM_MINUTES = 10
# How long filings handed out by `tape pending --claim` stay hidden from the next claimer: time for an agent
# turn to write, send and save a few briefs. A turn that dies only holds its filings back this long.
BRIEF_CLAIM_MINUTES = 10


def _edgar(settings: Settings):
    from tape.edgar import Edgar

    # Only commands that talk to EDGAR need a declared contact; stats, digest and pending don't.
    return Edgar(require_contact(settings.user_agent), cache_dir=settings.db_path.parent)


def _jev(settings: Settings):
    from tape.score import default_client, retry_policy

    return default_client(retry_policy(settings.jev_max_retries, settings.jev_retry_budget_s))


def cmd_init(args, settings, conn) -> int:
    print(f"store ready at {settings.db_path}")
    return 0


def _edgar_blocked(e: Exception) -> int:
    """Report an EDGAR block in one line. The agent reads this output, and a traceback would make
    "try again in ten minutes" look like a bug; the traceback stays in the log under -v."""
    log.info("EDGAR blocked the pass", exc_info=e)
    print("EDGAR is blocking requests from this host; try again in about 10 minutes", file=sys.stderr)
    return EXIT_TEMPFAIL


def _edgar_failed(e: Exception) -> int:
    """Same for an EDGAR request that still failed after Edgar.get's retries: a timeout, or a feed
    or daily index answering 5xx. Jev failures never get here; score_and_route handles those per
    filing, so any httpx error escaping a pass came from EDGAR."""
    log.info("EDGAR request failed", exc_info=e)
    print(f"EDGAR request failed ({e}); try again later", file=sys.stderr)
    return EXIT_TEMPFAIL


def cmd_run(args, settings, conn) -> int:
    import httpx

    from tape.edgar import EdgarBlockedError
    from tape.pipeline import run_pass

    try:
        stats = run_pass(conn, _edgar(settings), _jev(settings), settings)
    except EdgarBlockedError as e:
        return _edgar_blocked(e)
    except httpx.HTTPError as e:
        return _edgar_failed(e)
    print(stats.summary())
    return 0


def cmd_backfill(args, settings, conn) -> int:
    import httpx

    from tape.edgar import EdgarBlockedError
    from tape.pipeline import backfill

    try:
        stats = backfill(conn, _edgar(settings), _jev(settings), settings, args.days)
    except EdgarBlockedError as e:
        # The run is already recorded with its error; the days before the block stay scored.
        return _edgar_blocked(e)
    except httpx.HTTPError as e:
        return _edgar_failed(e)
    print(stats.summary())
    return 0


def format_reroute(report) -> str:
    """One line per move ("digest -> now: 12"), most moved first, then the routes every scored filing is on."""
    from tape.route import DIGEST, LOG, NOW

    lines = [
        f"{old or 'new'} -> {new}: {n}"
        for (old, new), n in sorted(report.moves.items(), key=lambda kv: (-kv[1], kv[0][0] or "", kv[0][1]))
    ]
    if not lines:
        lines.append("no routes changed")
    order = [NOW, DIGEST, LOG]
    totals = ", ".join(f"{r} {report.totals[r]}" for r in order if report.totals[r])
    lines.append(f"{report.changed} changed; routes now: {totals or 'no scored filings'}")
    return "\n".join(lines)


def cmd_reroute(args, settings, conn) -> int:
    from tape.pipeline import rescore_routes

    report = rescore_routes(conn, settings, dry_run=args.dry_run)
    if args.dry_run:
        print("dry run, nothing written")
    print(format_reroute(report))
    return 0


def _limit_pending(rows: list[dict], limit: int | None) -> list[dict]:
    """The first `limit` of `rows` (already most material first), noting on stderr how many were left out."""
    if limit is None or len(rows) <= limit:
        return rows
    left = len(rows) - limit
    print(f"note: {left} more {'filing' if left == 1 else 'filings'} waiting for a brief; not listed here "
          f"(--limit {limit})", file=sys.stderr)
    return rows[:limit]


def cmd_pending(args, settings, conn) -> int:
    """Filings routed 'now' that still need a brief, as JSON for the agent. Only filings accepted in the
    last --max-age-hours are listed, so a backfill or reroute doesn't send old filings out as news.

    `--claim` hands what it lists to this turn for BRIEF_CLAIM_MINUTES: a second turn claiming inside that
    window gets only the filings nobody is briefing, so the same filing isn't sent twice. A plain listing
    claims nothing, so looking at the queue by hand never holds a filing back from the agent.

    `--limit N` lists, and claims, only the N most material; a turn that briefs at most N then doesn't hold
    back filings it will never brief. How many were left out goes on a `note:` line.
    """
    now = datetime.now(UTC)
    since = (now - timedelta(hours=args.max_age_hours)).isoformat()
    if not args.claim:
        rows = [dict(r) for r in db.pending_briefs(conn, since)]
        rows = _limit_pending(rows, args.limit)
        print(json.dumps(rows, indent=2))
        return 0
    from tape.lock import PendingBusy, pending_lock

    claimed_after = (now - timedelta(minutes=BRIEF_CLAIM_MINUTES)).isoformat()
    try:
        # Held from the query to the claim, so two turns can't both read a filing before either claims it.
        with pending_lock(settings.db_path):
            rows = [dict(r) for r in db.pending_briefs(conn, since, claimed_after)]
            # Cut before claiming: what is left out stays free for the next turn.
            rows = _limit_pending(rows, args.limit)
            held = db.held_by_brief_claims(conn, since, claimed_after)
            with db.transaction(conn):
                db.claim_briefs(conn, (r["accession_no"] for r in rows), now.strftime("%Y-%m-%dT%H:%M:%SZ"))
    except PendingBusy:
        # An empty list would read as nothing to brief; the agent should just ask again.
        print("error: another tape pending is claiming filings; nothing listed; try again in a minute",
              file=sys.stderr)
        return 1
    if held:
        # Without this an empty list reads as a quiet hour while another turn is briefing.
        print(f"note: {held} {'filing is' if held == 1 else 'filings are'} being briefed by another turn; "
              "not listed here", file=sys.stderr)
    print(json.dumps(rows, indent=2))
    return 0


def cmd_brief(args, settings, conn) -> int:
    text = (args.text if args.text is not None else sys.stdin.read()).strip()
    if not text:
        # Saving '' would mark the filing briefed and sent, and it would drop out of `pending`.
        print(f"error: empty brief for {args.accession_no}; nothing saved", file=sys.stderr)
        return 1
    sent_at = datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")
    try:
        with db.transaction(conn):
            db.save_brief(conn, args.accession_no, text, sent_at, replace=args.replace)
    except KeyError:
        # A mistyped accession number, or one never routed: the agent reads stderr, so one line, no traceback.
        print(f"error: no routed filing {args.accession_no}; nothing saved", file=sys.stderr)
        return 1
    except db.AlreadyBriefed:
        # Usually a retried run step: the brief already went out, so the stored one is the true record.
        print(f"error: {args.accession_no} already has a brief; nothing saved (use --replace to correct it)",
              file=sys.stderr)
        return 1
    except db.NotRoutedNow as e:
        print(f"error: {e}; nothing saved", file=sys.stderr)
        return 1
    print(f"{'replaced' if args.replace else 'saved'} brief for {args.accession_no}")
    return 0


BRIEFED_MARKER = "[briefed] "
ET = ZoneInfo("America/New_York")


def _accepted_label(accepted_at: str, today) -> str:
    """'Fri Nov 13 ' for a filing EDGAR accepted before `today` (an ET date), '' for one accepted today.
    Compared in ET, the market's day, so an 8 pm ET filing (already the next day in UTC) is still dated
    the day it came out.
    """
    day = datetime.fromisoformat(accepted_at).astimezone(ET).date()
    return "" if day >= today else f"{day:%a %b} {day.day}  "


def format_digest(rows, hours: int | None = None, now: datetime | None = None) -> str:
    """The digest text. `hours` is named in the header when the digest was run with a non-default
    lookback (catching up after an outage), so the message says it covers more than the usual day.
    Filings that already had a brief sent are marked `[briefed]`, so the unmarked lines are the new ones.
    Filings accepted before the current ET day carry their acceptance date, so a Monday or catch-up
    digest shows which lines are old news; the usual same-day lines read as before.
    """
    today = (now or datetime.now(UTC)).astimezone(ET).date()
    title = "Tape digest" if hours is None else f"Tape digest (last {hours}h)"
    if not rows:
        return f"{title}: nothing material today." if hours is None else f"{title}: nothing material."
    n = len(rows)
    lines = [f"{title}: {n} {'filing' if n == 1 else 'filings'} worth a look"]
    lines.extend(_digest_line(r, today) for r in rows)
    return "\n".join(lines)


def _digest_line(r, today) -> str:
    """One filing's line of the digest; `today` is the current ET date."""
    name = r["ticker"] or r["company"]
    marker = BRIEFED_MARKER if r["briefed"] else ""
    when = _accepted_label(r["accepted_at"], today)
    return f"{marker}{r['materiality']:.1f}  {name}  {r['event']} ({r['direction']})  {when}{r['url']}"


def _delivered_rows(rows, delivered: tuple[str, ...], now: datetime) -> list:
    """The rows whose digest line arrived whole in the `delivered` messages of a partly sent digest.

    `chunks` splits the digest on line breaks, so a delivered filing's line is a whole line of some
    delivered message. A line too long for one message is spread over several; unless all of them
    went out it matches no delivered line, and the filing stays for the next digest. Lines are counted
    rather than collected in a set, so two filings that print alike aren't both marked for one delivered line.
    """
    today = now.astimezone(ET).date()
    seen = Counter(line for msg in delivered for line in msg.splitlines())
    out = []
    for r in rows:
        line = _digest_line(r, today)
        if seen[line]:
            seen[line] -= 1
            out.append(r)
    return out


def cmd_digest(args, settings, conn) -> int:
    """Print the routed filings no digest has reported yet. They are marked as reported once
    `--send` delivers the digest, or as soon as it is printed with a bare `--mark`.

    `--mark ACC [ACC ...]` prints nothing and marks exactly those filings: the agent sends the digest
    itself and marks what it sent only once the send succeeded. Marking by accession number rather than
    re-querying keeps a filing routed between the two calls from being marked without being sent.

    `--json` claims what it lists for DIGEST_CLAIM_MINUTES, so a second agent turn reading the digest
    before the first one marks it gets only the filings routed since. Every path that sends, marks or
    claims skips live claims and holds the digest lock while it does; a plain print shows everything.
    """
    now = datetime.now(UTC)
    if args.mark:
        if args.send or args.json:
            print("error: --mark with accession numbers only marks; it can't be combined with --send or --json",
                  file=sys.stderr)
            return 2
        return _mark_digested(conn, args.mark, now)
    if not (args.send or args.json or args.mark is not None):
        # A plain print marks and claims nothing, so a second reader can't make it deliver anything twice.
        return _digest(args, conn, now)
    from tape.lock import DigestBusy, digest_lock

    # Held from the query to the mark or claim, so a second reader can't take the rows this one hasn't
    # recorded yet.
    try:
        with digest_lock(settings.db_path):
            return _digest(args, conn, now, claimed_after=now - timedelta(minutes=DIGEST_CLAIM_MINUTES))
    except DigestBusy:
        if args.json:
            # An empty list would read as a quiet day; the agent should try again once the send is done.
            print("error: another tape digest is sending the digest; nothing listed; try again in a minute",
                  file=sys.stderr)
            return 1
        # Not a failure: the filings are going out with the other send, so this run has nothing to do.
        log.warning("digest already being sent by another tape digest; nothing printed or sent")
        return 0


def _digest(args, conn, now: datetime, claimed_after: datetime | None = None) -> int:
    since = (now - timedelta(hours=args.hours)).isoformat()
    rows = db.digest_since(conn, since, None if claimed_after is None else claimed_after.isoformat())
    held = 0 if claimed_after is None else db.held_by_claims(conn, since, claimed_after.isoformat())
    if held:
        # Another turn is sending these. Without saying so, an empty list here reads as a quiet day, and
        # a "nothing material" message would land next to the digest that turn is sending.
        print(f"note: {held} {'filing is' if held == 1 else 'filings are'} being sent by another tape digest; "
              "not listed here", file=sys.stderr)
        if args.send and not rows:
            log.warning("digest not sent: every filing to report is claimed by another tape digest")
            return 0
    if args.json:
        # For the agent, which formats and sends the digest itself and then needs the accession
        # numbers of exactly what it sent to mark them. Claimed before printing, so a second turn
        # reading now can't be handed the same filings.
        with db.transaction(conn):
            db.claim_digest(conn, (r["accession_no"] for r in rows), now.strftime("%Y-%m-%dT%H:%M:%SZ"))
        text = json.dumps([{**dict(r), "briefed": bool(r["briefed"])} for r in rows], indent=2)
    else:
        text = format_digest(rows, None if args.hours == DIGEST_LOOKBACK_HOURS else args.hours, now)
    # Print first so the digest reaches the job log even when delivery fails.
    print(text)
    if args.send:
        import httpx

        from tape.notify import PartialSend, send_telegram

        # A secret read with $(cat file) keeps its trailing newline, and a blank value is as good as unset.
        missing = [k for k in ("TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID") if not os.environ.get(k, "").strip()]
        if missing:
            log.error("digest not sent: %s not set", " and ".join(missing))
            return 1
        try:
            send_telegram(text)
        except PartialSend as e:
            # Mark the filings the chat already has, so the next digest lists only the ones that didn't
            # go out instead of repeating the delivered messages.
            done = _delivered_rows(rows, e.delivered, now)
            if done:
                with db.transaction(conn):
                    db.mark_digested(conn, (r["accession_no"] for r in done), now.strftime("%Y-%m-%dT%H:%M:%SZ"))
            log.error("digest partly sent (%d of %d messages, %d of %d filings marked): "
                      "Telegram request failed: %s", e.sent, e.total, len(done), len(rows), e.__cause__ or e)
            return 1
        except httpx.HTTPError as e:
            # Left unmarked, so the next digest lists them again.
            log.error("digest not sent: Telegram request failed: %s", e)
            return 1
    if args.send or args.mark is not None:
        with db.transaction(conn):
            db.mark_digested(conn, (r["accession_no"] for r in rows), now.strftime("%Y-%m-%dT%H:%M:%SZ"))
    return 0


def _mark_digested(conn, accessions: list[str], now: datetime) -> int:
    accessions = list(dict.fromkeys(accessions))
    with db.transaction(conn):
        routed = db.digest_routed(conn, accessions)
        db.mark_digested(conn, (a for a in accessions if a in routed), now.strftime("%Y-%m-%dT%H:%M:%SZ"))
    unknown = [a for a in accessions if a not in routed]
    for acc in unknown:
        # The agent reads stderr: a mistyped accession number shouldn't pass as marked.
        print(f"error: no filing {acc} routed now or digest; not marked", file=sys.stderr)
    return 1 if unknown else 0


def cmd_stats(args, settings, conn) -> int:
    from tape.lock import is_locked
    from tape.stats import collect, format_stats

    # A backfill can run for hours; while it holds the lock its open run isn't a crash.
    print(format_stats(collect(conn, args.days, digest_window_hours=DIGEST_LOOKBACK_HOURS,
                               run_in_progress=is_locked(settings.db_path),
                               digest_claim_minutes=DIGEST_CLAIM_MINUTES,
                               brief_claim_minutes=BRIEF_CLAIM_MINUTES)))
    return 0


def format_given_up(score_rows, fetch_rows) -> str:
    if not score_rows and not fetch_rows:
        return "nothing given up"
    lines = []
    for kind, rows in (("score", score_rows), ("fetch", fetch_rows)):
        for r in rows:
            lines.append(f"{kind}  {r['accession_no']}  attempts={r['attempts']}  {r['last_attempt_at']}  "
                         f"{db.one_line(r['last_error'])}")
    return "\n".join(lines)


def format_cut(rows) -> list[str]:
    return [f"cut    {r['accession_no']}  accepted {r['accepted_at']}  text cut off at the download deadline"
            for r in rows]


def cmd_retry(args, settings, conn) -> int:
    """List the filings scoring or fetching gave up on, and those stored from a document cut off at the download
    deadline. --score/--fetch put given-up filings back in the queue (only the store changes: the next `tape run`,
    or backfill for fetches, does the actual retrying); --truncated fetches the cut ones again now.
    """
    # The window keeps the unattended morning retry off weeks of history; a filing named by accession number
    # is wanted whenever it was accepted.
    since = None if args.accession is not None else (datetime.now(UTC) - timedelta(days=args.days)).isoformat()
    only = None if args.accession is None else [args.accession]
    if not (args.score or args.fetch or args.truncated):
        score_rows = [r for r in db.given_up(conn) if args.accession in (None, r["accession_no"])]
        fetch_rows = db.fetch_given_up(conn, only)
        cut_rows = db.cut_at_deadline_since(conn, since, only)
        if args.accession is not None and not (score_rows or fetch_rows or cut_rows):
            # "nothing given up" would read as a clean store; other filings may well be given up.
            print(f"error: {args.accession} is not a given-up filing", file=sys.stderr)
            return 1
        lines = [format_given_up(score_rows, fetch_rows)] if score_rows or fetch_rows or not cut_rows else []
        print("\n".join(lines + format_cut(cut_rows)))
        return 0
    if args.truncated:
        return _retry_truncated(args, settings, conn, since, only)
    with db.transaction(conn):
        scores = db.retry_given_up(conn, args.accession) if args.score else 0
        fetches = db.retry_fetch_given_up(conn, args.accession) if args.fetch else 0
    if args.accession is not None and not (scores or fetches):
        # Most likely a typo; the agent reads stderr, so say so rather than report "cleared 0".
        print(f"error: {args.accession} is not a given-up filing; nothing cleared", file=sys.stderr)
        return 1
    parts = [f"{scores} to score" if args.score else "", f"{fetches} to fetch" if args.fetch else ""]
    print(f"cleared {', '.join(p for p in parts if p)}; the next pass retries them")
    return 0


def _retry_truncated(args, settings, conn, since: str | None, only: list[str] | None) -> int:
    """`tape retry --truncated`, which (unlike clearing failures) changes text and scores a pass may be reading,
    so it takes the pipeline lock itself. --score/--fetch alongside it are applied first, under the same lock.
    """
    import httpx

    from tape.edgar import EdgarBlockedError
    from tape.lock import PipelineBusy, pipeline_lock
    from tape.pipeline import refetch_cut

    try:
        with pipeline_lock(settings.db_path):
            with db.transaction(conn):
                scores = db.retry_given_up(conn, args.accession) if args.score else 0
                fetches = db.retry_fetch_given_up(conn, args.accession) if args.fetch else 0
            rows = db.cut_at_deadline_since(conn, since, only)
            if args.accession is not None and not (rows or scores or fetches):
                print(f"error: {args.accession} is not a given-up or deadline-cut filing; nothing done",
                      file=sys.stderr)
                return 1
            if args.score or args.fetch:
                parts = [f"{scores} to score" if args.score else "", f"{fetches} to fetch" if args.fetch else ""]
                print(f"cleared {', '.join(p for p in parts if p)}; the next pass retries them")
            report = refetch_cut(conn, _edgar(settings), settings, rows) if rows else None
    except PipelineBusy:
        print("another tape run or backfill is in progress; nothing re-fetched; try again when it finishes",
              file=sys.stderr)
        return 1
    except EdgarBlockedError as e:
        return _edgar_blocked(e)
    except httpx.HTTPError as e:
        return _edgar_failed(e)
    if report is None:
        # Reached with an accession number only when --score or --fetch cleared it: it isn't deadline-cut.
        print(f"{args.accession} is not deadline-cut; nothing re-fetched" if args.accession is not None
              else f"no deadline-cut filings in the last {args.days} days")
        return 0
    line = f"fetched {report.full} in full (the next pass scores them again); "
    if report.unchanged:
        line += f"{report.unchanged} in full with unchanged text (scores kept); "
    line += f"{report.cut_again} cut off again"
    line += f", {report.failed} failed"
    if report.left:
        line += f", {report.left} not tried (EDGAR looks to be down)"
    print(line)
    return 0


def cmd_evaluate(args, settings, conn) -> int:
    from tape.evaluate import (
        PRICE_LOOKBACK_DAYS,
        NotEnoughOutcomes,
        PricesUnavailable,
        YFinancePrices,
        compute_outcomes,
        evaluate,
        fold_same_day,
        format_report,
        load_frame,
        not_priced,
    )

    if not args.skip_prices:
        missing: dict[date, int] = {}
        no_prices: list[str] = []
        try:
            added = compute_outcomes(conn, YFinancePrices(), lookback_days=args.days or PRICE_LOOKBACK_DAYS,
                                     missing=missing, no_prices=no_prices)
        except PricesUnavailable as e:
            # Unpriced filings stay eligible for later runs, so carry on with what's stored: a Yahoo
            # outage shouldn't also stop the report and the `&& tape dashboard` that follows.
            log.warning("price download failed: %s", e)
            print("prices unavailable; no outcomes added")
        else:
            print(f"outcomes added: {added}")
            if no_prices:
                print(_no_prices_text(no_prices))
            # A session with no market close never heals if NYSE was in fact shut, and its filings
            # would age out of the lookback unpriced without anyone hearing about it.
            for day, waiting in sorted(missing.items()):
                print(f"no market close for {day} ({waiting} {'filing' if waiting == 1 else 'filings'} waiting); "
                      "if NYSE was closed that day, add it to NYSE_UNSCHEDULED_CLOSURES")
    # The outcome is a company's move on a day, so the sample is company-days rather than filings.
    frame, folded = fold_same_day(load_frame(conn))
    try:
        report = evaluate(frame)
    except NotEnoughOutcomes as e:
        # Normal for the first weeks after deploy. Exit 0 so `tape evaluate && tape dashboard` still
        # refreshes the dashboard, and leave any earlier report in place rather than overwrite it.
        print(f"not enough outcomes to evaluate yet: {e.have} of {e.need}; report not written")
        return 0
    # Filings that never got an outcome aren't in the metrics; say how many so a skewed sample shows.
    report.unpriced, report.no_ticker = not_priced(conn)
    report.same_day_folded = folded
    print(format_report(report))
    try:
        write_atomic(Path(args.out), report.to_json())
    except OSError as e:
        # Outcomes added above are already stored; only the report file is missing.
        return _write_failed(args.out, e)
    return 0


def _no_prices_text(tickers: list[str], shown: int = 10) -> str:
    """One line naming the tickers Yahoo returned nothing for, in place of yfinance's per-ticker errors."""
    names = ", ".join(tickers[:shown])
    if len(tickers) > shown:
        names += f" and {len(tickers) - shown} more"
    return f"Yahoo had no prices for {len(tickers)} {'ticker' if len(tickers) == 1 else 'tickers'}: {names}"


def cmd_dashboard(args, settings, conn) -> int:
    from tape.dashboard import write

    try:
        out = write(conn, Path(args.out), Path(args.report))
    except OSError as e:
        return _write_failed(args.out, e)
    print(f"wrote {out}")
    return 0


def _write_failed(path: str, e: OSError) -> int:
    """Report an output file that couldn't be written (a full disk, a folder or file in the way) in one line.
    The nightly job's stderr is read by the agent, and a traceback would make "disk full" look like a bug;
    the traceback stays in the log under -v. Any file already at the path is left as it was.
    """
    log.info("could not write %s", path, exc_info=e)
    print(f"error: could not write {path}: {e.strerror or e}", file=sys.stderr)
    return 1


# The longest window any command accepts. Every window becomes a timedelta subtracted from now, and one
# reaching before year 1 raised OverflowError with a traceback; a century is far beyond any real use.
MAX_WINDOW_DAYS = 36_525
MAX_WINDOW_HOURS = MAX_WINDOW_DAYS * 24


def _positive_int(value: str, maximum: int | None = None) -> int:
    try:
        n = int(value)
    except ValueError:
        # Left to argparse, this reads "invalid _positive_int value", naming the helper instead of the problem.
        raise argparse.ArgumentTypeError(f"expected a whole number, got {value!r}") from None
    if n < 1:
        raise argparse.ArgumentTypeError("must be at least 1")
    if maximum is not None and n > maximum:
        raise argparse.ArgumentTypeError(f"must be at most {maximum}, got {n}")
    return n


def _days(value: str) -> int:
    return _positive_int(value, MAX_WINDOW_DAYS)


def _hours(value: str) -> int:
    return _positive_int(value, MAX_WINDOW_HOURS)


_ACCESSION = re.compile(r"(\d{10})-?(\d{2})-?(\d{6})")


def _accession(value: str) -> str:
    """An accession number in the dashed form the store uses. EDGAR's folder URLs drop the dashes, and a
    pasted argument often brings a trailing newline; left as typed, either reads as an unknown filing.
    """
    m = _ACCESSION.fullmatch(value.strip())
    if m is None:
        raise argparse.ArgumentTypeError(f"expected an accession number like 0000320193-26-000101, got {value!r}")
    return "-".join(m.groups())


def _out_file(value: str) -> str:
    """An --out path that names a file. A folder path ("out/", ".", "/") would only fail at the final rename,
    after the work was done, and "/" makes write_atomic's temp-file name raise ValueError instead.
    """
    if not value.strip() or value.endswith(("/", os.sep)) or Path(value).name in ("", ".", ".."):
        raise argparse.ArgumentTypeError(f"expected a file path, got {value!r}")
    return value


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="tape", description="SEC 8-K watcher scored by Jev")
    p.add_argument("-v", "--verbose", action="store_true")
    sub = p.add_subparsers(dest="command", required=True)
    # creates_store: only these commands may create a missing database. To the others an empty store
    # would look just like a quiet day, so a wrong TAPE_DB_PATH has to be an error (see main).
    sub.add_parser("init", help="create the SQLite store").set_defaults(fn=cmd_init, creates_store=True)
    # busy_exit: these commands take the pipeline lock, and this is their status if it's held.
    # A scheduled run that finds a backfill going is a quiet pass (0); a backfill someone started
    # by hand that didn't run should say so (1).
    r = sub.add_parser("run", help="one pass: ingest, score, route")
    r.set_defaults(fn=cmd_run, busy_exit=0, creates_store=True)
    b = sub.add_parser("backfill", help="ingest and score past days' filings (weekends skipped)")
    b.add_argument("--days", type=_days, default=90,
                   help="calendar days to read back from yesterday; weekends are skipped, so 90 days "
                        "is about 64 business days (default 90)")
    b.set_defaults(fn=cmd_backfill, busy_exit=1, creates_store=True)
    rr = sub.add_parser("reroute", help="re-apply thresholds to stored scores")
    rr.add_argument("--dry-run", action="store_true",
                    help="show which filings would change route without writing anything")
    # Reroute rewrites routes a running pass is also writing; --dry-run writes nothing, so it skips the lock.
    rr.set_defaults(fn=cmd_reroute, busy_exit=1, busy_note="nothing rerouted; try again when it finishes")
    pe = sub.add_parser("pending", help="recent filings waiting for a brief (JSON)")
    pe.add_argument("--max-age-hours", type=_hours, default=24,
                    help="skip filings EDGAR accepted longer ago than this (default 24)")
    pe.add_argument("--claim", action="store_true",
                    help=f"hold what is listed for {BRIEF_CLAIM_MINUTES} minutes so another turn skips it "
                         "(for the agent)")
    pe.add_argument("--limit", type=_positive_int, default=None,
                    help="list (and claim) only the N most material; the rest are counted on a note: line")
    pe.set_defaults(fn=cmd_pending)
    br = sub.add_parser("brief", help="save a brief written by the agent")
    br.add_argument("accession_no", type=_accession)
    br.add_argument("--text", help="brief text; read from stdin if omitted")
    br.add_argument("--replace", action="store_true",
                    help="correct a brief already saved; keeps the time the first one was sent")
    br.set_defaults(fn=cmd_brief)
    d = sub.add_parser("digest", help="print the digest of recent material filings")
    d.add_argument("--hours", type=_hours, default=DIGEST_LOOKBACK_HOURS,
                   help="only filings accepted in the last N hours (default %(default)s, so filings routed "
                        "late on a Friday or before a holiday still make the next digest)")
    out = d.add_mutually_exclusive_group()
    out.add_argument("--send", action="store_true",
                     help="also send via Telegram Bot API, and mark the filings reported if it goes out")
    out.add_argument("--json", action="store_true",
                     help="print the digest's filings as JSON, in digest order, instead of the text")
    d.add_argument("--mark", nargs="*", metavar="ACC", type=_accession,
                   help="with accession numbers: print nothing and mark just those filings reported, once "
                        "the agent has sent them; bare: mark the printed filings reported")
    d.set_defaults(fn=cmd_digest)
    st = sub.add_parser("stats", help="filings, scores, routes and Jev spend per day")
    st.add_argument("--days", type=_days, default=7)
    st.set_defaults(fn=cmd_stats)
    rt = sub.add_parser("retry", help="list filings Tape gave up on, or clear them to be retried")
    rt.add_argument("--score", action="store_true", help="clear filings scoring gave up on")
    rt.add_argument("--fetch", action="store_true", help="clear filings fetching gave up on")
    rt.add_argument("--truncated", action="store_true",
                    help="fetch again the filings stored from a document cut off at the download deadline; one "
                         "that comes back whole is scored again by the next pass, unless it was already reported")
    rt.add_argument("--days", type=_days, default=7,
                    help="how far back to look for deadline-cut filings, by acceptance time (default 7); "
                         "a filing named with --accession is found however old it is")
    rt.add_argument("--accession", type=_accession, help="only this accession number")
    rt.set_defaults(fn=cmd_retry)
    e = sub.add_parser("evaluate", help="pull prices, compute abnormal returns, compare to baselines")
    e.add_argument("--skip-prices", action="store_true", help="use outcomes already stored")
    # Default lives in tape.evaluate; importing it here would load pandas for every command.
    e.add_argument("--days", type=_days, default=None,
                   help="price filings accepted in the last N days (default 30; "
                        "raise it once after a backfill)")
    e.add_argument("--out", type=_out_file, default="out/eval.json")
    e.set_defaults(fn=cmd_evaluate)
    ds = sub.add_parser("dashboard", help="write the static HTML dashboard")
    ds.add_argument("--out", type=_out_file, default="out/dashboard.html")
    ds.add_argument("--report", default="out/eval.json")
    ds.set_defaults(fn=cmd_dashboard)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    # At INFO httpx logs every request URL, and the Telegram token is part of the URL.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    # yfinance logs an ERROR for every ticker Yahoo doesn't carry, and an unpriceable filing is retried
    # nightly for PRICE_LOOKBACK_DAYS. tape evaluate names those tickers in one line instead, and
    # a failed download still reaches the log as PricesUnavailable.
    logging.getLogger("yfinance").setLevel(logging.CRITICAL)
    try:
        settings = Settings.from_env()
        conn = db.connect(settings.db_path, create=getattr(args, "creates_store", False))
        try:
            busy_exit = getattr(args, "busy_exit", None)
            if busy_exit is None or getattr(args, "dry_run", False):
                return args.fn(args, settings, conn)
            return _run_locked(args, settings, conn, busy_exit)
        finally:
            db.close(conn)
    except ConfigError as e:
        # A typo in a workspace secret isn't a bug in the code, so it doesn't get a traceback unless asked.
        logging.getLogger(__name__).info("configuration error", exc_info=True)
        print(f"error: {e}", file=sys.stderr)
        return 2
    except db.StoreNotFound as e:
        print(f"error: no Tape store at {e}; check TAPE_DB_PATH, or run tape init to create one", file=sys.stderr)
        return 2
    except db.StoreTooNew as e:
        # Usually a rolled-back deploy: the newer Tape already migrated the store, and this one can't read it.
        print(f"error: the Tape store at {settings.db_path} has schema version {e.version}, newer than this "
              f"Tape knows ({e.known}); upgrade Tape to use it", file=sys.stderr)
        return 2


def _run_locked(args, settings, conn, busy_exit: int) -> int:
    """Run a pipeline command under the pipeline lock, so an overlapping run or backfill doesn't
    fetch and score (and pay Jev for) the same filings twice, and a reroute can't leave a running
    pass storing routes from the old thresholds or hold the store long enough to fail its writes."""
    from tape.lock import PipelineBusy, pipeline_lock

    try:
        with pipeline_lock(settings.db_path):
            return args.fn(args, settings, conn)
    except PipelineBusy:
        note = getattr(args, "busy_note", "skipping this pass")
        print(f"another tape run or backfill is in progress; {note}", file=sys.stderr)
        return busy_exit


if __name__ == "__main__":
    raise SystemExit(main())
