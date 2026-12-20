from datetime import UTC, date, datetime, timedelta
from zoneinfo import ZoneInfo

import pytest

from tape import db
from tape.stats import (
    FILINGS_SQL,
    LAST_ERROR_SQL,
    LAST_PASS_SQL,
    NEWEST_RUN_SQL,
    RUNS_SQL,
    SPEND_SQL,
    STALE_AFTER,
    collect,
    describe_age,
    format_stats,
    pass_is_stale,
    scheduled_time_between,
)
from tests.conftest import make_filing, make_score

TODAY = date(2026, 10, 16)
ET = ZoneInfo("America/New_York")


def _add(conn, n, accepted_at, *, score=None, route=None, cost=None, scored_at="2026-10-16T12:00:00Z",
         truncated=False, cut_at_deadline=False):
    f = make_filing(n, accepted_at=accepted_at, truncated=truncated or cut_at_deadline,
                    cut_at_deadline=cut_at_deadline)
    db.upsert_filing(conn, f)
    if score is not None:
        db.upsert_score(conn, make_score(f.accession_no, score, cost_usd=cost))
        conn.execute("UPDATE scores SET scored_at = ? WHERE accession_no = ?", (scored_at, f.accession_no))
    if route:
        db.set_route(conn, f.accession_no, route)
    conn.commit()


def test_buckets_by_eastern_day_and_counts_routes(conn):
    _add(conn, 1, "2026-10-16T10:30:00-04:00", score=4.5, route="now", cost=0.01)
    _add(conn, 2, "2026-10-16T10:00:00-04:00", score=2.0, route="log", cost=0.02)
    _add(conn, 3, "2026-10-16T11:00:00-04:00")  # ingested, not scored yet
    # 01:30 UTC on the 16th is still the evening of the 15th in New York.
    _add(conn, 4, "2026-10-16T01:30:00+00:00", score=3.5, route="digest", cost=0.03)

    s = collect(conn, days=2, today=TODAY)

    assert [d.day for d in s.days] == [date(2026, 10, 15), TODAY]
    prev, cur = s.days
    assert (prev.filings, prev.scored, prev.routes["digest"]) == (1, 1, 1)
    assert (cur.filings, cur.scored) == (3, 2)
    assert cur.routes == {"now": 1, "digest": 0, "log": 1}
    assert cur.cost_usd == pytest.approx(0.03)


def test_empty_days_are_listed_and_old_filings_ignored(conn):
    _add(conn, 1, "2026-10-01T10:00:00-04:00", score=3.0, cost=0.5)

    s = collect(conn, days=7, today=TODAY)

    assert len(s.days) == 7
    assert all(d.filings == 0 for d in s.days)


def test_spend_follows_scored_at_not_filing_day(conn):
    # A backfill scores a month-old filing today: it costs money this week even though the filing is old.
    _add(conn, 1, "2026-09-01T10:00:00-04:00", score=3.0, cost=0.5, scored_at="2026-10-16T14:00:00Z")
    _add(conn, 2, "2026-09-02T10:00:00-04:00", score=3.0, cost=0.7, scored_at="2026-09-02T15:00:00Z")

    s = collect(conn, days=7, today=TODAY)

    assert s.calls == 1
    assert s.spend_usd == pytest.approx(0.5)


def test_scores_without_a_cost_are_counted_not_summed(conn):
    _add(conn, 1, "2026-10-16T10:30:00-04:00", score=4.5, cost=0.01)
    _add(conn, 2, "2026-10-16T10:00:00-04:00", score=2.0, cost=None)
    _add(conn, 3, "2026-10-16T10:30:00-04:00", score=2.0, cost=None)

    s = collect(conn, days=7, today=TODAY)

    assert (s.calls, s.cost_unknown) == (3, 2)
    assert s.spend_usd == pytest.approx(0.01)
    assert "Jev spend in window: $0.01 over 3 calls (cost unknown for 2 score(s))" in format_stats(s).splitlines()


def test_rejects_non_positive_window(conn):
    with pytest.raises(ValueError):
        collect(conn, days=0, today=TODAY)


def test_format_stats(conn):
    _add(conn, 1, "2026-10-16T10:30:00-04:00", score=4.5, route="now", cost=0.01)

    out = format_stats(collect(conn, days=2, today=TODAY))

    lines = out.splitlines()
    assert lines[0].split() == ["day", "filings", "scored", "now", "digest", "log", "cost"]
    assert lines[2].split() == ["2026-10-16", "1", "1", "1", "0", "0", "$0.01"]
    assert lines[3].split() == ["total", "1", "1", "1", "0", "0"]
    assert lines[4:] == ["Jev spend in window: $0.01 over 1 calls", "Last pass started never",
                         "No pipeline runs in window (is the scheduled job still running?)"]
    assert collect(conn, days=2, today=TODAY).cost_unknown == 0


def test_format_stats_totals_each_route_across_days(conn):
    _add(conn, 1, "2026-10-15T09:30:00-04:00", score=4.5, route="now", cost=0.01)
    _add(conn, 2, "2026-10-16T10:30:00-04:00", score=4.6, route="now", cost=0.01)
    _add(conn, 3, "2026-10-16T10:00:00-04:00", score=3.5, route="digest", cost=0.01)
    _add(conn, 4, "2026-10-16T11:00:00-04:00", score=1.0, route="log", cost=0.01)
    _add(conn, 5, "2026-10-16T12:00:00-04:00")  # unscored: counted as a filing, no route

    lines = format_stats(collect(conn, days=2, today=TODAY)).splitlines()

    header, total = lines[0], lines[3]
    assert total.split() == ["total", "5", "4", "2", "1", "1"]
    # Each total sits right-aligned under its column header, like the per-day rows above it.
    for col, value in [("now", "2"), ("digest", "1"), ("log", "1")]:
        end = header.index(col) + len(col)
        assert total[:end].rstrip().endswith(value)
        assert lines[2][:end].rstrip()[-1].isdigit()


def test_counts_deadline_cuts_and_size_cuts_in_the_window_separately(conn):
    _add(conn, 1, "2026-10-16T10:30:00-04:00", score=3.0, cut_at_deadline=True)
    _add(conn, 2, "2026-10-15T16:05:00-04:00", cut_at_deadline=True)
    _add(conn, 3, "2026-10-15T16:10:00-04:00", truncated=True)
    _add(conn, 4, "2026-10-16T11:00:00-04:00", score=2.0)
    _add(conn, 5, "2026-10-01T10:00:00-04:00", cut_at_deadline=True)  # before the window

    s = collect(conn, days=2, today=TODAY)
    assert (s.truncated, s.cut_at_deadline) == (3, 2)
    out = format_stats(s)
    assert ("2 filing(s) in window have text cut off at the download deadline because EDGAR was slow "
            "(tape retry lists them; tape retry --truncated fetches them again)") in out
    assert "1 filing(s) in window have text from a document over the size cap" in out


def test_only_size_cuts_get_no_retry_hint(conn):
    _add(conn, 1, "2026-10-16T10:30:00-04:00", truncated=True)
    out = format_stats(collect(conn, days=2, today=TODAY))
    assert "1 filing(s) in window have text from a document over the size cap" in out
    assert "download deadline" not in out and "--truncated" not in out


def test_only_deadline_cuts_get_no_size_cap_line(conn):
    _add(conn, 1, "2026-10-16T10:30:00-04:00", cut_at_deadline=True)
    out = format_stats(collect(conn, days=2, today=TODAY))
    assert "1 filing(s) in window have text cut off at the download deadline" in out
    assert "size cap" not in out


def test_a_deadline_cut_fetched_again_in_full_is_no_longer_counted(conn):
    _add(conn, 1, "2026-10-16T10:30:00-04:00", score=3.0, cut_at_deadline=True)
    full = make_filing(1, accepted_at="2026-10-16T10:30:00-04:00", clean_text="The whole release.")
    assert db.replace_cut_text(conn, full) == "full"
    conn.commit()

    s = collect(conn, days=2, today=TODAY)
    assert (s.truncated, s.cut_at_deadline) == (0, 0)
    assert "cut off" not in format_stats(s) and "size cap" not in format_stats(s)


def test_format_stats_omits_cut_off_line_when_nothing_was_cut(conn):
    _add(conn, 1, "2026-10-16T10:30:00-04:00", score=3.0)
    out = format_stats(collect(conn, days=2, today=TODAY))
    assert "cut off" not in out and "size cap" not in out


def test_counts_filings_scoring_gave_up_on(conn):
    _add(conn, 1, "2026-09-01T09:30:00-04:00")  # outside the window: still counted, it needs a look
    _add(conn, 2, "2026-10-16T10:30:00-04:00")
    stuck = make_filing(1).accession_no
    for _ in range(db.MAX_SCORE_ATTEMPTS):
        db.record_score_failure(conn, stuck, "RuntimeError: boom")
    db.record_score_failure(conn, make_filing(2).accession_no, "ReadTimeout: slow")  # still being retried

    s = collect(conn, days=2, today=TODAY)
    assert s.given_up == 1
    line = format_stats(s).splitlines()[-1]
    assert line.startswith("Gave up scoring 1 filing(s) after 3 failed attempts")
    assert line.endswith("tape retry --score retries them)")


def test_format_stats_omits_given_up_line_when_there_are_none(conn):
    assert "Gave up" not in format_stats(collect(conn, days=1, today=TODAY))


def test_counts_filings_fetching_gave_up_on(conn):
    for _ in range(db.MAX_FETCH_ATTEMPTS):
        db.record_fetch_failure(conn, "0000000001-26-000009", "EmptyFilingError: no text")
    db.record_fetch_failure(conn, "0000000001-26-000010", "ReadTimeout: slow")  # still being retried

    s = collect(conn, days=1, today=TODAY)
    assert (s.given_up, s.fetch_given_up) == (0, 1)
    out = format_stats(s)
    assert out.splitlines()[-1].startswith("Gave up fetching 1 filing(s) after 3 failed attempts")
    assert out.splitlines()[-1].endswith("tape retry --fetch retries them)")
    assert "Gave up scoring" not in out


def test_counts_runs_edgar_blocked_in_the_window(conn):
    for started_at, blocked in [("2026-10-16T14:00:00Z", True), ("2026-10-16T14:05:00Z", False),
                                ("2026-10-16T14:10:00Z", True), ("2026-10-01T14:00:00Z", True)]:
        db.finish_run(conn, db.start_run(conn, "pass", started_at=started_at), blocked=blocked)

    s = collect(conn, days=2, today=TODAY)
    assert (s.runs, s.blocked_runs) == (3, 2)
    assert "EDGAR rate-limited 2 of 3 runs in window" in format_stats(s).splitlines()


def test_format_stats_omits_blocked_line_when_nothing_was_blocked(conn):
    db.finish_run(conn, db.start_run(conn, "pass", started_at="2026-10-16T14:00:00Z"))
    assert "rate-limited" not in format_stats(collect(conn, days=1, today=TODAY))


def test_counts_runs_edgar_failed_to_serve_filings_to(conn):
    for started_at, outage in [("2026-10-16T14:00:00Z", True), ("2026-10-16T14:05:00Z", False),
                               ("2026-10-01T14:00:00Z", True)]:
        db.finish_run(conn, db.start_run(conn, "pass", started_at=started_at), outage=outage)

    s = collect(conn, days=2, today=TODAY)
    assert (s.runs, s.outage_runs) == (2, 1)
    assert "EDGAR failed to serve filings to 1 of 2 runs in window" in format_stats(s).splitlines()


def test_format_stats_omits_outage_line_without_outages(conn):
    db.finish_run(conn, db.start_run(conn, "pass", started_at="2026-10-16T14:00:00Z"))
    assert "failed to serve" not in format_stats(collect(conn, days=1, today=TODAY))


def test_spend_query_seeks_on_the_scored_at_index(conn):
    window = ("2026-10-01T00:00:00+00:00", "2026-10-08T00:00:00+00:00")
    plan = " ".join(r["detail"] for r in conn.execute("EXPLAIN QUERY PLAN " + SPEND_SQL, window))
    assert "USING INDEX idx_scores_scored_jd" in plan


def _plan(conn, sql, params=()):
    return " ".join(r["detail"] for r in conn.execute("EXPLAIN QUERY PLAN " + sql, params))


def test_filings_query_seeks_on_the_accepted_at_index(conn):
    # filings is the largest table and every `tape stats` reads a window of it: a scan here would only show
    # up as stats getting slow once a year of filings is stored.
    plan = _plan(conn, FILINGS_SQL, ("2026-10-01T00:00:00+00:00", "2026-10-08T00:00:00+00:00"))
    assert "SEARCH f USING INDEX idx_filings_accepted_jd" in plan
    assert "SCAN f" not in plan
    # The joins look each filing up by key rather than scanning scores or briefs per row.
    assert "SCAN s" not in plan and "SCAN b" not in plan


@pytest.mark.parametrize("sql", [RUNS_SQL, LAST_ERROR_SQL], ids=["runs", "last_error"])
def test_run_window_queries_seek_on_the_started_at_index(conn, sql):
    window = ("2026-10-01T00:00:00+00:00", "2026-10-08T00:00:00+00:00")
    params = ("2026-10-08T00:00:00+00:00", *window) if sql is RUNS_SQL else window
    plan = _plan(conn, sql, params)
    assert "SEARCH runs USING INDEX idx_runs_started_jd" in plan
    assert "TEMP B-TREE" not in plan


def test_last_pass_query_walks_the_started_at_index_instead_of_sorting(conn):
    plan = _plan(conn, LAST_PASS_SQL)
    assert "USING INDEX idx_runs_started_jd" in plan
    assert "TEMP B-TREE" not in plan


def test_last_pass_skips_a_newer_backfill(conn):
    db.finish_run(conn, db.start_run(conn, "pass", started_at="2026-10-16T14:00:00Z"))
    db.finish_run(conn, db.start_run(conn, "backfill", started_at="2026-10-16T15:00:00Z"))
    # A later instant whose text sorts first: the index orders by instant, not text.
    db.finish_run(conn, db.start_run(conn, "pass", started_at="2026-10-16T10:30:00-04:00"))
    assert conn.execute(LAST_PASS_SQL).fetchone()["started_at"] == "2026-10-16T10:30:00-04:00"


def test_counts_runs_that_found_a_feed_gap(conn):
    for started_at, gap in [("2026-10-16T14:00:00Z", True), ("2026-10-16T14:05:00Z", False)]:
        db.finish_run(conn, db.start_run(conn, "pass", started_at=started_at), feed_gap=gap)
    s = collect(conn, days=1, today=date(2026, 10, 16))
    assert (s.runs, s.feed_gap_runs) == (2, 1)
    assert "Feed may have dropped filings before 1 of 2 runs in window" in format_stats(s)


def test_counts_missing_daily_indexes_in_the_window(conn):
    for started_at, missing in [("2026-10-16T10:30:00Z", 2), ("2026-10-15T10:30:00Z", 1), ("2026-10-01T10:30:00Z", 5)]:
        db.finish_run(conn, db.start_run(conn, "backfill", started_at=started_at), missing_days=missing)
    s = collect(conn, days=2, today=TODAY)
    assert s.missing_index_days == 3
    assert "Backfills found no daily index 3 time(s) in window" in format_stats(s)


def test_format_stats_omits_missing_index_line_when_none_were_missing(conn):
    db.finish_run(conn, db.start_run(conn, "backfill", started_at="2026-10-16T10:30:00Z"))
    assert "no daily index" not in format_stats(collect(conn, days=1, today=TODAY))


def test_format_stats_omits_feed_gap_line_without_gaps(conn):
    db.finish_run(conn, db.start_run(conn, "pass", started_at="2026-10-16T14:00:00Z"))
    assert "Feed may have" not in format_stats(collect(conn, days=1, today=date(2026, 10, 16)))


NOW = datetime(2026, 10, 16, 20, 0, tzinfo=UTC)


def _routed(conn, n, accepted_at, route="digest", digested_at=None, scored_at=None):
    # By default scored a few minutes after acceptance, as a scheduled pass does.
    if scored_at is None:
        scored_at = (datetime.fromisoformat(accepted_at) + timedelta(minutes=5)).astimezone(UTC).isoformat()
    _add(conn, n, accepted_at, score=3.5, route=route, scored_at=scored_at)
    if digested_at:
        db.mark_digested(conn, [make_filing(n).accession_no], digested_at)
        conn.commit()


def test_no_undigested_line_when_every_routed_filing_was_reported(conn):
    _routed(conn, 1, "2026-10-16T10:30:00-04:00", digested_at="2026-10-16T22:00:00Z")
    _add(conn, 2, "2026-10-16T10:00:00-04:00", score=2.0, route="log")  # log routes are never digested

    s = collect(conn, days=1, today=TODAY, digest_window_hours=120, now=NOW)

    assert (s.undigested, s.undigested_expired) == (0, 0)
    assert "digest" not in format_stats(s).splitlines()[-1]


def test_counts_undigested_filings_inside_the_digest_window(conn):
    _routed(conn, 1, "2026-10-16T10:30:00-04:00", route="now")
    _routed(conn, 2, "2026-10-12T09:30:00-04:00")  # 4 days back: still inside 120h

    s = collect(conn, days=1, today=TODAY, digest_window_hours=120, now=NOW)

    assert (s.undigested, s.undigested_expired) == (2, 0)
    assert format_stats(s).splitlines()[-1] == "2 routed filing(s) not yet in a digest"


def test_reports_undigested_filings_past_the_digest_window(conn):
    _routed(conn, 1, "2026-10-16T10:30:00-04:00")
    _routed(conn, 2, "2026-10-09T09:30:00-04:00")  # a week back: the digest will never list it
    _routed(conn, 3, "2026-10-01T09:30:00-04:00", route="now")
    _routed(conn, 4, "2026-10-01T10:00:00-04:00", digested_at="2026-10-01T22:00:00Z")

    s = collect(conn, days=1, today=TODAY, digest_window_hours=120, now=NOW)

    assert (s.undigested, s.undigested_expired) == (1, 2)
    assert format_stats(s).splitlines()[-1] == (
        "3 routed filing(s) not yet in a digest; 2 older than the 120h digest window will not be reported "
        "(tape digest --hours N catches up)"
    )
    # The inside count is exactly what the next digest lists.
    cutoff = (NOW - timedelta(hours=120)).isoformat()
    assert len(db.digest_since(conn, cutoff)) == s.undigested


def test_backfilled_filings_past_the_digest_window_are_not_reported_as_dropped(conn):
    # A backfill run today routes filings from weeks ago: history, which no digest was meant to list.
    _routed(conn, 1, "2026-09-01T09:30:00-04:00", scored_at="2026-10-16T14:00:00Z")
    _routed(conn, 2, "2026-10-01T16:05:00-04:00", route="now", scored_at="2026-10-16T14:01:00Z")

    s = collect(conn, days=1, today=TODAY, digest_window_hours=120, now=NOW)

    assert (s.undigested, s.undigested_expired) == (0, 0)
    assert "digest" not in format_stats(s).splitlines()[-1]


def test_filing_routed_by_a_pass_during_a_digest_outage_is_still_reported(conn):
    # Scored minutes after acceptance, a week ago; the digests since then never ran.
    _routed(conn, 1, "2026-10-09T09:30:00-04:00")
    # Backfilled today: inside the window, so the next digest lists it and it counts as undigested.
    _routed(conn, 2, "2026-10-14T09:30:00-04:00", scored_at="2026-10-16T14:00:00Z")
    # Backfilled today but older than the window: not counted.
    _routed(conn, 3, "2026-10-05T09:30:00-04:00", scored_at="2026-10-16T14:00:00Z")

    s = collect(conn, days=1, today=TODAY, digest_window_hours=120, now=NOW)

    assert (s.undigested, s.undigested_expired) == (1, 1)


def test_filing_scored_just_inside_the_window_counts_as_dropped(conn):
    # Jev was down for most of the window, but the filing was routed while a digest could still list it.
    _routed(conn, 1, "2026-10-09T09:30:00-04:00", scored_at="2026-10-14T13:00:00Z")  # 119.5h after
    _routed(conn, 2, "2026-10-09T09:30:00-04:00", scored_at="2026-10-14T14:00:00Z")  # 120.5h after

    s = collect(conn, days=1, today=TODAY, digest_window_hours=120, now=NOW)

    assert (s.undigested, s.undigested_expired) == (0, 1)


def test_undigested_counts_are_skipped_without_a_digest_window(conn):
    _routed(conn, 1, "2026-10-01T09:30:00-04:00")

    s = collect(conn, days=1, today=TODAY)

    assert (s.undigested, s.undigested_expired) == (0, 0)


def _claim(conn, n, claimed_at):
    db.claim_digest(conn, [make_filing(n).accession_no], claimed_at.isoformat())
    conn.commit()


def test_expired_unmarked_digest_claims_are_counted_apart_from_the_backlog(conn):
    for n in (1, 2, 3, 4):
        _routed(conn, n, "2026-10-16T10:30:00-04:00")
    _claim(conn, 1, NOW - timedelta(minutes=11))  # claimed, expired, never marked
    _claim(conn, 2, NOW - timedelta(minutes=9))   # a turn is still sending it
    _claim(conn, 3, NOW - timedelta(minutes=11))
    db.mark_digested(conn, [make_filing(3).accession_no], NOW.isoformat())  # claimed and marked
    conn.commit()
    # Filing 4 was never claimed: an ordinary backlog.

    s = collect(conn, days=1, today=TODAY, digest_window_hours=120, now=NOW, digest_claim_minutes=10)

    assert s.unmarked_claims == 1
    assert s.undigested == 3
    assert format_stats(s).splitlines()[-1] == (
        "1 filing(s) handed to the agent's digest but never marked; check that the digest task runs "
        "tape digest --mark"
    )


def test_no_unmarked_claims_line_without_stale_claims_or_a_claim_window(conn):
    _routed(conn, 1, "2026-10-16T10:30:00-04:00")
    _claim(conn, 1, NOW - timedelta(minutes=11))

    s = collect(conn, days=1, today=TODAY, digest_window_hours=120, now=NOW)
    assert s.unmarked_claims == 0
    assert "never marked" not in format_stats(s)

    s = collect(conn, days=1, today=TODAY, digest_window_hours=120, now=NOW, digest_claim_minutes=15)
    assert s.unmarked_claims == 0
    assert "never marked" not in format_stats(s)


def test_an_unmarked_claim_on_an_old_filing_is_still_counted(conn):
    # Past the digest window, but the reader did hand it out: the mark is what's missing.
    _routed(conn, 1, "2026-09-01T10:30:00-04:00")
    _claim(conn, 1, NOW - timedelta(hours=2))

    s = collect(conn, days=1, today=TODAY, digest_window_hours=120, now=NOW, digest_claim_minutes=10)

    assert s.unmarked_claims == 1


def _claim_brief(conn, n, claimed_at):
    db.claim_briefs(conn, [make_filing(n).accession_no], claimed_at.isoformat())
    conn.commit()


def test_expired_brief_claims_without_a_brief_are_counted(conn):
    for n in (1, 2, 3, 4):
        _routed(conn, n, "2026-10-16T10:30:00-04:00", route="now")
    _claim_brief(conn, 1, NOW - timedelta(minutes=11))  # claimed, expired, never saved
    _claim_brief(conn, 2, NOW - timedelta(minutes=9))   # a turn is still briefing it
    _claim_brief(conn, 3, NOW - timedelta(minutes=11))
    db.save_brief(conn, make_filing(3).accession_no, "Example Corp raised guidance.", NOW.isoformat())
    conn.commit()
    # Filing 4 was never claimed: just waiting for the next turn.

    s = collect(conn, days=1, today=TODAY, now=NOW, brief_claim_minutes=10)

    assert s.unsaved_brief_claims == 1
    assert format_stats(s).splitlines()[-1] == (
        "1 filing(s) handed to the agent to brief but no brief saved; check that each brief sent is saved "
        "with tape brief"
    )


def test_no_unsaved_brief_claims_line_without_a_claim_window(conn):
    _routed(conn, 1, "2026-10-16T10:30:00-04:00", route="now")
    _claim_brief(conn, 1, NOW - timedelta(minutes=11))

    s = collect(conn, days=1, today=TODAY, now=NOW)
    assert s.unsaved_brief_claims == 0
    assert "no brief saved" not in format_stats(s)


def test_last_pass_is_never_without_any_pass(conn):
    # A backfill is run by hand, so it says nothing about whether the schedule is firing.
    db.finish_run(conn, db.start_run(conn, "backfill", started_at="2026-10-16T10:30:00Z"))
    s = collect(conn, days=1, today=TODAY)
    assert s.last_pass_at is None
    assert "Last pass started never" in format_stats(s).splitlines()


def test_last_pass_is_the_latest_pass_in_eastern_time(conn):
    for started_at in ["2026-10-16T13:55:00Z", "2026-10-16T14:05:00Z", "2026-10-16T14:00:00Z"]:
        db.finish_run(conn, db.start_run(conn, "pass", started_at=started_at))
    db.finish_run(conn, db.start_run(conn, "backfill", started_at="2026-10-16T20:00:00Z"))
    s = collect(conn, days=1, today=TODAY, now=datetime(2026, 10, 16, 14, 30, tzinfo=UTC))
    assert s.last_pass_at == datetime(2026, 10, 16, 14, 5, tzinfo=UTC)
    assert "Last pass started 2026-10-16 10:05 ET" in format_stats(s).splitlines()


def test_last_pass_is_reported_even_when_it_is_older_than_the_window(conn):
    db.finish_run(conn, db.start_run(conn, "pass", started_at="2026-10-01T14:00:00Z"))
    s = collect(conn, days=7, today=TODAY, now=datetime(2026, 10, 16, 14, 0, tzinfo=UTC))
    assert s.runs == 0
    lines = format_stats(s).splitlines()
    assert ("Last pass started 2026-10-01 10:00 ET, 15 days ago; if that isn't a weekend or holiday, check that "
            "the scheduled job is still running") in lines
    assert "No pipeline runs in window (is the scheduled job still running?)" in lines


def test_last_pass_within_the_stale_threshold_is_not_flagged(conn):
    db.finish_run(conn, db.start_run(conn, "pass", started_at="2026-10-16T14:00:00Z"))
    s = collect(conn, days=1, today=TODAY, now=datetime(2026, 10, 16, 14, 0, tzinfo=UTC) + STALE_AFTER)
    assert "Last pass started 2026-10-16 10:00 ET" in format_stats(s).splitlines()


def test_stale_last_pass_is_flagged_while_the_window_still_has_runs(conn):
    # The schedule stopped Tuesday morning: Monday's passes keep the no-runs line quiet, so this is the only warning.
    db.finish_run(conn, db.start_run(conn, "pass", started_at="2026-10-13T14:05:00Z"))
    s = collect(conn, days=7, today=TODAY, now=datetime(2026, 10, 14, 16, 5, tzinfo=UTC))
    lines = format_stats(s).splitlines()
    assert s.runs == 1
    assert ("Last pass started 2026-10-13 10:05 ET, 26 hours ago; if that isn't a weekend or holiday, check that "
            "the scheduled job is still running") in lines
    assert not any(ln.startswith("No pipeline runs") for ln in lines)


def test_stale_last_pass_switches_to_days_past_two_days(conn):
    db.finish_run(conn, db.start_run(conn, "pass", started_at="2026-10-13T14:00:00Z"))
    s = collect(conn, days=7, today=TODAY, now=datetime(2026, 10, 16, 14, 0, tzinfo=UTC))
    lines = format_stats(s).splitlines()
    assert any(ln.startswith("Last pass started 2026-10-13 10:00 ET, 3 days ago;") for ln in lines)


def test_no_pass_ever_gets_no_stale_hint(conn):
    s = collect(conn, days=1, today=TODAY, now=datetime(2026, 10, 16, 14, 0, tzinfo=UTC))
    assert "Last pass started never" in format_stats(s).splitlines()


def test_no_runs_line_is_omitted_when_a_run_started_in_the_window(conn):
    # Any run counts, a backfill included: the window isn't empty, and the last-pass line covers the schedule.
    db.finish_run(conn, db.start_run(conn, "backfill", started_at="2026-10-16T10:30:00Z"))
    assert "No pipeline runs" not in format_stats(collect(conn, days=1, today=TODAY))


def test_counts_runs_that_failed_and_shows_the_newest_error(conn):
    for started_at, error in [("2026-10-16T14:00:00Z", "AuthError: bad key"),
                              ("2026-10-16T14:05:00Z", None),
                              ("2026-10-16T14:10:00Z", "OperationalError: no such column: x\nTraceback..."),
                              ("2026-10-01T14:00:00Z", "AuthError: outside the window")]:
        db.finish_run(conn, db.start_run(conn, "pass", started_at=started_at), error=error)
    s = collect(conn, days=2, today=TODAY)
    assert (s.runs, s.failed_runs) == (3, 2)
    assert s.last_error.startswith("OperationalError")
    assert ("2 of 3 runs in window failed (last error: OperationalError: no such column: x)"
            in format_stats(s).splitlines())


def test_blocked_runs_are_not_also_counted_as_failed(conn):
    db.finish_run(conn, db.start_run(conn, "backfill", started_at="2026-10-16T14:00:00Z"), blocked=True,
                  error="EdgarBlockedError: 403")
    s = collect(conn, days=1, today=TODAY)
    assert (s.blocked_runs, s.failed_runs, s.last_error) == (1, 0, None)
    assert "failed (last error" not in format_stats(s)


def test_long_errors_are_cut_short_in_the_report(conn):
    db.finish_run(conn, db.start_run(conn, "pass", started_at="2026-10-16T14:00:00Z"), error="ValueError: " + "x" * 300)
    line = next(ln for ln in format_stats(collect(conn, days=1, today=TODAY)).splitlines() if "failed" in ln)
    assert line.endswith("...)")
    assert len(line) < 200


def test_format_stats_omits_failed_line_when_no_run_failed(conn):
    db.finish_run(conn, db.start_run(conn, "pass", started_at="2026-10-16T14:00:00Z"))
    assert "failed (last error" not in format_stats(collect(conn, days=1, today=TODAY))


NOW = datetime(2026, 10, 16, 16, 0, tzinfo=UTC)


def test_counts_runs_that_never_finished_past_the_grace_period(conn):
    db.start_run(conn, "pass", started_at="2026-10-16T14:00:00Z")  # killed two hours ago
    db.start_run(conn, "pass", started_at="2026-10-16T15:30:00Z")  # still running
    db.finish_run(conn, db.start_run(conn, "pass", started_at="2026-10-16T13:00:00Z"))
    db.start_run(conn, "pass", started_at="2026-10-01T14:00:00Z")  # outside the window
    s = collect(conn, days=2, today=TODAY, now=NOW)
    assert (s.runs, s.unfinished_runs) == (3, 1)
    assert "1 run(s) in window never finished (process killed or crashed)" in format_stats(s).splitlines()


def test_a_run_still_in_progress_is_not_reported_as_unfinished(conn):
    db.start_run(conn, "pass", started_at="2026-10-16T15:05:00Z")
    s = collect(conn, days=1, today=TODAY, now=NOW)
    assert s.unfinished_runs == 0
    assert "never finished" not in format_stats(s)


def test_a_live_long_backfill_is_not_reported_as_unfinished(conn):
    # Started three hours ago and still going: only the pipeline lock can tell it from a crash.
    db.start_run(conn, "backfill", started_at="2026-10-16T13:00:00Z")
    assert collect(conn, days=1, today=TODAY, now=NOW).unfinished_runs == 1
    s = collect(conn, days=1, today=TODAY, now=NOW, run_in_progress=True)
    assert s.unfinished_runs == 0
    assert "never finished" not in format_stats(s)


def test_a_live_run_still_reports_earlier_crashes(conn):
    db.start_run(conn, "pass", started_at="2026-10-16T12:00:00Z")  # killed
    db.start_run(conn, "backfill", started_at="2026-10-16T13:00:00Z")  # alive, holding the lock
    assert collect(conn, days=1, today=TODAY, now=NOW, run_in_progress=True).unfinished_runs == 1


def test_a_live_run_excuses_nothing_once_the_newest_run_finished(conn):
    # The lock can be held by something that records no run (tape retry --truncated); then nothing is live.
    db.start_run(conn, "pass", started_at="2026-10-16T12:00:00Z")  # killed
    db.finish_run(conn, db.start_run(conn, "pass", started_at="2026-10-16T13:00:00Z"))
    assert collect(conn, days=1, today=TODAY, now=NOW, run_in_progress=True).unfinished_runs == 1


def test_a_live_run_inside_the_grace_period_is_not_subtracted_twice(conn):
    db.start_run(conn, "pass", started_at="2026-10-16T12:00:00Z")  # killed
    db.start_run(conn, "pass", started_at="2026-10-16T15:30:00Z")  # alive and recent: never counted
    assert collect(conn, days=1, today=TODAY, now=NOW, run_in_progress=True).unfinished_runs == 1


def test_a_live_run_outside_the_window_is_not_subtracted(conn):
    db.start_run(conn, "pass", started_at="2026-10-16T12:00:00Z")  # killed, in the window
    db.start_run(conn, "backfill", started_at="2026-10-17T14:00:00Z")  # alive, the day after the window
    later = datetime(2026, 10, 17, 18, 0, tzinfo=UTC)
    assert collect(conn, days=1, today=TODAY, now=later, run_in_progress=True).unfinished_runs == 1


def test_newest_run_query_walks_the_started_index(conn):
    plan = _plan(conn, NEWEST_RUN_SQL)
    assert "USING INDEX idx_runs_started_jd" in plan
    assert "TEMP B-TREE" not in plan


@pytest.mark.parametrize(("age", "text"), [
    (timedelta(hours=2, minutes=1), "2 hours"),
    (timedelta(hours=26), "26 hours"),
    (timedelta(hours=47, minutes=59), "48 hours"),
    (timedelta(hours=48), "2 days"),
    (timedelta(days=4, hours=1), "4 days"),
])
def test_describe_age_switches_from_hours_to_days_at_two_days(age, text):
    assert describe_age(age) == text


def _et(*args):
    return datetime(*args, tzinfo=ET)


@pytest.mark.parametrize("last, now, stale", [
    # Friday's last pass, read on Saturday or early Monday: no pass was due since.
    (_et(2026, 10, 16, 19, 55), _et(2026, 10, 17, 12, 0), False),
    (_et(2026, 10, 16, 19, 55), _et(2026, 10, 19, 6, 45), False),
    # Read late on a weekday after the evening's last pass.
    (_et(2026, 10, 21, 19, 55), _et(2026, 10, 21, 23, 0), False),
    # Monday 10 am to Tuesday 11 am is a whole day of missed passes.
    (_et(2026, 10, 19, 10, 0), _et(2026, 10, 20, 11, 0), True),
    # Monday morning: 5 minutes on Friday plus 1:55 from 7:00 is exactly STALE_AFTER, a minute later is past it.
    (_et(2026, 10, 16, 19, 55), _et(2026, 10, 19, 8, 55), False),
    (_et(2026, 10, 16, 19, 55), _et(2026, 10, 19, 8, 56), True),
    # Across the end of daylight saving time (Sunday Nov 1): the schedule follows ET wall clock.
    (_et(2026, 10, 30, 19, 55), _et(2026, 11, 2, 8, 55), False),
    (_et(2026, 10, 30, 19, 55), _et(2026, 11, 2, 8, 56), True),
    # Mid-session, the plain threshold still applies.
    (_et(2026, 10, 20, 10, 0), _et(2026, 10, 20, 12, 0), False),
    (_et(2026, 10, 20, 10, 0), _et(2026, 10, 20, 12, 1), True),
])
def test_pass_is_stale_counts_only_scheduled_time(last, now, stale):
    assert pass_is_stale(last.astimezone(UTC), now.astimezone(UTC)) is stale


def test_scheduled_time_between_sums_weekday_sessions():
    # Friday 7 pm to the next Tuesday 8 am: 1h Friday, 13h Monday, 1h Tuesday.
    assert scheduled_time_between(_et(2026, 10, 16, 19, 0), _et(2026, 10, 20, 8, 0)) == timedelta(hours=15)


def test_scheduled_time_between_stops_counting_past_the_limit():
    # A pass from months ago only needs to be shown older than the limit, not measured exactly.
    total = scheduled_time_between(_et(2026, 1, 5, 9, 0), _et(2026, 10, 20, 12, 0), limit=STALE_AFTER)
    assert STALE_AFTER < total <= timedelta(hours=13)


def test_friday_evening_pass_is_not_flagged_on_a_weekend(conn):
    db.finish_run(conn, db.start_run(conn, "pass", started_at="2026-10-16T23:55:00Z"))  # 7:55 pm ET Friday
    s = collect(conn, days=1, today=date(2026, 10, 18), now=datetime(2026, 10, 18, 16, 0, tzinfo=UTC))
    assert "Last pass started 2026-10-16 19:55 ET" in format_stats(s).splitlines()
