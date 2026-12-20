import sqlite3
from contextlib import closing

import httpx
import pytest

from tape import db
from tape.edgar import RETRY_STATUSES
from tests.conftest import make_filing, make_score


def test_connect_without_create_refuses_a_missing_store(tmp_path):
    path = tmp_path / "missing" / "t.db"
    with pytest.raises(db.StoreNotFound, match="t.db"):
        db.connect(path, create=False)
    assert not path.parent.exists()


def test_connect_without_create_refuses_a_directory(tmp_path):
    with pytest.raises(db.StoreNotFound):
        db.connect(tmp_path, create=False)


def test_connect_without_create_opens_an_existing_store(tmp_path):
    path = tmp_path / "t.db"
    db.connect(path).close()
    conn = db.connect(path, create=False)
    assert not db.has_filings(conn)
    conn.close()


def _stat_tables(path):
    with closing(sqlite3.connect(path)) as raw:
        if not raw.execute("SELECT 1 FROM sqlite_master WHERE name = 'sqlite_stat1'").fetchone():
            return set()
        return {r[0] for r in raw.execute("SELECT tbl FROM sqlite_stat1")}


def test_close_leaves_planner_statistics_behind(tmp_path):
    # A fresh connection that ran no queries, as a cron'd `tape pending` would close after a no-op pass:
    # the store still gets statistics for the tables the julianday-index queries read.
    path = tmp_path / "t.db"
    conn = db.connect(path)
    for n in range(50):
        f = make_filing(n)
        db.upsert_filing(conn, f)
        db.upsert_score(conn, make_score(f.accession_no))
        db.set_route(conn, f.accession_no, "now")
    conn.commit()
    conn.close()
    assert _stat_tables(path) == set()

    db.close(db.connect(path, create=False))
    assert {"filings", "scores", "briefs"} <= _stat_tables(path)


def test_close_still_closes_when_optimize_fails(tmp_path):
    path = tmp_path / "t.db"
    db.close(db.connect(path))
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    db.close(conn)  # read-only: PRAGMA optimize can't write, which mustn't stop the close
    with pytest.raises(sqlite3.ProgrammingError):
        conn.execute("SELECT 1")


def test_upsert_is_idempotent(conn):
    f = make_filing()
    db.upsert_filing(conn, f)
    db.upsert_filing(conn, f)
    assert conn.execute("SELECT COUNT(*) FROM filings").fetchone()[0] == 1


def test_upsert_keeps_existing_text_when_new_is_missing(conn):
    db.upsert_filing(conn, make_filing())
    db.upsert_filing(conn, make_filing(clean_text=None, ticker=None))
    row = conn.execute("SELECT clean_text, ticker FROM filings").fetchone()
    assert row["clean_text"] and row["ticker"] == "EXMP"


def test_upsert_stores_whether_the_text_was_cut_off(conn):
    db.upsert_filing(conn, make_filing(1))
    db.upsert_filing(conn, make_filing(2, truncated=True))
    rows = conn.execute("SELECT truncated FROM filings ORDER BY accession_no").fetchall()
    assert [r["truncated"] for r in rows] == [0, 1]


def test_upsert_keeps_the_cut_off_flag_with_the_text_it_describes(conn):
    db.upsert_filing(conn, make_filing(truncated=True))
    db.upsert_filing(conn, make_filing(clean_text=None))  # no new text, so the stored text is still the cut one
    assert conn.execute("SELECT truncated FROM filings").fetchone()[0] == 1
    db.upsert_filing(conn, make_filing(clean_text="The full release."))
    assert conn.execute("SELECT truncated FROM filings").fetchone()[0] == 0


def test_migration_marks_existing_filings_as_not_cut_off(tmp_path):
    path = tmp_path / "old.db"
    with closing(db.connect(path)) as conn:
        db.upsert_filing(conn, make_filing())
        conn.commit()
    with closing(sqlite3.connect(path)) as old:
        old.executescript("ALTER TABLE filings DROP COLUMN cut_at_deadline; ALTER TABLE filings DROP COLUMN truncated; "
                          "ALTER TABLE briefs DROP COLUMN brief_claimed_at; "
                          "ALTER TABLE briefs DROP COLUMN digest_claimed_at; PRAGMA user_version = 13;")
    with closing(db.connect(path)) as conn:
        assert conn.execute("SELECT truncated FROM filings").fetchone()[0] == 0


def test_upsert_stores_whether_the_cut_was_at_the_deadline(conn):
    db.upsert_filing(conn, make_filing(1, truncated=True))
    db.upsert_filing(conn, make_filing(2, truncated=True, cut_at_deadline=True))
    rows = conn.execute("SELECT cut_at_deadline FROM filings ORDER BY accession_no").fetchall()
    assert [r["cut_at_deadline"] for r in rows] == [0, 1]


def test_upsert_keeps_the_deadline_flag_with_the_text_it_describes(conn):
    db.upsert_filing(conn, make_filing(truncated=True, cut_at_deadline=True))
    db.upsert_filing(conn, make_filing(clean_text=None))
    assert conn.execute("SELECT cut_at_deadline FROM filings").fetchone()[0] == 1
    db.upsert_filing(conn, make_filing(clean_text="The full release."))
    assert conn.execute("SELECT cut_at_deadline FROM filings").fetchone()[0] == 0


def test_migration_leaves_filings_cut_before_it_unknown(tmp_path):
    path = tmp_path / "old.db"
    with closing(db.connect(path)) as conn:
        db.upsert_filing(conn, make_filing(truncated=True, cut_at_deadline=True))
        conn.commit()
    with closing(sqlite3.connect(path)) as old:
        old.executescript("ALTER TABLE filings DROP COLUMN cut_at_deadline; "
                          "ALTER TABLE briefs DROP COLUMN brief_claimed_at; "
                          "ALTER TABLE briefs DROP COLUMN digest_claimed_at; PRAGMA user_version = 14;")
    with closing(db.connect(path)) as conn:
        row = conn.execute("SELECT truncated, cut_at_deadline FROM filings").fetchone()
        assert (row["truncated"], row["cut_at_deadline"]) == (1, 0)


def test_known_accessions(conn):
    db.upsert_filing(conn, make_filing(1))
    assert db.known_accessions(conn, [make_filing(1).accession_no, "nope"]) == {make_filing(1).accession_no}
    assert db.known_accessions(conn, []) == set()


def _old_variable_limit(conn):
    """The bound-variable cap of SQLite builds before 3.32, which distro Pythons still link."""
    conn.setlimit(sqlite3.SQLITE_LIMIT_VARIABLE_NUMBER, 999)


def test_known_accessions_handles_more_filings_than_one_statement_can_bind(conn):
    _old_variable_limit(conn)
    stored = [make_filing(n) for n in (1, 999, 1000, 2500)]
    for f in stored:
        db.upsert_filing(conn, f)
    day = [make_filing(n).accession_no for n in range(1, 2501)]  # a busy earnings day's 8-K index

    assert db.known_accessions(conn, day) == {f.accession_no for f in stored}


def test_unscored_skips_missing_and_blank_text(conn):
    keep = make_filing(1)
    for f in (keep, make_filing(2, clean_text=None), make_filing(3, clean_text=""), make_filing(4, clean_text=" \n ")):
        db.upsert_filing(conn, f)
    assert [r["accession_no"] for r in db.unscored(conn)] == [keep.accession_no]


def test_unscored_queues_newest_filings_first(conn):
    # A backlog from a cut-short backfill, inserted out of order, plus today's filings. The ET filing
    # at 01:45-04:00 is 30 minutes before the one at 01:15-05:00 across the DST change though its
    # string sorts after it; the two at 16:05 ET fall back to accession number.
    times = {1: "2026-09-02T10:00:00-04:00", 2: "2026-11-01T01:45:00-04:00", 3: "2026-11-01T01:15:00-05:00",
             4: "2026-11-11T16:05:00-05:00", 5: "2026-11-11T16:05:00-05:00", 6: "2026-11-11T21:30:00+00:00"}
    for n in (2, 5, 1, 6, 3, 4):
        db.upsert_filing(conn, make_filing(n, accepted_at=times[n]))

    assert [r["accession_no"] for r in db.unscored(conn)] == [make_filing(n).accession_no for n in (6, 4, 5, 3, 2, 1)]


def test_unscored_and_pending_flow(conn):
    a, b = make_filing(1), make_filing(2)
    db.upsert_filing(conn, a)
    db.upsert_filing(conn, b)
    assert len(db.unscored(conn)) == 2

    db.upsert_score(conn, make_score(a.accession_no, 4.6))
    db.upsert_score(conn, make_score(b.accession_no, 1.2))
    assert db.unscored(conn) == []

    db.set_route(conn, a.accession_no, "now")
    db.set_route(conn, b.accession_no, "log")
    pending = db.pending_briefs(conn)
    assert [r["accession_no"] for r in pending] == [a.accession_no]
    assert "materiality_confidence" in pending[0].keys()

    db.save_brief(conn, a.accession_no, "Big news.", "2026-10-13T20:10:00Z")
    assert db.pending_briefs(conn) == []


def test_pending_briefs_since_skips_old_filings(conn):
    old = make_filing(1, accepted_at="2026-07-01T10:00:00-04:00")
    new = make_filing(2, accepted_at="2026-10-13T16:05:00-04:00")
    for f in (old, new):
        db.upsert_filing(conn, f)
        db.upsert_score(conn, make_score(f.accession_no, 4.8))
        db.set_route(conn, f.accession_no, "now")

    assert len(db.pending_briefs(conn)) == 2
    # Cutoff in UTC, filing times in ET: 20:05Z is exactly the newer filing's acceptance time.
    assert [r["accession_no"] for r in db.pending_briefs(conn, "2026-10-13T20:05:00+00:00")] == [new.accession_no]
    assert db.pending_briefs(conn, "2026-10-13T20:05:01+00:00") == []


def test_pending_briefs_lists_tied_filings_newest_first(conn):
    # Same shape as the digest tie test: equal materiality inserted out of acceptance order, one
    # filing whose ET time is newer than a UTC time that sorts after it as a string, and two sharing
    # an acceptance time that fall back to accession number.
    times = {1: "2026-10-13T16:05:00-04:00", 2: "2026-10-13T21:00:00-04:00",
             3: "2026-10-13T22:30:00+00:00", 4: "2026-10-13T16:05:00-04:00"}
    for n in (3, 1, 4, 2):
        f = make_filing(n, accepted_at=times[n])
        db.upsert_filing(conn, f)
        db.upsert_score(conn, make_score(f.accession_no, 4.0))
        db.set_route(conn, f.accession_no, "now")
    higher = make_filing(5, accepted_at="2026-10-13T09:00:00-04:00")
    db.upsert_filing(conn, higher)
    db.upsert_score(conn, make_score(higher.accession_no, 4.8))
    db.set_route(conn, higher.accession_no, "now")

    expected = [make_filing(n).accession_no for n in (5, 2, 3, 1, 4)]
    assert [r["accession_no"] for r in db.pending_briefs(conn)] == expected
    assert [r["accession_no"] for r in db.pending_briefs(conn, "2026-10-13T00:00:00+00:00")] == expected


@pytest.mark.parametrize("analyze", [False, True], ids=["no_stats", "analyzed"])
def test_pending_briefs_since_seeks_on_the_julianday_index(conn, analyze):
    # A history of old 'now' routes (backfills, reroutes) with a few recent ones. The windowed query
    # should start from the recent filings, not walk every 'now' brief, whether or not the store has
    # statistics: nothing in tape runs ANALYZE, so production stores have none.
    for n in range(300):
        f = make_filing(n, accepted_at=f"2026-{1 + n // 30:02d}-{1 + n % 28:02d}T10:00:00-04:00")
        db.upsert_filing(conn, f)
        db.upsert_score(conn, make_score(f.accession_no, 4.0))
        db.set_route(conn, f.accession_no, "now")
    if analyze:
        conn.execute("ANALYZE")

    sql, params = db._pending_briefs_query("2026-10-20T00:00:00+00:00")
    plan = " ".join(r["detail"] for r in conn.execute("EXPLAIN QUERY PLAN " + sql, params))
    assert plan.startswith("SEARCH f USING INDEX idx_filings_accepted_jd")
    assert "idx_briefs_route" not in plan


def test_pending_briefs_without_since_has_no_date_filter():
    sql, params = db._pending_briefs_query(None)
    assert "julianday(?)" not in sql and params == ()


def test_pending_briefs_with_a_claim_window_still_seeks_on_the_julianday_index(conn):
    sql, params = db._pending_briefs_query("2026-10-20T00:00:00+00:00", "2026-10-20T00:00:00+00:00")
    plan = " ".join(r["detail"] for r in conn.execute("EXPLAIN QUERY PLAN " + sql, params))
    assert plan.startswith("SEARCH f USING INDEX idx_filings_accepted_jd")


def _pending(conn, claimed_after=None):
    return [r["accession_no"] for r in db.pending_briefs(conn, "2026-11-10T00:00:00Z", claimed_after)]


def test_pending_skips_filings_claimed_inside_the_window(conn):
    claimed = _routed(conn, 1, "2026-11-12T15:00:00-05:00", route="now")
    later = _routed(conn, 2, "2026-11-12T16:00:00-05:00", route="now")
    assert db.claim_briefs(conn, [claimed], "2026-11-12T21:00:00Z") == 1

    assert _pending(conn, "2026-11-12T20:55:00Z") == [later]
    assert db.held_by_brief_claims(conn, "2026-11-10T00:00:00Z", "2026-11-12T20:55:00Z") == 1
    # Without a window nothing is hidden, so `tape stats` and a plain look still see every pending filing.
    assert _pending(conn) == [later, claimed]


def test_an_expired_brief_claim_lists_the_filing_again(conn):
    acc = _routed(conn, 1, "2026-11-12T15:00:00-05:00", route="now")
    db.claim_briefs(conn, [acc], "2026-11-12T21:00:00Z")
    # Compared as instants: 15:55 ET (20:55Z) is before the claim, 16:05 ET after it.
    assert _pending(conn, "2026-11-12T15:55:00-05:00") == []
    assert _pending(conn, "2026-11-12T16:05:00-05:00") == [acc]
    assert _pending(conn, "2026-11-12T21:00:00Z") == [acc]
    assert db.held_by_brief_claims(conn, "2026-11-10T00:00:00Z", "2026-11-12T21:00:00Z") == 0


def test_brief_claim_leaves_briefed_filings_alone_and_a_reclaim_moves_the_time(conn):
    briefed = _routed(conn, 1, "2026-11-12T15:00:00-05:00", route="now")
    open_ = _routed(conn, 2, "2026-11-12T16:00:00-05:00", route="now")
    db.save_brief(conn, briefed, "Raised full-year guidance.", "2026-11-12T21:00:00Z")
    assert db.claim_briefs(conn, [briefed, open_, "nope"], "2026-11-12T21:05:00Z") == 1
    assert db.claim_briefs(conn, [open_], "2026-11-12T21:20:00Z") == 1
    rows = dict(conn.execute("SELECT accession_no, brief_claimed_at FROM briefs").fetchall())
    assert rows == {briefed: None, open_: "2026-11-12T21:20:00Z"}


def test_a_brief_claim_does_not_hide_the_filing_from_the_digest(conn):
    acc = _routed(conn, 1, "2026-11-12T15:00:00-05:00", route="now")
    db.claim_briefs(conn, [acc], "2026-11-12T21:00:00Z")
    assert [r["accession_no"] for r in db.digest_since(conn, "2026-11-10T00:00:00Z", "2026-11-12T20:55:00Z")] == [acc]


def test_save_brief_requires_route(conn):
    db.upsert_filing(conn, make_filing())
    with pytest.raises(KeyError):
        db.save_brief(conn, make_filing().accession_no, "x", None)


def _now_routed(conn, route="now"):
    f = make_filing()
    db.upsert_filing(conn, f)
    db.upsert_score(conn, make_score(f.accession_no, 4.6))
    db.set_route(conn, f.accession_no, route)
    return f.accession_no


def _brief(conn, acc):
    return tuple(conn.execute("SELECT brief_text, sent_at FROM briefs WHERE accession_no = ?", (acc,)).fetchone())


def test_save_brief_refuses_a_second_brief_and_keeps_the_first(conn):
    acc = _now_routed(conn)
    db.save_brief(conn, acc, "Agreed to be acquired.", "2026-10-13T20:10:00Z")
    with pytest.raises(db.AlreadyBriefed):
        db.save_brief(conn, acc, "Rewritten on a retry.", "2026-10-13T20:40:00Z")
    assert _brief(conn, acc) == ("Agreed to be acquired.", "2026-10-13T20:10:00Z")


def test_save_brief_replace_changes_the_text_but_not_when_it_was_sent(conn):
    acc = _now_routed(conn)
    db.save_brief(conn, acc, "Agreed to be acquird.", "2026-10-13T20:10:00Z")
    db.save_brief(conn, acc, "Agreed to be acquired.", "2026-10-13T20:40:00Z", replace=True)
    assert _brief(conn, acc) == ("Agreed to be acquired.", "2026-10-13T20:10:00Z")


def test_save_brief_replace_on_an_unbriefed_filing_saves_normally(conn):
    acc = _now_routed(conn)
    db.save_brief(conn, acc, "Raised guidance.", "2026-10-13T20:10:00Z", replace=True)
    assert _brief(conn, acc) == ("Raised guidance.", "2026-10-13T20:10:00Z")


def test_save_brief_treats_a_whitespace_brief_as_none(conn):
    acc = _now_routed(conn)
    conn.execute("UPDATE briefs SET brief_text = ' \n' WHERE accession_no = ?", (acc,))
    db.save_brief(conn, acc, "Raised guidance.", "2026-10-13T20:10:00Z")
    assert _brief(conn, acc) == ("Raised guidance.", "2026-10-13T20:10:00Z")


@pytest.mark.parametrize("route", ["digest", "log"])
def test_save_brief_refuses_filings_not_routed_now(conn, route):
    acc = _now_routed(conn, route)
    for replace in (False, True):
        with pytest.raises(db.NotRoutedNow):
            db.save_brief(conn, acc, "Wrong filing.", "2026-10-13T20:10:00Z", replace=replace)
    assert _brief(conn, acc) == (None, None)


def test_route_constraint(conn):
    db.upsert_filing(conn, make_filing())
    with pytest.raises(sqlite3.IntegrityError):
        db.set_route(conn, make_filing().accession_no, "maybe")


def test_digest_window_compares_instants_not_strings(conn):
    # 2026-10-13 21:00 ET is 2026-10-14 01:00 UTC, so it is inside a window starting 00:30 UTC,
    # even though the raw string "2026-10-13T21:00" sorts before "2026-10-14T00:30".
    f = make_filing(1, accepted_at="2026-10-13T21:00:00-04:00")
    db.upsert_filing(conn, f)
    db.upsert_score(conn, make_score(f.accession_no, 3.0))
    db.set_route(conn, f.accession_no, "digest")
    assert len(db.digest_since(conn, "2026-10-14T00:30:00+00:00")) == 1
    assert db.digest_since(conn, "2026-10-14T01:30:00+00:00") == []


def test_digest_lists_tied_filings_newest_first(conn):
    # Inserted out of acceptance order, all at the same materiality. The 21:00 ET filing (01:00Z next day)
    # is the newest even though its string sorts before the 22:30Z one, and the two sharing an
    # acceptance time fall back to accession number so the order is total.
    times = {1: "2026-10-13T16:05:00-04:00", 2: "2026-10-13T21:00:00-04:00",
             3: "2026-10-13T22:30:00+00:00", 4: "2026-10-13T16:05:00-04:00"}
    for n in (3, 1, 4, 2):
        f = make_filing(n, accepted_at=times[n])
        db.upsert_filing(conn, f)
        db.upsert_score(conn, make_score(f.accession_no, 3.0))
        db.set_route(conn, f.accession_no, "digest")
    higher = make_filing(5, accepted_at="2026-10-13T09:00:00-04:00")
    db.upsert_filing(conn, higher)
    db.upsert_score(conn, make_score(higher.accession_no, 4.5))
    db.set_route(conn, higher.accession_no, "now")

    order = [r["accession_no"] for r in db.digest_since(conn, "2026-10-13T00:00:00+00:00")]
    assert order == [make_filing(n).accession_no for n in (5, 2, 3, 1, 4)]


def _routed(conn, n, accepted_at, route="digest", materiality=3.0):
    f = make_filing(n, accepted_at=accepted_at)
    db.upsert_filing(conn, f)
    db.upsert_score(conn, make_score(f.accession_no, materiality))
    db.set_route(conn, f.accession_no, route)
    return f.accession_no


def test_digest_rows_carry_route_and_whether_a_brief_was_sent(conn):
    briefed = _routed(conn, 1, "2026-11-12T10:00:00-05:00", route="now", materiality=4.5)
    blank = _routed(conn, 2, "2026-11-12T11:00:00-05:00", route="now", materiality=4.2)
    digest = _routed(conn, 3, "2026-11-12T12:00:00-05:00")
    db.save_brief(conn, briefed, "Raised full-year guidance.", "2026-11-12T15:05:00Z")
    # A whitespace-only brief, saved before briefs were checked, counts as none, as in pending_briefs.
    conn.execute("UPDATE briefs SET brief_text = ' \n' WHERE accession_no = ?", (blank,))

    rows = {r["accession_no"]: (r["route"], r["briefed"]) for r in db.digest_since(conn, "2026-11-10T00:00:00Z")}
    assert rows == {briefed: ("now", 1), blank: ("now", 0), digest: ("digest", 0)}


def test_digest_rows_carry_the_acceptance_time_as_edgar_reported_it(conn):
    acc = _routed(conn, 1, "2026-11-12T21:30:00-05:00")
    (row,) = db.digest_since(conn, "2026-11-10T00:00:00Z")
    assert row["accession_no"] == acc
    assert row["accepted_at"] == "2026-11-12T21:30:00-05:00"


def test_digest_leaves_out_filings_an_earlier_digest_reported(conn):
    reported = _routed(conn, 1, "2026-11-12T15:00:00-05:00")
    late = _routed(conn, 2, "2026-11-12T17:00:00-05:00", route="now")
    since = "2026-11-10T00:00:00+00:00"
    assert db.mark_digested(conn, [reported], "2026-11-12T23:00:00Z") == 1
    assert [r["accession_no"] for r in db.digest_since(conn, since)] == [late]


def test_filing_routed_after_a_digest_is_in_the_next_one_exactly_once(conn):
    # Accepted at 5:00 pm ET Thursday, before the 6:00 pm digest, but only routed by Friday's backfill.
    first = _routed(conn, 1, "2026-11-12T14:00:00-05:00")
    since = "2026-11-09T23:00:00+00:00"
    shown = [r["accession_no"] for r in db.digest_since(conn, since)]
    assert shown == [first]
    db.mark_digested(conn, shown, "2026-11-12T23:00:00Z")

    late = _routed(conn, 2, "2026-11-12T17:00:00-05:00")
    shown = [r["accession_no"] for r in db.digest_since(conn, since)]
    assert shown == [late]
    db.mark_digested(conn, shown, "2026-11-13T23:00:00Z")
    assert db.digest_since(conn, since) == []


def test_digest_lookback_still_excludes_old_unreported_filings(conn):
    _routed(conn, 1, "2026-08-03T10:00:00-04:00")  # a backfill routing a filing from months ago
    assert db.digest_since(conn, "2026-11-09T00:00:00+00:00") == []


def test_mark_digested_keeps_the_first_time_and_ignores_unknown_accessions(conn):
    acc = _routed(conn, 1, "2026-11-12T15:00:00-05:00")
    assert db.mark_digested(conn, [acc, "nope"], "2026-11-12T23:00:00Z") == 1
    assert db.mark_digested(conn, [acc], "2026-11-13T23:00:00Z") == 0
    row = conn.execute("SELECT digested_at FROM briefs WHERE accession_no = ?", (acc,)).fetchone()
    assert row["digested_at"] == "2026-11-12T23:00:00Z"


def _listed(conn, claimed_after=None):
    return [r["accession_no"] for r in db.digest_since(conn, "2026-11-10T00:00:00Z", claimed_after)]


def test_digest_skips_filings_claimed_inside_the_window(conn):
    claimed = _routed(conn, 1, "2026-11-12T15:00:00-05:00")
    later = _routed(conn, 2, "2026-11-12T16:00:00-05:00")
    assert db.claim_digest(conn, [claimed], "2026-11-12T23:00:00Z") == 1

    assert _listed(conn, "2026-11-12T22:50:00Z") == [later]
    # Without a window nothing is hidden, so a plain print still shows every unreported filing.
    assert _listed(conn) == [later, claimed]


def test_an_expired_claim_lists_the_filing_again(conn):
    acc = _routed(conn, 1, "2026-11-12T15:00:00-05:00")
    db.claim_digest(conn, [acc], "2026-11-12T23:00:00Z")
    # A claim made at the window's start has expired. Compared as instants, so 17:50 ET (22:50Z) is
    # before the claim even though its string sorts after "2026-11-12T23".
    assert _listed(conn, "2026-11-12T23:00:00Z") == [acc]
    assert _listed(conn, "2026-11-12T17:50:00-05:00") == []
    assert _listed(conn, "2026-11-12T18:10:00-05:00") == [acc]


def test_claim_leaves_digested_filings_alone_and_a_reclaim_moves_the_time(conn):
    sent = _routed(conn, 1, "2026-11-12T15:00:00-05:00")
    open_ = _routed(conn, 2, "2026-11-12T16:00:00-05:00")
    db.mark_digested(conn, [sent], "2026-11-12T23:00:00Z")
    assert db.claim_digest(conn, [sent, open_, "nope"], "2026-11-13T23:00:00Z") == 1
    assert db.claim_digest(conn, [open_], "2026-11-14T23:00:00Z") == 1
    rows = dict(conn.execute("SELECT accession_no, digest_claimed_at FROM briefs").fetchall())
    assert rows == {sent: None, open_: "2026-11-14T23:00:00Z"}


def test_mark_after_a_claim_marks_as_before(conn):
    acc = _routed(conn, 1, "2026-11-12T15:00:00-05:00")
    db.claim_digest(conn, [acc], "2026-11-12T23:00:00Z")
    assert db.mark_digested(conn, [acc], "2026-11-12T23:01:00Z") == 1
    assert _listed(conn) == []
    assert _listed(conn, "2026-11-13T00:00:00Z") == []


def test_held_by_claims_counts_only_what_a_live_claim_hides(conn):
    since = "2026-11-10T00:00:00Z"
    live = _routed(conn, 1, "2026-11-12T15:00:00-05:00")
    expired = _routed(conn, 2, "2026-11-12T15:30:00-05:00")
    _routed(conn, 3, "2026-11-12T16:00:00-05:00")  # never claimed
    sent = _routed(conn, 4, "2026-11-12T16:30:00-05:00")
    old = _routed(conn, 5, "2026-11-01T12:00:00-04:00")  # before the lookback
    db.claim_digest(conn, [expired], "2026-11-12T22:00:00Z")
    db.claim_digest(conn, [live, sent, old], "2026-11-12T23:00:00Z")
    db.mark_digested(conn, [sent], "2026-11-12T23:01:00Z")

    # Compared as instants: 17:50 ET is 22:50Z, after the expired claim and before the live one.
    assert db.held_by_claims(conn, since, "2026-11-12T17:50:00-05:00") == 1
    assert len(_listed(conn)) - len(_listed(conn, "2026-11-12T17:50:00-05:00")) == 1
    assert db.held_by_claims(conn, since, "2026-11-12T23:00:00Z") == 0


def test_migration_leaves_existing_routes_unreported(tmp_path):
    path = tmp_path / "old.db"
    with closing(db.connect(path)) as conn:
        acc = _routed(conn, 1, "2026-11-12T15:00:00-05:00")
        conn.commit()
    with closing(sqlite3.connect(path)) as old:
        # What a store at version 11 looked like: briefs without digested_at, and no later migrations.
        old.executescript(
            "ALTER TABLE filings DROP COLUMN cut_at_deadline; ALTER TABLE filings DROP COLUMN truncated; "
            "DROP INDEX idx_runs_started_jd; "
            "ALTER TABLE briefs DROP COLUMN brief_claimed_at; ALTER TABLE briefs DROP COLUMN digest_claimed_at; "
            "ALTER TABLE briefs DROP COLUMN digested_at; "
            "PRAGMA user_version = 11;"
        )
    with closing(db.connect(path)) as conn:
        assert conn.execute("PRAGMA user_version").fetchone()[0] == len(db.MIGRATIONS)
        assert [r["accession_no"] for r in db.digest_since(conn, "2026-11-10T00:00:00+00:00")] == [acc]


def test_new_database_is_at_latest_schema_version(conn):
    assert conn.execute("PRAGMA user_version").fetchone()[0] == len(db.MIGRATIONS)
    cols = {r["name"] for r in conn.execute("PRAGMA table_info(scores)")}
    assert {"materiality_confidence", "event_confidence", "direction_confidence", "materiality_probs"} <= cols


def test_migrates_a_version_zero_database_in_place(tmp_path):
    path = tmp_path / "old.db"
    old = sqlite3.connect(path)
    old.executescript(db.SCHEMA)  # what a workspace created before any migrations looks like
    old.execute(
        "INSERT INTO filings (accession_no, cik, company, form, accepted_at, url) "
        "VALUES ('a', '1', 'X', '8-K', 't', 'u')"
    )
    old.execute(
        "INSERT INTO scores (accession_no, model, materiality, event, direction, surprise, boilerplate, raw_json) "
        "VALUES ('a', 'm', 2.0, 'other', 'neutral', 0.1, 0.2, '{}')"
    )
    old.commit()
    old.close()

    conn = db.connect(path)
    row = conn.execute("SELECT materiality, materiality_confidence FROM scores").fetchone()
    assert (row["materiality"], row["materiality_confidence"]) == (2.0, None)
    assert db.migrate(conn) == len(db.MIGRATIONS)  # idempotent on reconnect
    conn.close()
    with closing(db.connect(path)) as again:
        assert again.execute("PRAGMA user_version").fetchone()[0] == len(db.MIGRATIONS)


def _store_at_version(path, version):
    with closing(db.connect(path)) as conn:
        conn.execute(f"PRAGMA user_version = {version}")


def test_connect_refuses_a_store_migrated_by_a_newer_tape(tmp_path):
    path = tmp_path / "newer.db"
    _store_at_version(path, len(db.MIGRATIONS) + 1)
    with closing(sqlite3.connect(path)) as newer:
        newer.execute("DROP TABLE outcomes")  # something the newer schema did that SCHEMA would undo

    with pytest.raises(db.StoreTooNew) as e:
        db.connect(path, create=False)
    assert (e.value.version, e.value.known) == (len(db.MIGRATIONS) + 1, len(db.MIGRATIONS))
    assert f"version {len(db.MIGRATIONS) + 1}" in str(e.value)
    with closing(sqlite3.connect(path)) as after:
        assert after.execute("PRAGMA user_version").fetchone()[0] == len(db.MIGRATIONS) + 1
        tables = {r[0] for r in after.execute("SELECT name FROM sqlite_master WHERE type = 'table'")}
    assert "outcomes" not in tables


def test_migrate_refuses_a_newer_schema(tmp_path):
    path = tmp_path / "newer.db"
    _store_at_version(path, len(db.MIGRATIONS))
    with closing(sqlite3.connect(path)) as conn:
        conn.execute(f"PRAGMA user_version = {len(db.MIGRATIONS) + 3}")
        with pytest.raises(db.StoreTooNew):
            db.migrate(conn)


def test_a_store_at_the_current_version_opens(tmp_path):
    path = tmp_path / "current.db"
    _store_at_version(path, len(db.MIGRATIONS))
    with closing(db.connect(path, create=False)) as conn:
        assert db.migrate(conn) == len(db.MIGRATIONS)


def test_accepted_at_range_queries_seek_on_the_julianday_index(conn):
    # Every date-range query compares julianday(accepted_at); without an index on that expression
    # SQLite scans the whole filings table, text and all.
    plan = " ".join(
        r["detail"] for r in conn.execute(
            "EXPLAIN QUERY PLAN SELECT accession_no FROM filings "
            "WHERE julianday(accepted_at) >= julianday(?) AND julianday(accepted_at) < julianday(?)",
            ("2026-10-13T00:00:00+00:00", "2026-10-14T00:00:00+00:00"),
        )
    )
    assert "USING INDEX idx_filings_accepted_jd" in plan


def test_julianday_index_is_added_to_an_existing_database(tmp_path):
    path = tmp_path / "v4.db"
    old = sqlite3.connect(path)
    old.executescript(db.SCHEMA)
    for script in db.MIGRATIONS[:4]:
        old.executescript(script)
    old.execute("PRAGMA user_version = 4")
    old.commit()
    old.close()

    with closing(db.connect(path)) as conn:
        names = {r["name"] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'index'")}
        assert "idx_filings_accepted_jd" in names


def test_scored_at_range_queries_seek_on_the_julianday_index(conn):
    plan = " ".join(
        r["detail"] for r in conn.execute(
            "EXPLAIN QUERY PLAN SELECT cost_usd FROM scores "
            "WHERE julianday(scored_at) >= julianday(?) AND julianday(scored_at) < julianday(?)",
            ("2026-10-13T00:00:00+00:00", "2026-10-14T00:00:00+00:00"),
        )
    )
    assert "USING INDEX idx_scores_scored_jd" in plan


def test_scored_at_index_is_added_to_an_existing_database(tmp_path):
    path = tmp_path / "v5.db"
    old = sqlite3.connect(path)
    old.executescript(db.SCHEMA)
    for script in db.MIGRATIONS[:5]:
        old.executescript(script)
    old.execute("PRAGMA user_version = 5")
    old.commit()
    old.close()

    with closing(db.connect(path)) as conn:
        names = {r["name"] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'index'")}
        assert "idx_scores_scored_jd" in names
        assert conn.execute("PRAGMA user_version").fetchone()[0] == len(db.MIGRATIONS)


def test_started_at_index_is_added_to_an_existing_database(tmp_path):
    path = tmp_path / "v12.db"
    old = sqlite3.connect(path)
    old.executescript(db.SCHEMA)
    for script in db.MIGRATIONS[:12]:
        old.executescript(script)
    old.execute("INSERT INTO runs (kind, started_at) VALUES ('pass', '2026-10-16T14:00:00Z')")
    old.execute("PRAGMA user_version = 12")
    old.commit()
    old.close()

    with closing(db.connect(path)) as conn:
        names = {r["name"] for r in conn.execute("SELECT name FROM sqlite_master WHERE type = 'index'")}
        assert "idx_runs_started_jd" in names
        assert conn.execute("SELECT COUNT(*) FROM runs").fetchone()[0] == 1


def test_score_confidence_round_trips(conn):
    f = make_filing()
    db.upsert_filing(conn, f)
    db.upsert_score(conn, make_score(f.accession_no, materiality_confidence=0.42, event_confidence=0.9,
                                     direction_confidence=0.6, materiality_probs="[0.1, 0.2, 0.4, 0.2, 0.1]"))
    row = conn.execute("SELECT * FROM scores").fetchone()
    assert (row["materiality_confidence"], row["event_confidence"], row["direction_confidence"]) == (0.42, 0.9, 0.6)
    assert row["materiality_probs"] == "[0.1, 0.2, 0.4, 0.2, 0.1]"


def test_run_lifecycle(conn):
    run_id = db.start_run(conn, "pass", started_at="2026-10-15T14:00:00Z")
    row = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
    assert (row["kind"], row["finished_at"], row["scored"]) == ("pass", None, 0)  # in flight, or crashed

    db.finish_run(conn, run_id, discovered=5, fetched=4, fetch_errors=1, scored=4,
                  routes={"now": 1, "log": 3}, cost_usd=0.012, finished_at="2026-10-15T14:00:09Z")
    row = conn.execute("SELECT * FROM runs WHERE id = ?", (run_id,)).fetchone()
    assert dict(row) | {"id": 0} == {
        "id": 0, "kind": "pass", "started_at": "2026-10-15T14:00:00Z", "finished_at": "2026-10-15T14:00:09Z",
        "discovered": 5, "fetched": 4, "fetch_errors": 1, "scored": 4, "routed_now": 1, "routed_digest": 0,
        "routed_log": 3, "cost_usd": 0.012, "blocked": 0, "feed_gap": 0, "missing_days": 0, "outage": 0, "error": None,
    }


def test_blocked_run_is_recorded(conn):
    run_id = db.start_run(conn, "pass")
    db.finish_run(conn, run_id, blocked=True)
    assert conn.execute("SELECT blocked FROM runs WHERE id = ?", (run_id,)).fetchone()[0] == 1


def test_feed_gap_run_is_recorded(conn):
    run_id = db.start_run(conn, "pass", started_at="2026-10-16T14:00:00Z")
    db.finish_run(conn, run_id, feed_gap=True)
    assert conn.execute("SELECT feed_gap FROM runs WHERE id = ?", (run_id,)).fetchone()[0] == 1


def test_missing_days_are_recorded(conn):
    run_id = db.start_run(conn, "backfill")
    db.finish_run(conn, run_id, missing_days=2)
    assert conn.execute("SELECT missing_days FROM runs WHERE id = ?", (run_id,)).fetchone()[0] == 2


def test_outage_run_is_recorded(conn):
    run_id = db.start_run(conn, "pass")
    db.finish_run(conn, run_id, outage=True)
    assert conn.execute("SELECT outage FROM runs WHERE id = ?", (run_id,)).fetchone()[0] == 1


def test_outage_column_is_added_to_existing_runs(tmp_path):
    path = tmp_path / "v9.db"
    old = sqlite3.connect(path)
    old.executescript(db.SCHEMA)
    for script in db.MIGRATIONS[:9]:
        old.executescript(script)
    old.execute("PRAGMA user_version = 9")
    old.execute("INSERT INTO runs (kind, started_at) VALUES ('pass', '2026-10-15T14:00:00Z')")
    old.commit()
    old.close()

    with closing(db.connect(path)) as conn:
        assert [r["outage"] for r in conn.execute("SELECT outage FROM runs")] == [0]
        assert conn.execute("PRAGMA user_version").fetchone()[0] == len(db.MIGRATIONS)


def test_missing_days_column_is_added_to_existing_runs(tmp_path):
    path = tmp_path / "v8.db"
    old = sqlite3.connect(path)
    old.executescript(db.SCHEMA)
    for script in db.MIGRATIONS[:8]:
        old.executescript(script)
    old.execute("PRAGMA user_version = 8")
    old.execute("INSERT INTO runs (kind, started_at) VALUES ('backfill', '2026-10-15T14:00:00Z')")
    old.commit()
    old.close()

    with closing(db.connect(path)) as conn:
        assert [r["missing_days"] for r in conn.execute("SELECT missing_days FROM runs")] == [0]
        assert conn.execute("PRAGMA user_version").fetchone()[0] == len(db.MIGRATIONS)


def test_blocked_column_is_added_to_existing_runs(tmp_path):
    path = tmp_path / "v6.db"
    old = sqlite3.connect(path)
    old.executescript(db.SCHEMA)
    for script in db.MIGRATIONS[:6]:
        old.executescript(script)
    old.execute("PRAGMA user_version = 6")
    old.execute("INSERT INTO runs (kind, started_at) VALUES ('pass', '2026-10-15T14:00:00Z')")
    old.commit()
    old.close()

    with closing(db.connect(path)) as conn:
        assert [r["blocked"] for r in conn.execute("SELECT blocked FROM runs")] == [0]
        assert conn.execute("PRAGMA user_version").fetchone()[0] == len(db.MIGRATIONS)


def test_run_kind_constraint(conn):
    with pytest.raises(sqlite3.IntegrityError):
        db.start_run(conn, "nightly")


def test_score_failures_count_up_and_stop_unscored_at_the_limit(conn):
    stuck, fine = make_filing(1), make_filing(2)
    db.upsert_filing(conn, stuck)
    db.upsert_filing(conn, fine)
    for n in range(1, db.MAX_SCORE_ATTEMPTS):
        assert db.record_score_failure(conn, stuck.accession_no, "HTTPStatusError: 400") == n
        assert len(db.unscored(conn)) == 2  # still retried below the limit
    db.record_score_failure(conn, stuck.accession_no, "KeyError: 'materiality'", at="2026-10-26T15:00:00Z")

    assert [r["accession_no"] for r in db.unscored(conn)] == [fine.accession_no]
    [row] = db.given_up(conn)
    assert row["accession_no"] == stuck.accession_no
    assert row["attempts"] == db.MAX_SCORE_ATTEMPTS
    assert row["last_error"] == "KeyError: 'materiality'"
    assert row["last_attempt_at"] == "2026-10-26T15:00:00Z"


def test_clear_score_failure_puts_a_filing_back_in_the_queue(conn):
    f = make_filing()
    db.upsert_filing(conn, f)
    for _ in range(db.MAX_SCORE_ATTEMPTS):
        db.record_score_failure(conn, f.accession_no, "boom")
    assert db.unscored(conn) == []
    db.clear_score_failure(conn, f.accession_no)
    assert [r["accession_no"] for r in db.unscored(conn)] == [f.accession_no]
    assert db.given_up(conn) == []


def test_given_up_ignores_filings_scored_since(conn):
    f = make_filing()
    db.upsert_filing(conn, f)
    for _ in range(db.MAX_SCORE_ATTEMPTS):
        db.record_score_failure(conn, f.accession_no, "boom")
    db.upsert_score(conn, make_score(f.accession_no, 2.0))  # e.g. rescored by hand
    assert db.given_up(conn) == []


def test_save_brief_rejects_blank_text(conn):
    f = make_filing()
    db.upsert_filing(conn, f)
    db.upsert_score(conn, make_score(f.accession_no, 4.6))
    db.set_route(conn, f.accession_no, "now")
    with pytest.raises(ValueError):
        db.save_brief(conn, f.accession_no, " \n", "2026-10-13T20:10:00Z")
    assert [r["accession_no"] for r in db.pending_briefs(conn)] == [f.accession_no]


def test_pending_briefs_includes_blank_briefs_already_stored(conn):
    f = make_filing()
    db.upsert_filing(conn, f)
    db.upsert_score(conn, make_score(f.accession_no, 4.6))
    db.set_route(conn, f.accession_no, "now")
    conn.execute("UPDATE briefs SET brief_text = '\t\n', sent_at = '2026-10-13T20:10:00Z'")
    assert [r["accession_no"] for r in db.pending_briefs(conn)] == [f.accession_no]


def test_fetch_failures_count_up_to_the_limit(conn):
    acc = "0000000001-26-000009"
    for n in range(1, db.MAX_FETCH_ATTEMPTS):
        assert db.record_fetch_failure(conn, acc, "EmptyFilingError: no text") == n
        assert db.fetch_given_up(conn) == []  # still retried below the limit
    db.record_fetch_failure(conn, acc, "HTTPStatusError: 404", at="2026-10-27T15:00:00Z")

    [row] = db.fetch_given_up(conn)
    assert dict(row) == {"accession_no": acc, "attempts": db.MAX_FETCH_ATTEMPTS,
                         "last_error": "HTTPStatusError: 404", "last_attempt_at": "2026-10-27T15:00:00Z"}
    assert [r["accession_no"] for r in db.fetch_given_up(conn, [acc, "other"])] == [acc]
    assert db.fetch_given_up(conn, ["other"]) == []
    assert db.fetch_given_up(conn, []) == []


def test_fetch_given_up_handles_more_filings_than_one_statement_can_bind(conn):
    _old_variable_limit(conn)
    # Given up on at either end of the list, so they fall in different batches; the later batch's filing
    # failed first, so the merged result must still be oldest attempt first.
    first, last = "0000000001-26-002000", "0000000001-26-000001"
    for acc, at in ((first, "2026-10-27T15:00:00Z"), (last, "2026-10-28T09:00:00Z")):
        for _ in range(db.MAX_FETCH_ATTEMPTS):
            db.record_fetch_failure(conn, acc, "HTTPStatusError: 404", at=at)
    day = [f"0000000001-26-{n:06d}" for n in range(1, 2001)]

    assert [r["accession_no"] for r in db.fetch_given_up(conn, day)] == [first, last]


HTTPX_404 = ("HTTPStatusError: Client error '404 Not Found' for url 'https://www.sec.gov/x'\n"
             "For more information check: https://developer.mozilla.org/en-US/docs/Web/HTTP/Status/404")


def test_failures_store_the_error_on_one_line_and_capped(conn):
    f = make_filing(1)
    db.upsert_filing(conn, f)
    db.record_score_failure(conn, f.accession_no, HTTPX_404)
    db.record_fetch_failure(conn, f.accession_no, "RuntimeError:\t" + "x " * 400)

    [score_error] = conn.execute("SELECT last_error FROM score_failures").fetchone()
    assert score_error == ("HTTPStatusError: Client error '404 Not Found' for url 'https://www.sec.gov/x' "
                           "For more information check: https://developer.mozilla.org/en-US/docs/Web/HTTP/Status/404")
    [fetch_error] = conn.execute("SELECT last_error FROM fetch_failures").fetchone()
    assert fetch_error.startswith("RuntimeError: x x")
    assert len(fetch_error) == db.MAX_ERROR_CHARS
    assert "\t" not in fetch_error and "\n" not in fetch_error


def test_clear_fetch_failure_and_stored_filings_are_not_given_up(conn):
    gone, stored = "0000000001-26-000009", make_filing(1)
    for _ in range(db.MAX_FETCH_ATTEMPTS):
        db.record_fetch_failure(conn, gone, "boom")
        db.record_fetch_failure(conn, stored.accession_no, "boom")
    db.upsert_filing(conn, stored)  # e.g. fetched by hand since
    assert [r["accession_no"] for r in db.fetch_given_up(conn)] == [gone]

    db.clear_fetch_failure(conn, gone)
    assert db.fetch_given_up(conn) == []


def test_missing_tickers_only_returns_recent_filings_without_one(conn):
    db.upsert_filing(conn, make_filing(1, ticker=None, accepted_at="2026-10-20T09:00:00-04:00"))
    db.upsert_filing(conn, make_filing(2, ticker=None, accepted_at="2026-10-01T09:00:00-04:00"))
    db.upsert_filing(conn, make_filing(3, accepted_at="2026-10-20T09:00:00-04:00"))
    rows = db.missing_tickers(conn, "2026-10-13T00:00:00+00:00")
    assert [r["accession_no"] for r in rows] == ["0000000001-26-000001"]


def test_set_ticker_does_not_overwrite_an_existing_ticker(conn):
    db.upsert_filing(conn, make_filing(1, ticker=None))
    db.upsert_filing(conn, make_filing(2, ticker="OLD"))
    db.set_ticker(conn, "0000000001-26-000001", "EXMP")
    db.set_ticker(conn, "0000000001-26-000002", "NEW")
    tickers = dict(conn.execute("SELECT accession_no, ticker FROM filings").fetchall())
    assert tickers == {"0000000001-26-000001": "EXMP", "0000000001-26-000002": "OLD"}


def _httpx_error_names(cls=httpx.TransportError):
    # Only httpx's own classes: migration 11 cleaned up stores written before Tape defined subclasses.
    own = [cls.__name__] if cls.__module__.startswith("httpx") else []
    return own + [name for sub in cls.__subclasses__() for name in _httpx_error_names(sub)]


def _status_error(status):
    resp = httpx.Response(status, request=httpx.Request("GET", "https://www.sec.gov/Archives/x-index.htm"))
    try:
        resp.raise_for_status()
    except httpx.HTTPStatusError as e:
        return f"{type(e).__name__}: {e}"[:500]
    raise AssertionError(status)


def _v10_store(path, failures):
    old = sqlite3.connect(path)
    old.executescript(db.SCHEMA)
    for script in db.MIGRATIONS[:10]:
        old.executescript(script)
    old.execute("PRAGMA user_version = 10")
    old.executemany(
        "INSERT INTO fetch_failures (accession_no, attempts, last_error, last_attempt_at) "
        "VALUES (?, 3, ?, '2026-10-15T14:00:00Z')", failures)
    old.commit()
    old.close()


def test_outage_fetch_failures_are_forgotten_on_upgrade(tmp_path):
    outage = [f"{name}: EDGAR went away" for name in _httpx_error_names()]
    outage += [_status_error(s) for s in sorted(RETRY_STATUSES)]
    about_the_filing = [_status_error(404), _status_error(403), _status_error(400),
                        "EmptyFilingError: no text found in 0000000001-26-000101",
                        "ValueError: no 8-K document in the index page"]
    path = tmp_path / "v10.db"
    _v10_store(path, [(f"a{i}", e) for i, e in enumerate(outage + about_the_filing)])

    with closing(db.connect(path)) as conn:

        assert sorted(r["last_error"] for r in db.fetch_given_up(conn)) == sorted(about_the_filing)
        assert conn.execute("PRAGMA user_version").fetchone()[0] == len(db.MIGRATIONS)


def _give_up_scoring(conn, f):
    db.upsert_filing(conn, f)
    for _ in range(db.MAX_SCORE_ATTEMPTS):
        db.record_score_failure(conn, f.accession_no, "boom")


def test_retry_given_up_clears_given_up_filings_only(conn):
    a, b, trying = make_filing(1), make_filing(2), make_filing(3)
    _give_up_scoring(conn, a)
    _give_up_scoring(conn, b)
    db.upsert_filing(conn, trying)
    db.record_score_failure(conn, trying.accession_no, "boom")  # below the limit: still being retried

    assert db.retry_given_up(conn) == 2
    assert db.given_up(conn) == []
    assert [r["accession_no"] for r in db.unscored(conn)] == [a.accession_no, b.accession_no, trying.accession_no]
    assert [tuple(r) for r in conn.execute("SELECT accession_no, attempts FROM score_failures")] == [
        (trying.accession_no, 1)]
    assert db.retry_given_up(conn) == 0


def test_retry_given_up_for_one_accession(conn):
    a, b = make_filing(1), make_filing(2)
    _give_up_scoring(conn, a)
    _give_up_scoring(conn, b)

    assert db.retry_given_up(conn, a.accession_no) == 1
    assert [r["accession_no"] for r in db.given_up(conn)] == [b.accession_no]
    assert db.retry_given_up(conn, "0000000000-00-000000") == 0


def test_retry_fetch_given_up_clears_given_up_filings_only(conn):
    gone, other, trying = "0000000001-26-000009", "0000000001-26-000010", "0000000001-26-000011"
    for _ in range(db.MAX_FETCH_ATTEMPTS):
        db.record_fetch_failure(conn, gone, "HTTPStatusError: 404")
        db.record_fetch_failure(conn, other, "EmptyFilingError: no text")
    db.record_fetch_failure(conn, trying, "EmptyFilingError: no text")

    assert db.retry_fetch_given_up(conn, gone) == 1
    assert [r["accession_no"] for r in db.fetch_given_up(conn)] == [other]
    assert db.retry_fetch_given_up(conn) == 1
    assert db.fetch_given_up(conn) == []
    assert [r["accession_no"] for r in conn.execute("SELECT accession_no FROM fetch_failures")] == [trying]


CUT_SINCE = "2026-10-01T00:00:00+00:00"


def _cut(conn, n, accepted_at="2026-10-13T16:05:00-04:00", **kw):
    f = make_filing(n, accepted_at=accepted_at, clean_text="Cut-off release.", truncated=True,
                    cut_at_deadline=True, **kw)
    db.upsert_filing(conn, f)
    return f.accession_no


def _cut_accessions(conn, since=CUT_SINCE, accessions=None):
    return [r["accession_no"] for r in db.cut_at_deadline_since(conn, since, accessions)]


def test_cut_at_deadline_since_lists_only_deadline_cuts_in_the_window(conn):
    old = _cut(conn, 1, accepted_at="2026-09-30T10:00:00-04:00")
    late = _cut(conn, 2, accepted_at="2026-10-14T09:00:00-04:00")
    early = _cut(conn, 3, accepted_at="2026-10-13T09:00:00-04:00")
    db.upsert_filing(conn, make_filing(4, truncated=True))  # size cut
    db.upsert_filing(conn, make_filing(5))  # whole
    assert _cut_accessions(conn) == [early, late]
    assert old not in _cut_accessions(conn)
    assert _cut_accessions(conn, accessions=[late]) == [late]
    assert _cut_accessions(conn, accessions=[]) == []


def test_cut_at_deadline_since_without_a_window_lists_every_deadline_cut(conn):
    old = _cut(conn, 1, accepted_at="2025-01-06T10:00:00-05:00")
    recent = _cut(conn, 2)
    db.upsert_filing(conn, make_filing(3, truncated=True))  # size cut
    assert _cut_accessions(conn, since=None) == [old, recent]
    assert _cut_accessions(conn, since=None, accessions=[old]) == [old]


def test_cut_at_deadline_since_leaves_out_filings_already_reported(conn):
    unrouted = _cut(conn, 1)
    pending = _cut(conn, 2)
    db.upsert_score(conn, make_score(pending, materiality=5.0))
    db.set_route(conn, pending, "now")
    briefed = _cut(conn, 3)
    db.upsert_score(conn, make_score(briefed, materiality=5.0))
    db.set_route(conn, briefed, "now")
    db.save_brief(conn, briefed, "Brief.", "2026-10-13T20:10:00Z")
    digested = _cut(conn, 4)
    db.upsert_score(conn, make_score(digested))
    db.set_route(conn, digested, "digest")
    db.mark_digested(conn, [digested], "2026-10-13T23:00:00Z")
    assert _cut_accessions(conn) == [unrouted, pending]


def test_replace_cut_text_stores_the_full_text_and_queues_it_for_scoring(conn):
    acc = _cut(conn, 1)
    db.upsert_score(conn, make_score(acc, materiality=5.0))
    db.set_route(conn, acc, "now")  # routed, brief not sent yet
    db.record_score_failure(conn, acc, "ValueError: earlier")
    full = make_filing(1, clean_text="The whole release.", items=("2.02",))
    assert db.replace_cut_text(conn, full) == "full"
    row = conn.execute("SELECT clean_text, items, truncated, cut_at_deadline FROM filings").fetchone()
    assert tuple(row) == ("The whole release.", "2.02", 0, 0)
    for table in ("scores", "briefs", "score_failures"):
        assert conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0] == 0
    assert [r["accession_no"] for r in db.unscored(conn)] == [acc]
    assert _cut_accessions(conn) == []


def test_replace_cut_text_keeps_the_score_and_route_when_the_text_is_unchanged(conn):
    # The cut came after the scored text ended: a full download gives the same clean_text, and scoring
    # it again would pay Jev twice for the same input and could flip the route on a fresh score.
    acc = _cut(conn, 1)
    db.upsert_score(conn, make_score(acc, materiality=5.0))
    db.set_route(conn, acc, "now")  # routed, brief not sent yet
    same = make_filing(1, clean_text="Cut-off release.", truncated=False)
    assert db.replace_cut_text(conn, same) == "unchanged"
    row = conn.execute("SELECT clean_text, truncated, cut_at_deadline FROM filings").fetchone()
    assert tuple(row) == ("Cut-off release.", 0, 0)
    assert conn.execute("SELECT route FROM briefs").fetchone()[0] == "now"
    assert conn.execute("SELECT materiality FROM scores").fetchone()[0] == 5.0
    assert db.unscored(conn) == []
    assert _cut_accessions(conn) == []
    assert [r["accession_no"] for r in db.pending_briefs(conn)] == [acc]


def test_replace_cut_text_unchanged_keeps_a_size_cut_and_a_score_failure(conn):
    acc = _cut(conn, 1)
    db.record_score_failure(conn, acc, "ValueError: earlier")
    same = make_filing(1, clean_text="Cut-off release.", truncated=True)
    assert db.replace_cut_text(conn, same) == "unchanged"
    row = conn.execute("SELECT truncated, cut_at_deadline FROM filings").fetchone()
    assert (row["truncated"], row["cut_at_deadline"]) == (1, 0)
    assert conn.execute("SELECT COUNT(*) FROM score_failures").fetchone()[0] == 1


def test_replace_cut_text_keeps_a_size_cut_in_the_new_fetch(conn):
    _cut(conn, 1)
    assert db.replace_cut_text(conn, make_filing(1, clean_text="Longer text.", truncated=True)) == "full"
    row = conn.execute("SELECT truncated, cut_at_deadline FROM filings").fetchone()
    assert (row["truncated"], row["cut_at_deadline"]) == (1, 0)


def test_replace_cut_text_leaves_the_filing_alone_when_cut_again(conn):
    acc = _cut(conn, 1)
    db.upsert_score(conn, make_score(acc))
    again = make_filing(1, clean_text="Cut elsewhere.", truncated=True, cut_at_deadline=True)
    assert db.replace_cut_text(conn, again) is None
    assert conn.execute("SELECT clean_text FROM filings").fetchone()[0] == "Cut-off release."
    assert conn.execute("SELECT COUNT(*) FROM scores").fetchone()[0] == 1


def test_replace_cut_text_refuses_a_reported_whole_or_unknown_filing(conn):
    sent = _cut(conn, 1)
    db.upsert_score(conn, make_score(sent, materiality=5.0))
    db.set_route(conn, sent, "now")
    db.save_brief(conn, sent, "Brief.", "2026-10-13T20:10:00Z")
    db.upsert_filing(conn, make_filing(2, truncated=True))  # size cut only
    for n in (1, 2, 3):
        assert db.replace_cut_text(conn, make_filing(n, clean_text="The whole release.")) is None
    assert conn.execute("SELECT brief_text FROM briefs").fetchone()[0] == "Brief."
    assert conn.execute("SELECT COUNT(*) FROM scores").fetchone()[0] == 1
    assert conn.execute("SELECT COUNT(*) FROM filings").fetchone()[0] == 2
