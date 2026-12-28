import json
import logging
import re
import sqlite3
import sys
from contextlib import closing
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import httpx
import pandas as pd
import pytest
import respx

from tape import db
from tape.cli import (
    BRIEF_CLAIM_MINUTES,
    DIGEST_CLAIM_MINUTES,
    DIGEST_LOOKBACK_HOURS,
    EXIT_TEMPFAIL,
    MAX_WINDOW_DAYS,
    MAX_WINDOW_HOURS,
    _no_prices_text,
    format_digest,
    format_reroute,
    main,
)
from tape.edgar import FEED_URL, EdgarBlockedError
from tape.evaluate import PRICE_LOOKBACK_DAYS
from tape.holidays import nyse_sessions
from tape.lock import digest_lock, pending_lock, pipeline_lock
from tape.notify import API, chunks
from tape.score import DIRECTIONS, EVENTS
from tests.conftest import make_filing, make_score


def _seed(path):
    conn = db.connect(path)
    f = make_filing(1, accepted_at="2999-01-01T09:00:00-05:00")
    db.upsert_filing(conn, f)
    db.upsert_score(conn, make_score(f.accession_no, 4.4, event="mna"))
    db.set_route(conn, f.accession_no, "now")
    conn.commit()
    conn.close()
    return f.accession_no


def test_pending_brief_digest(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    acc = _seed(path)

    assert main(["pending"]) == 0
    pending = json.loads(capsys.readouterr().out)
    assert [p["accession_no"] for p in pending] == [acc]

    assert main(["brief", acc, "--text", "Example Corp agreed to be acquired."]) == 0
    capsys.readouterr()
    main(["pending"])
    assert json.loads(capsys.readouterr().out) == []

    main(["digest", "--hours", "24"])
    out = capsys.readouterr().out
    assert "4.4  EXMP  mna" in out


def test_pending_skips_old_filings(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    conn = db.connect(path)
    old = make_filing(1, accepted_at="2020-01-02T10:00:00-05:00")
    db.upsert_filing(conn, old)
    db.upsert_score(conn, make_score(old.accession_no, 4.9))
    db.set_route(conn, old.accession_no, "now")
    conn.commit()
    conn.close()

    assert main(["pending"]) == 0
    assert json.loads(capsys.readouterr().out) == []
    assert main(["pending", "--max-age-hours", "100000"]) == 0
    assert [p["accession_no"] for p in json.loads(capsys.readouterr().out)] == [old.accession_no]


def test_pending_claim_hides_filings_from_a_second_turn(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    acc = _seed(path)

    assert main(["pending", "--claim"]) == 0
    first = capsys.readouterr()
    assert [p["accession_no"] for p in json.loads(first.out)] == [acc]
    assert first.err == ""

    assert main(["pending", "--claim"]) == 0
    second = capsys.readouterr()
    assert json.loads(second.out) == []
    assert second.err == "note: 1 filing is being briefed by another turn; not listed here\n"

    # A plain listing still shows it, and claims nothing.
    assert main(["pending"]) == 0
    assert [p["accession_no"] for p in json.loads(capsys.readouterr().out)] == [acc]


def test_pending_without_claim_leaves_filings_for_the_agent(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    acc = _seed(path)

    main(["pending"])
    capsys.readouterr()
    assert main(["pending", "--claim"]) == 0
    assert [p["accession_no"] for p in json.loads(capsys.readouterr().out)] == [acc]


def test_pending_claim_expires(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    acc = _seed(path)
    stale = (datetime.now(UTC) - timedelta(minutes=BRIEF_CLAIM_MINUTES + 1)).strftime("%Y-%m-%dT%H:%M:%SZ")
    with closing(db.connect(path)) as conn, db.transaction(conn):
        db.claim_briefs(conn, [acc], stale)

    assert main(["pending", "--claim"]) == 0
    out = capsys.readouterr()
    assert [p["accession_no"] for p in json.loads(out.out)] == [acc]
    assert out.err == ""


def test_pending_claim_then_brief_drops_the_filing(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    acc = _seed(path)

    main(["pending", "--claim"])
    assert main(["brief", acc, "--text", "Example Corp agreed to be acquired."]) == 0
    capsys.readouterr()
    assert main(["pending", "--claim"]) == 0
    out = capsys.readouterr()
    # Briefed, not held: no note about another turn.
    assert json.loads(out.out) == []
    assert out.err == ""


def test_pending_claim_while_another_claims_lists_nothing(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    acc = _seed(path)

    with pending_lock(path):
        assert main(["pending", "--claim"]) == 1
    out = capsys.readouterr()
    assert out.out == ""
    assert "another tape pending is claiming" in out.err
    # Nothing was claimed, so the next turn still gets it.
    assert main(["pending", "--claim"]) == 0
    assert [p["accession_no"] for p in json.loads(capsys.readouterr().out)] == [acc]


def _seed_many(path, n):
    """`n` filings routed now, scores 4.0, 4.1, ...; returns their accession numbers, most material first."""
    with closing(db.connect(path)) as conn, db.transaction(conn):
        accs = []
        for i in range(n):
            f = make_filing(i + 1, accepted_at="2999-01-01T09:00:00-05:00")
            db.upsert_filing(conn, f)
            db.upsert_score(conn, make_score(f.accession_no, 4.0 + i / 10))
            db.set_route(conn, f.accession_no, "now")
            accs.append(f.accession_no)
    return accs[::-1]


def test_pending_claim_limit_claims_only_what_it_lists(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    accs = _seed_many(path, 7)

    assert main(["pending", "--claim", "--limit", "5"]) == 0
    first = capsys.readouterr()
    assert [p["accession_no"] for p in json.loads(first.out)] == accs[:5]
    assert first.err == "note: 2 more filings waiting for a brief; not listed here (--limit 5)\n"

    # The two left out were not claimed: the next turn gets them.
    assert main(["pending", "--claim", "--limit", "5"]) == 0
    second = capsys.readouterr()
    assert [p["accession_no"] for p in json.loads(second.out)] == accs[5:]
    assert second.err == "note: 5 filings are being briefed by another turn; not listed here\n"


def test_pending_limit_without_claim(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    accs = _seed_many(path, 2)

    assert main(["pending", "--limit", "1"]) == 0
    out = capsys.readouterr()
    assert [p["accession_no"] for p in json.loads(out.out)] == accs[:1]
    assert out.err == "note: 1 more filing waiting for a brief; not listed here (--limit 1)\n"
    # Under the limit: everything listed, no note.
    assert main(["pending", "--limit", "5"]) == 0
    out = capsys.readouterr()
    assert [p["accession_no"] for p in json.loads(out.out)] == accs
    assert out.err == ""


def test_pending_rejects_zero_limit(capsys):
    with pytest.raises(SystemExit):
        main(["pending", "--limit", "0"])


def test_pending_rejects_zero_max_age(capsys):
    with pytest.raises(SystemExit):
        main(["pending", "--max-age-hours", "0"])


def test_format_digest_empty():
    assert "nothing material" in format_digest([])


# Friday Nov 13 2026, 6 pm ET.
DIGEST_NOW = datetime(2026, 11, 13, 23, 0, tzinfo=UTC)


def _digest_row(n, materiality=3.5, route="digest", briefed=False, accepted_at="2026-11-13T09:30:00-05:00"):
    return {"ticker": f"T{n}", "company": f"Company {n}", "materiality": materiality, "event": "guidance",
            "direction": "good", "url": f"https://example.com/{n}", "route": route, "briefed": briefed,
            "accepted_at": accepted_at}


def test_format_digest_marks_only_filings_that_already_had_a_brief():
    rows = [_digest_row(1, 4.5, route="now", briefed=True), _digest_row(2, 4.0, route="now"),
            _digest_row(3, 3.0)]
    lines = format_digest(rows, now=DIGEST_NOW).splitlines()[1:]
    assert lines == [
        "[briefed] 4.5  T1  guidance (good)  https://example.com/1",
        "4.0  T2  guidance (good)  https://example.com/2",
        "3.0  T3  guidance (good)  https://example.com/3",
    ]


def test_format_digest_header_counts_one_filing_in_the_singular():
    assert format_digest([_digest_row(1)], now=DIGEST_NOW).splitlines()[0] == "Tape digest: 1 filing worth a look"


def test_format_digest_header_counts_several_filings_in_the_plural():
    rows = [_digest_row(1), _digest_row(2)]
    assert format_digest(rows, now=DIGEST_NOW).splitlines()[0] == "Tape digest: 2 filings worth a look"


def test_format_digest_header_names_a_non_default_window():
    rows = [_digest_row(1), _digest_row(2), _digest_row(3)]
    header = format_digest(rows, hours=72, now=DIGEST_NOW).splitlines()[0]
    assert header == "Tape digest (last 72h): 3 filings worth a look"
    assert format_digest([], hours=72) == "Tape digest (last 72h): nothing material."


def test_format_digest_leaves_todays_filings_undated():
    rows = [_digest_row(1, accepted_at="2026-11-13T00:05:00-05:00"),
            _digest_row(2, accepted_at="2026-11-13T17:40:00-05:00")]
    assert format_digest(rows, now=DIGEST_NOW).splitlines()[1:] == [
        "3.5  T1  guidance (good)  https://example.com/1",
        "3.5  T2  guidance (good)  https://example.com/2",
    ]


def test_format_digest_dates_filings_accepted_before_today_in_et():
    monday = datetime(2026, 11, 16, 22, 0, tzinfo=UTC)
    rows = [_digest_row(1, 4.5, accepted_at="2026-11-16T08:00:00-05:00"),
            _digest_row(2, 4.0, route="now", briefed=True, accepted_at="2026-11-13T16:05:00-05:00"),
            _digest_row(3, 3.0, accepted_at="2026-11-12T11:00:00-05:00")]
    assert format_digest(rows, now=monday).splitlines()[1:] == [
        "4.5  T1  guidance (good)  https://example.com/1",
        "[briefed] 4.0  T2  guidance (good)  Fri Nov 13  https://example.com/2",
        "3.0  T3  guidance (good)  Thu Nov 12  https://example.com/3",
    ]


def test_format_digest_dates_by_the_et_day_not_the_utc_day():
    # 9:30 pm ET Thursday is already Friday in UTC: dated Thursday on Friday's digest...
    late = _digest_row(1, accepted_at="2026-11-13T02:30:00+00:00")
    assert format_digest([late], now=DIGEST_NOW).splitlines()[1] == (
        "3.5  T1  guidance (good)  Thu Nov 12  https://example.com/1")
    # ...and undated on a digest run later that same Thursday evening ET, though UTC has moved on.
    thursday_night = datetime(2026, 11, 13, 4, 0, tzinfo=UTC)
    assert format_digest([late], now=thursday_night).splitlines()[1] == (
        "3.5  T1  guidance (good)  https://example.com/1")


def test_digest_dates_an_older_filing_but_not_a_fresh_one(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    fresh = _route(path, 1, 4.0, hours_ago=0)
    old = _route(path, 2, 3.5, hours_ago=72)

    assert main(["digest"]) == 0
    lines = capsys.readouterr().out.splitlines()[1:]
    with closing(db.connect(path)) as conn:
        accepted = {acc: conn.execute("SELECT accepted_at FROM filings WHERE accession_no = ?", (acc,)).fetchone()[0]
                    for acc in (fresh, old)}
    old_day = datetime.fromisoformat(accepted[old]).astimezone(ZoneInfo("America/New_York")).date()
    assert f"{old_day:%a %b} {old_day.day}" in lines[1]
    assert len(lines[0].split("  ")) == 4  # score, ticker, event, url: no date on today's filing


def test_digest_names_the_window_only_when_hours_is_given(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    _seed(path)

    assert main(["digest"]) == 0
    assert capsys.readouterr().out.splitlines()[0] == "Tape digest: 1 filing worth a look"
    assert main(["digest", "--hours", "72"]) == 0
    assert capsys.readouterr().out.splitlines()[0] == "Tape digest (last 72h): 1 filing worth a look"
    # Asking for the default explicitly reads the same as not asking.
    assert main(["digest", "--hours", str(DIGEST_LOOKBACK_HOURS)]) == 0
    assert capsys.readouterr().out.splitlines()[0] == "Tape digest: 1 filing worth a look"


def test_stats_command(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    _seed(path)

    assert main(["stats", "--days", "3"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].split()[:3] == ["day", "filings", "scored"]
    assert len(lines) == 1 + 3 + 5  # header, one row per day, total, spend, last pass, no runs, undigested
    # The seeded 'now' filing hasn't gone out in a digest yet; stats uses the digest's own lookback.
    assert lines[-1] == "1 routed filing(s) not yet in a digest"


def test_stats_does_not_call_a_run_holding_the_lock_crashed(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    _seed(path)
    conn = db.connect(path)
    db.start_run(conn, "backfill", started_at=(datetime.now(UTC) - timedelta(hours=3)).isoformat())
    conn.close()

    assert main(["stats", "--days", "1"]) == 0
    assert "never finished" in capsys.readouterr().out
    with pipeline_lock(path):
        assert main(["stats", "--days", "1"]) == 0
    assert "never finished" not in capsys.readouterr().out


def test_stats_rejects_zero_days(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("TAPE_DB_PATH", str(tmp_path / "t.db"))
    with pytest.raises(SystemExit):
        main(["stats", "--days", "0"])
    assert "must be at least 1" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("argv", "value"),
    [
        (["stats", "--days", "abc"], "abc"),
        (["backfill", "--days", "1.5"], "1.5"),
        (["digest", "--hours", ""], ""),
        (["pending", "--max-age-hours", "24h"], "24h"),
        (["evaluate", "--days", "ten"], "ten"),
    ],
)
def test_non_numeric_windows_say_a_whole_number_is_expected(argv, value, tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert f"expected a whole number, got {value!r}" in err
    assert "_positive_int" not in err
    assert not path.exists()


@pytest.mark.parametrize(
    "argv",
    [
        ["backfill", "--days", "0"],
        ["backfill", "--days", "-5"],
        ["digest", "--hours", "0"],
        ["digest", "--hours", "-24"],
        ["evaluate", "--days", "0"],
    ],
)
def test_rejects_non_positive_windows_before_touching_store(argv, tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 2
    assert "must be at least 1" in capsys.readouterr().err
    assert not path.exists()


@pytest.mark.parametrize(
    "argv",
    [
        ["backfill", "--days", "1000000"],
        ["stats", "--days", "1000000"],
        ["evaluate", "--days", "36526"],
        ["digest", "--hours", "100000000"],
        ["pending", "--max-age-hours", "876601"],
    ],
)
def test_rejects_windows_too_long_to_compute_before_touching_store(argv, tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert f"must be at most {MAX_WINDOW_DAYS if '--days' in argv else MAX_WINDOW_HOURS}" in err
    assert "Traceback" not in err
    assert not path.exists()


@pytest.mark.parametrize(
    "argv",
    [
        ["stats", "--days", str(MAX_WINDOW_DAYS)],
        ["digest", "--hours", str(MAX_WINDOW_HOURS)],
        ["pending", "--max-age-hours", str(MAX_WINDOW_HOURS)],
    ],
)
def test_longest_window_still_runs(argv, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("TAPE_DB_PATH", str(tmp_path / "t.db"))
    assert main(["init"]) == 0
    assert main(argv) == 0


def _config_env(tmp_path, monkeypatch):
    monkeypatch.setenv("TAPE_DB_PATH", str(tmp_path / "t.db"))
    monkeypatch.setenv("TAPE_USER_AGENT", "Tape test@acme.co")
    monkeypatch.setenv("TYPESAFE_API_KEY", "key")


@pytest.mark.parametrize(
    ("argv", "unset", "setenv", "expected"),
    [
        (["stats"], None, ("TAPE_MAX_CHARS", "abc"), "error: TAPE_MAX_CHARS: expected a whole number, got 'abc'"),
        (["stats"], None, ("TAPE_BRIEF_NOW", "nan"), "error: TAPE_BRIEF_NOW: expected a finite number, got 'nan'"),
        (["run"], None, ("TAPE_USER_AGENT", "Tape"), "error: TAPE_USER_AGENT must include a contact email"),
        (["backfill", "--days", "1"], None, ("TAPE_USER_AGENT", "Tape"), "error: TAPE_USER_AGENT must include"),
        (["run"], "TYPESAFE_API_KEY", None, "error: No API key was provided"),
    ],
)
def test_bad_configuration_is_one_line_and_status_2(argv, unset, setenv, expected, tmp_path, monkeypatch, capsys):
    _config_env(tmp_path, monkeypatch)
    if unset:
        monkeypatch.delenv(unset)
    if setenv:
        monkeypatch.setenv(*setenv)
    assert main(argv) == 2
    err = capsys.readouterr().err
    assert err.startswith(expected)
    assert len(err.strip().splitlines()) == 1


def test_verbose_keeps_the_configuration_traceback(tmp_path, monkeypatch, caplog):
    _config_env(tmp_path, monkeypatch)
    monkeypatch.setenv("TAPE_MAX_CHARS", "abc")
    caplog.set_level(logging.INFO)
    assert main(["-v", "stats"]) == 2
    assert "Traceback" in caplog.text


def test_other_value_errors_are_not_mistaken_for_configuration(tmp_path, monkeypatch):
    _config_env(tmp_path, monkeypatch)
    assert main(["init"]) == 0

    def broken(*_args, **_kwargs):
        raise ValueError("a bug")

    monkeypatch.setattr("tape.stats.collect", broken)
    with pytest.raises(ValueError, match="a bug"):
        main(["stats"])


def test_jev_client_gets_retry_settings(monkeypatch):
    from tape import cli, score
    from tape.config import Settings

    seen = {}
    monkeypatch.setattr(score, "default_client", lambda retry=None: seen.setdefault("retry", retry))
    cli._jev(Settings(jev_max_retries=1, jev_retry_budget_s=10.0))
    assert seen["retry"].max_retries == 1 and seen["retry"].timeout == 10.0


def test_digest_send_delivers_printed_text(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    _seed(path)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "t")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "c")
    sent = []
    monkeypatch.setattr("tape.notify.send_telegram", lambda text: sent.append(text) or 1)

    assert main(["digest", "--send"]) == 0
    out = capsys.readouterr().out
    assert sent == [out.rstrip("\n")]


def test_digest_send_failure_still_prints(tmp_path, monkeypatch, capsys, caplog):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    _seed(path)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "t")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "c")

    def boom(text):
        raise httpx.ConnectError("connection refused")

    monkeypatch.setattr("tape.notify.send_telegram", boom)

    assert main(["digest", "--send"]) == 1
    assert "4.4  EXMP  mna" in capsys.readouterr().out
    assert "digest not sent" in caplog.text
    assert "connection refused" in caplog.text


def _digested(path):
    with closing(db.connect(path)) as conn:
        return {r["accession_no"]: r["digested_at"] for r in conn.execute("SELECT * FROM briefs")}


def _send_digest(monkeypatch, send):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "t")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "c")
    monkeypatch.setattr("tape.notify.send_telegram", send)
    return main(["digest", "--send"])


def test_digest_send_marks_what_it_sent_so_the_next_digest_skips_it(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    acc = _seed(path)

    assert _send_digest(monkeypatch, lambda text: 1) == 0
    assert _digested(path)[acc] is not None
    capsys.readouterr()

    sent = []
    assert _send_digest(monkeypatch, sent.append) == 0
    assert sent == ["Tape digest: nothing material today."]


def test_digest_send_failure_leaves_filings_for_the_next_digest(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    acc = _seed(path)

    def boom(text):
        raise httpx.ConnectError("connection refused")

    assert _send_digest(monkeypatch, boom) == 1
    assert _digested(path) == {acc: None}
    capsys.readouterr()

    sent = []
    assert _send_digest(monkeypatch, sent.append) == 0
    assert "4.4  EXMP  mna" in sent[0]


def test_digest_send_while_another_send_holds_the_lock_sends_nothing(tmp_path, monkeypatch, capsys, caplog):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    acc = _seed(path)
    sent = []

    with digest_lock(path):
        assert _send_digest(monkeypatch, sent.append) == 0
    assert sent == []
    assert capsys.readouterr().out == ""
    assert "already being sent" in caplog.text
    # Left for the send holding the lock to mark, or for the next digest if that one fails.
    assert _digested(path) == {acc: None}


def test_digest_send_makes_no_telegram_request_while_locked(tmp_path, monkeypatch):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    _seed(path)
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "t")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "c")

    with respx.mock(assert_all_called=False) as router, digest_lock(path):
        assert main(["digest", "--send"]) == 0
    assert not router.calls


def test_bare_mark_while_a_send_holds_the_lock_marks_nothing(tmp_path, monkeypatch, capsys):
    # Print-and-mark delivers what it prints, so it mustn't mark rows the running send may still fail on.
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    acc = _seed(path)

    with digest_lock(path):
        assert main(["digest", "--mark"]) == 0
    assert capsys.readouterr().out == ""
    assert _digested(path) == {acc: None}


def test_digest_without_send_still_prints_while_a_send_holds_the_lock(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    _seed(path)

    with digest_lock(path):
        assert main(["digest"]) == 0
    assert "4.4  EXMP  mna" in capsys.readouterr().out


def test_digest_json_while_a_send_holds_the_lock_lists_nothing_and_says_so(tmp_path, monkeypatch, capsys):
    # An empty list would read as a quiet day, so the agent gets an error and tries again.
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    _seed(path)

    with digest_lock(path):
        assert main(["digest", "--json"]) == 1
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "try again" in captured.err


def test_skill_tells_the_agent_what_to_do_when_the_digest_is_busy(tmp_path, monkeypatch, capsys):
    # The skill matches the busy line by its prefix; if the CLI rewords it, the agent stops recognising it.
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    _seed(path)
    with digest_lock(path):
        assert main(["digest", "--json"]) == 1
    err = capsys.readouterr().err
    skill = (Path(__file__).resolve().parent.parent / "skills" / "tape-brief.md").read_text()
    prefix = "error: another tape digest is sending the digest"
    assert err.startswith(prefix)
    assert f"`{prefix}`" in skill


def test_skill_digest_message_size_fits_a_telegram_message():
    # The agent splits the digest by filing count, not length, so the count has to hold for long lines:
    # no ticker, an already briefed filing from an earlier day, the longest event label.
    skill = (Path(__file__).resolve().parent.parent / "skills" / "tape-brief.md").read_text()
    m = re.search(r"at most (\d+) filings per message", skill)
    assert m is not None
    row = {
        "ticker": None, "company": "Consolidated Example Holdings International Group Corporation", "briefed": 1,
        "materiality": 4.4, "event": max(EVENTS, key=len), "direction": max(DIRECTIONS, key=len),
        "accepted_at": "2026-11-13T16:05:00-05:00",
        "url": "https://www.sec.gov/Archives/edgar/data/1234567/000123456726000101/0001234567-26-000101-index.htm",
    }
    text = format_digest([row] * int(m[1]), now=datetime(2026, 11, 16, 23, 0, tzinfo=UTC))
    assert text.count("[briefed]") == int(m[1]) and "Fri Nov 13" in text
    assert len(chunks(text)) == 1


def test_digest_send_releases_the_lock_after_a_failed_send(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    _seed(path)

    def boom(text):
        raise httpx.ConnectError("connection refused")

    assert _send_digest(monkeypatch, boom) == 1
    sent = []
    assert _send_digest(monkeypatch, sent.append) == 0
    assert len(sent) == 1


def test_digest_send_without_credentials_marks_nothing(tmp_path, monkeypatch):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    monkeypatch.delenv("TELEGRAM_BOT_TOKEN", raising=False)
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    acc = _seed(path)
    assert main(["digest", "--send"]) == 1
    assert _digested(path) == {acc: None}


def test_digest_marks_only_with_mark(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    acc = _seed(path)

    assert main(["digest"]) == 0
    assert _digested(path) == {acc: None}
    assert main(["digest", "--mark"]) == 0
    assert "4.4  EXMP  mna" in capsys.readouterr().out
    assert _digested(path)[acc] is not None

    assert main(["digest"]) == 0
    assert capsys.readouterr().out == "Tape digest: nothing material today.\n"


def test_digest_lists_a_filing_routed_after_the_previous_digest(tmp_path, monkeypatch, capsys):
    # Accepted two days ago, before the last digest went out, but only routed since: it used to fall
    # between the two digests' 24-hour windows.
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    with closing(db.connect(path)) as conn:
        f = make_filing(1, accepted_at=(datetime.now(UTC) - timedelta(hours=48)).isoformat())
        db.upsert_filing(conn, f)
        db.upsert_score(conn, make_score(f.accession_no, 3.2, event="guidance"))
        db.set_route(conn, f.accession_no, "digest")
        conn.commit()

    assert main(["digest"]) == 0
    assert "3.2  EXMP  guidance" in capsys.readouterr().out
    assert main(["digest", "--hours", "24"]) == 0
    assert "nothing material" in capsys.readouterr().out


@respx.mock
@pytest.mark.parametrize("status, code", [(200, 0), (401, 1)])
def test_digest_send_keeps_the_token_out_of_verbose_logs(tmp_path, monkeypatch, caplog, status, code):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    _seed(path)
    token = "123456:SECRET"
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", token)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "c")
    respx.post(API.format(token=token)).respond(status, json={"ok": status == 200})
    caplog.set_level(logging.INFO)

    assert main(["-v", "digest", "--send"]) == code
    assert token not in caplog.text


def test_digest_send_without_credentials(tmp_path, monkeypatch, capsys, caplog):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "t")
    monkeypatch.delenv("TELEGRAM_CHAT_ID", raising=False)
    _seed(path)
    called = []
    monkeypatch.setattr("tape.notify.send_telegram", lambda text: called.append(text))

    assert main(["digest", "--send"]) == 1
    assert "4.4  EXMP  mna" in capsys.readouterr().out
    assert called == []
    assert "TELEGRAM_CHAT_ID not set" in caplog.text


@pytest.mark.parametrize("token", ["", "   ", "\n"])
def test_digest_send_treats_blank_token_as_unset(tmp_path, monkeypatch, capsys, caplog, token):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", token)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "c")
    _seed(path)
    called = []
    monkeypatch.setattr("tape.notify.send_telegram", lambda text: called.append(text))

    assert main(["digest", "--send"]) == 1
    assert called == []
    assert "TELEGRAM_BOT_TOKEN not set" in caplog.text


@pytest.mark.parametrize("text", ["", "  \n\t"])
def test_brief_rejects_empty_text(tmp_path, monkeypatch, capsys, text):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    acc = _seed(path)

    assert main(["brief", acc, "--text", text]) == 1
    assert "empty brief" in capsys.readouterr().err
    main(["pending"])
    assert [p["accession_no"] for p in json.loads(capsys.readouterr().out)] == [acc]


def test_brief_rejects_empty_stdin(tmp_path, monkeypatch, capsys):
    import io

    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    acc = _seed(path)
    monkeypatch.setattr("sys.stdin", io.StringIO("\n"))

    assert main(["brief", acc]) == 1
    capsys.readouterr()
    main(["pending"])
    assert [p["accession_no"] for p in json.loads(capsys.readouterr().out)] == [acc]


def test_brief_reads_stdin(tmp_path, monkeypatch, capsys):
    import io

    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    acc = _seed(path)
    monkeypatch.setattr("sys.stdin", io.StringIO("  Example Corp raised guidance.\n"))

    assert main(["brief", acc]) == 0
    with closing(db.connect(path)) as conn:
        row = conn.execute("SELECT brief_text FROM briefs WHERE accession_no = ?", (acc,)).fetchone()
    assert row["brief_text"] == "Example Corp raised guidance."


def test_brief_unknown_accession_is_one_line_error(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    acc = _seed(path)

    assert main(["brief", "0000000000-99-999999", "--text", "Example Corp raised guidance."]) == 1
    captured = capsys.readouterr()
    assert captured.err.strip() == "error: no routed filing 0000000000-99-999999; nothing saved"
    assert "Traceback" not in captured.err
    main(["pending"])
    assert [p["accession_no"] for p in json.loads(capsys.readouterr().out)] == [acc]


def _brief_row(path, acc):
    with closing(db.connect(path)) as conn:
        return dict(conn.execute("SELECT brief_text, sent_at FROM briefs WHERE accession_no = ?", (acc,)).fetchone())


def test_brief_twice_is_refused_and_keeps_the_first(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    acc = _seed(path)
    assert main(["brief", acc, "--text", "Example Corp agreed to be acquired."]) == 0
    first = _brief_row(path, acc)
    capsys.readouterr()

    assert main(["brief", acc, "--text", "Example Corp raised guidance."]) == 1
    captured = capsys.readouterr()
    assert captured.err.strip() == (
        f"error: {acc} already has a brief; nothing saved (use --replace to correct it)"
    )
    assert captured.out == ""
    assert _brief_row(path, acc) == first


def test_brief_replace_changes_text_and_keeps_sent_at(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    acc = _seed(path)
    assert main(["brief", acc, "--text", "Example Corp agreed to be acquired."]) == 0
    with closing(db.connect(path)) as conn:
        conn.execute("UPDATE briefs SET sent_at = '2026-01-02T15:00:00Z' WHERE accession_no = ?", (acc,))
        conn.commit()
    capsys.readouterr()

    assert main(["brief", acc, "--replace", "--text", "Example Corp agreed to be acquired for $12 a share."]) == 0
    assert capsys.readouterr().out.strip() == f"replaced brief for {acc}"
    assert _brief_row(path, acc) == {
        "brief_text": "Example Corp agreed to be acquired for $12 a share.",
        "sent_at": "2026-01-02T15:00:00Z",
    }


@pytest.mark.parametrize("route", ["digest", "log"])
def test_brief_for_filing_not_routed_now_is_refused(tmp_path, monkeypatch, capsys, route):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    acc = _seed(path)
    with closing(db.connect(path)) as conn:
        db.set_route(conn, acc, route)
        conn.commit()

    assert main(["brief", acc, "--text", "Example Corp raised guidance."]) == 1
    captured = capsys.readouterr()
    assert captured.err.strip() == f"error: {acc} is routed {route}, not now; nothing saved"
    assert "Traceback" not in captured.err
    assert _brief_row(path, acc)["brief_text"] is None


def test_evaluate_with_too_few_outcomes_exits_cleanly(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    _seed(path)
    out = tmp_path / "eval.json"

    assert main(["evaluate", "--skip-prices", "--out", str(out)]) == 0
    assert "not enough outcomes to evaluate yet: 0 of 20" in capsys.readouterr().out
    assert not out.exists()


def test_evaluate_with_too_few_outcomes_keeps_earlier_report(tmp_path, monkeypatch):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    _seed(path)
    out = tmp_path / "eval.json"
    out.write_text('{"n": 25}')

    assert main(["evaluate", "--skip-prices", "--out", str(out)]) == 0
    assert out.read_text() == '{"n": 25}'


def test_dashboard_survives_a_truncated_report(tmp_path, monkeypatch, capsys, caplog):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    _seed(path)
    report = tmp_path / "eval.json"
    report.write_text('{"n": 25, "gap')
    out = tmp_path / "dash.html"

    assert main(["dashboard", "--out", str(out), "--report", str(report)]) == 0
    assert out.read_text().startswith("<!doctype html>")
    assert "ignoring unreadable eval report" in caplog.text


@pytest.mark.parametrize("command", ["evaluate", "dashboard"])
@pytest.mark.parametrize("out", ["/", "out/", ".", "..", "out/..", ""])
def test_out_that_names_no_file_is_rejected_before_touching_store(command, out, tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    with pytest.raises(SystemExit) as exc:
        main([command, "--out", out])
    assert exc.value.code == 2
    err = capsys.readouterr().err
    assert f"expected a file path, got {out!r}" in err
    assert "Traceback" not in err
    assert not path.exists()


def test_out_in_a_subfolder_is_accepted(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    _seed(path)
    out = tmp_path / "site" / "dash.html"

    assert main(["dashboard", "--out", str(out)]) == 0
    assert out.read_text().startswith("<!doctype html>")


def test_dashboard_write_failure_is_one_line_and_keeps_the_old_page(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    _seed(path)
    out = tmp_path / "dash.html"
    out.write_text("old page")

    def full_disk(*a, **kw):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("os.fsync", full_disk)
    assert main(["dashboard", "--out", str(out)]) == 1

    captured = capsys.readouterr()
    assert captured.err.strip() == f"error: could not write {out}: No space left on device"
    assert "Traceback" not in captured.err
    assert "wrote" not in captured.out
    assert out.read_text() == "old page"
    assert [p.name for p in tmp_path.iterdir() if p.name.endswith(".tmp")] == []


def test_dashboard_out_that_is_an_existing_folder_fails_cleanly(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    _seed(path)
    (tmp_path / "site").mkdir()

    assert main(["dashboard", "--out", str(tmp_path / "site")]) == 1
    err = capsys.readouterr().err
    assert err.startswith(f"error: could not write {tmp_path / 'site'}: ")
    assert "Traceback" not in err


def test_dashboard_out_under_a_file_fails_cleanly(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    _seed(path)
    (tmp_path / "eval.json").write_text("{}")
    out = tmp_path / "eval.json" / "dash.html"

    assert main(["dashboard", "--out", str(out)]) == 1
    assert capsys.readouterr().err.startswith(f"error: could not write {out}: ")


def _seed_outcomes(path, n=25):
    conn = db.connect(path)
    for i in range(n):
        f = make_filing(100 + i, ticker=f"T{i}")  # one filing per company-day, so none fold together
        db.upsert_filing(conn, f)
        db.upsert_score(conn, make_score(f.accession_no, 1.0 + i % 5))
        ar = 0.01 * (1 + i % 5)
        conn.execute("INSERT INTO outcomes VALUES (?, '2026-10-06', ?, 0.0, ?, ?)", (f.accession_no, ar, ar, ar))
    conn.commit()
    conn.close()


class _RaisingPrices:
    def closes(self, tickers, start, end):
        raise httpx.ConnectError("yahoo is down")


class _EmptyPrices:
    def closes(self, tickers, start, end):
        return pd.DataFrame()


class _NoMarketPrices:
    def closes(self, tickers, start, end):
        return pd.DataFrame({"EXMP": [50.0, 45.0]}, index=[date(2026, 10, 5), date(2026, 10, 6)])


@pytest.mark.parametrize("source", [_RaisingPrices, _EmptyPrices, _NoMarketPrices])
def test_evaluate_reports_from_stored_outcomes_when_prices_fail(source, tmp_path, monkeypatch, capsys, caplog):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    _seed(path)  # scored and unpriced, so the run has to ask for prices
    _seed_outcomes(path)
    monkeypatch.setattr("tape.evaluate.YFinancePrices", source)
    out = tmp_path / "eval.json"

    with caplog.at_level(logging.WARNING, logger="tape.cli"):
        assert main(["evaluate", "--out", str(out)]) == 0

    assert "prices unavailable; no outcomes added" in capsys.readouterr().out
    assert "price download failed" in caplog.text
    assert json.loads(out.read_text())["n"] == 25


def test_evaluate_report_write_failure_keeps_outcomes_and_says_so(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    _seed_outcomes(path)
    (tmp_path / "eval.json").mkdir()

    assert main(["evaluate", "--skip-prices", "--out", str(tmp_path / "eval.json")]) == 1

    captured = capsys.readouterr()
    assert "Traceback" not in captured.err
    assert captured.err.startswith(f"error: could not write {tmp_path / 'eval.json'}: ")
    assert "Filings evaluated: 25" in captured.out  # the report still reaches the job log


def test_evaluate_says_how_many_scored_filings_were_never_priced(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    _seed_outcomes(path)
    conn = db.connect(path)
    # Old enough to price whenever the test runs; one ticker Yahoo doesn't carry, one with none.
    for n, ticker in ((900, "ABC-PA"), (901, None)):
        f = make_filing(n, ticker=ticker, accepted_at="2026-10-01T10:00:00-04:00")
        db.upsert_filing(conn, f)
        db.upsert_score(conn, make_score(f.accession_no))
    conn.commit()
    conn.close()
    out = tmp_path / "eval.json"

    assert main(["evaluate", "--skip-prices", "--out", str(out)]) == 0

    assert "Filings evaluated: 25 (1 scored filing not priced, 1 with no ticker)" in capsys.readouterr().out
    report = json.loads(out.read_text())
    assert (report["unpriced"], report["no_ticker"]) == (1, 1)


def test_evaluate_folds_same_day_filings_of_one_company(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    _seed_outcomes(path)
    conn = db.connect(path)
    # Two more 8-Ks from T0 on its event day, less material than its seeded one: the same move, not new draws.
    for n in (950, 951):
        f = make_filing(n, ticker="T0")
        db.upsert_filing(conn, f)
        db.upsert_score(conn, make_score(f.accession_no, 0.5))
        conn.execute("INSERT INTO outcomes VALUES (?, '2026-10-06', 0.01, 0.0, 0.01, 0.01)", (f.accession_no,))
    conn.commit()
    conn.close()
    out = tmp_path / "eval.json"

    assert main(["evaluate", "--skip-prices", "--out", str(out)]) == 0

    assert ("Filings evaluated: 25 (2 same-day filings folded into the company's most material one)"
            in capsys.readouterr().out)
    report = json.loads(out.read_text())
    assert (report["n"], report["same_day_folded"]) == (25, 2)


def test_evaluate_without_yfinance_is_a_configuration_error(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    _seed(path)
    monkeypatch.setitem(sys.modules, "yfinance", None)  # makes the import raise ImportError

    assert main(["evaluate", "--out", str(tmp_path / "eval.json")]) == 2

    captured = capsys.readouterr()
    assert captured.err.startswith("error: yfinance is not installed")
    assert "prices unavailable" not in captured.out


class _Stop(Exception):
    pass


@pytest.mark.parametrize(("argv", "expected"), [([], PRICE_LOOKBACK_DAYS), (["--days", "140"], 140)])
def test_evaluate_passes_lookback_to_compute_outcomes(argv, expected, tmp_path, monkeypatch):
    monkeypatch.setenv("TAPE_DB_PATH", str(tmp_path / "t.db"))
    assert main(["init"]) == 0
    seen = {}

    def fake_compute(conn, prices, lookback_days, **_kw):
        seen["days"] = lookback_days
        raise _Stop

    monkeypatch.setattr("tape.evaluate.compute_outcomes", fake_compute)
    with pytest.raises(_Stop):
        main(["evaluate", *argv])
    assert seen["days"] == expected


@pytest.mark.parametrize("argv", [["run"], ["backfill", "--days", "1"]])
def test_edgar_commands_require_a_contact_user_agent(argv, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("TAPE_DB_PATH", str(tmp_path / "t.db"))
    monkeypatch.delenv("TAPE_USER_AGENT", raising=False)

    def no_network(*_a, **_k):
        raise AssertionError("EDGAR should not be contacted")

    monkeypatch.setattr("tape.edgar.Edgar.get", no_network)
    assert main(argv) == 2
    assert "TAPE_USER_AGENT" in capsys.readouterr().err


def test_commands_without_edgar_ignore_the_user_agent(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    monkeypatch.delenv("TAPE_USER_AGENT", raising=False)
    _seed(path)
    assert main(["stats"]) == 0
    assert main(["pending"]) == 0
    assert main(["digest"]) == 0


@pytest.mark.parametrize(("argv", "expected"), [(["run"], 0), (["backfill", "--days", "1"], 1)])
def test_pipeline_commands_skip_when_another_pass_holds_the_lock(argv, expected, tmp_path, monkeypatch,
                                                                  capsys):
    from tape.lock import pipeline_lock

    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))

    def no_pass(*_a, **_k):
        raise AssertionError("no EDGAR or Jev work while another pass holds the lock")

    monkeypatch.setattr("tape.cli._edgar", no_pass)
    monkeypatch.setattr("tape.cli._jev", no_pass)
    with pipeline_lock(path):
        assert main(argv) == expected
    assert capsys.readouterr().err.strip() == (
        "another tape run or backfill is in progress; skipping this pass")


def test_pipeline_lock_is_released_after_a_pass_that_raises(tmp_path, monkeypatch):
    from tape.lock import pipeline_lock

    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))

    def boom(*_a, **_k):
        raise RuntimeError("EDGAR exploded")

    monkeypatch.setattr("tape.cli._edgar", boom)
    with pytest.raises(RuntimeError):
        main(["run"])
    with pipeline_lock(path):
        pass


def test_read_only_commands_run_while_a_pass_holds_the_lock(tmp_path, monkeypatch, capsys):
    from tape.lock import pipeline_lock

    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    acc = _seed(path)
    with pipeline_lock(path):
        assert main(["stats"]) == 0
        assert main(["pending"]) == 0
        assert main(["digest"]) == 0
        assert main(["brief", acc, "--text", "Example Corp agreed to be acquired."]) == 0


BLOCK_PAGE = "<html><body>Request Rate Threshold Exceeded</body></html>"


def _edgar_env(tmp_path, monkeypatch):
    from tests.fakes import FakeJev

    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    monkeypatch.setenv("TAPE_USER_AGENT", "Tape test@acme.co")
    monkeypatch.setattr("tape.edgar.time.sleep", lambda _s: None)
    jev = FakeJev()
    monkeypatch.setattr("tape.cli._jev", lambda _settings: jev)
    return path


def _runs(path):
    conn = db.connect(path)
    try:
        return [dict(r) for r in conn.execute("SELECT * FROM runs ORDER BY id")]
    finally:
        conn.close()


@respx.mock
def test_blocked_backfill_is_one_line_and_tempfail(tmp_path, monkeypatch, capsys):
    path = _edgar_env(tmp_path, monkeypatch)
    respx.get(url__regex=r"/daily-index/").respond(403, text=BLOCK_PAGE)

    assert main(["backfill", "--days", "7"]) == EXIT_TEMPFAIL

    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "EDGAR is blocking requests from this host; try again in about 10 minutes\n"
    (run,) = _runs(path)
    assert run["kind"] == "backfill" and run["blocked"] == 1
    assert run["error"].startswith("EdgarBlockedError:")


@respx.mock
def test_blocked_backfill_keeps_traceback_in_verbose_log(tmp_path, monkeypatch, capsys, caplog):
    _edgar_env(tmp_path, monkeypatch)
    respx.get(url__regex=r"/daily-index/").respond(403, text=BLOCK_PAGE)

    with caplog.at_level(logging.INFO, logger="tape.cli"):
        assert main(["-v", "backfill", "--days", "7"]) == EXIT_TEMPFAIL
    (record,) = [r for r in caplog.records if r.name == "tape.cli"]
    assert record.exc_info and record.exc_info[0] is EdgarBlockedError


def test_blocked_run_is_one_line_and_tempfail(tmp_path, monkeypatch, capsys):
    path = _edgar_env(tmp_path, monkeypatch)

    def blocked_pass(*_a, **_k):
        raise EdgarBlockedError("blocked", request=httpx.Request("GET", FEED_URL),
                                response=httpx.Response(403, text=BLOCK_PAGE))

    monkeypatch.setattr("tape.pipeline.run_pass", blocked_pass)
    assert main(["run"]) == EXIT_TEMPFAIL
    captured = capsys.readouterr()
    assert captured.out == "" and "EDGAR is blocking requests" in captured.err
    assert "Traceback" not in captured.err
    assert path.exists()


def test_other_errors_still_raise(tmp_path, monkeypatch):
    _edgar_env(tmp_path, monkeypatch)

    def broken(*_a, **_k):
        raise RuntimeError("bug")

    monkeypatch.setattr("tape.pipeline.backfill", broken)
    with pytest.raises(RuntimeError, match="bug"):
        main(["backfill", "--days", "1"])


@respx.mock
def test_run_with_feed_down_is_one_line_and_tempfail(tmp_path, monkeypatch, capsys):
    path = _edgar_env(tmp_path, monkeypatch)
    feed = respx.get(FEED_URL).respond(503)

    assert main(["run"]) == EXIT_TEMPFAIL

    assert feed.call_count > 1  # Edgar.get retried before giving up
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err.startswith("EDGAR request failed (") and captured.err.endswith("; try again later\n")
    assert "Traceback" not in captured.err
    (run,) = _runs(path)
    assert run["kind"] == "pass" and run["error"].startswith("HTTPStatusError:") and not run["blocked"]


@respx.mock
def test_run_with_feed_down_scores_stored_filings_and_is_tempfail(tmp_path, monkeypatch, capsys):
    path = _edgar_env(tmp_path, monkeypatch)
    with closing(db.connect(path)) as conn:
        db.upsert_filing(conn, make_filing(1))
        conn.commit()
    respx.get(FEED_URL).mock(side_effect=httpx.ReadTimeout("timed out"))

    assert main(["run"]) == EXIT_TEMPFAIL

    assert capsys.readouterr().err.startswith("EDGAR request failed (timed out)")
    (run,) = _runs(path)
    assert run["scored"] == 1 and run["error"].startswith("ReadTimeout:")


@respx.mock
def test_backfill_with_edgar_unreachable_is_tempfail(tmp_path, monkeypatch, capsys):
    path = _edgar_env(tmp_path, monkeypatch)
    respx.get(url__regex=r"/daily-index/").mock(side_effect=httpx.ConnectTimeout("timed out"))

    assert main(["backfill", "--days", "7"]) == EXIT_TEMPFAIL

    assert "EDGAR request failed (timed out)" in capsys.readouterr().err
    (run,) = _runs(path)
    assert run["error"].startswith("ConnectTimeout:")


def _read_commands(tmp_path):
    out = tmp_path / "out"
    return [
        (["pending"], 0),
        (["digest"], 0),
        (["stats"], 0),
        (["reroute"], 0),
        (["evaluate", "--skip-prices", "--out", str(out / "eval.json")], 0),
        (["dashboard", "--out", str(out / "d.html"), "--report", str(out / "eval.json")], 0),
        # Reaches the store and reports the unknown filing, rather than the missing store.
        (["brief", "0000000001-26-000001", "--text", "x"], 1),
    ]


@pytest.mark.parametrize("index", range(7))
def test_read_commands_refuse_a_missing_store(index, tmp_path, monkeypatch, capsys):
    path = tmp_path / "wrong" / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    argv, _ = _read_commands(tmp_path)[index]

    assert main(argv) == 2

    captured = capsys.readouterr()
    assert captured.err == (f"error: no Tape store at {path}; check TAPE_DB_PATH, or run tape init to create one\n")
    assert captured.out == ""
    assert not path.parent.exists()


def test_digest_send_with_a_missing_store_tells_nobody(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("TAPE_DB_PATH", str(tmp_path / "t.db"))
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "t")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "c")

    with respx.mock(assert_all_called=False) as router:
        assert main(["digest", "--send"]) == 2
    assert not router.calls
    assert "nothing material" not in capsys.readouterr().out


@pytest.mark.parametrize("index", range(7))
def test_read_commands_work_after_init(index, tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("TAPE_DB_PATH", str(tmp_path / "t.db"))
    assert main(["init"]) == 0
    capsys.readouterr()
    argv, status = _read_commands(tmp_path)[index]

    assert main(argv) == status
    assert "no Tape store" not in capsys.readouterr().err


@pytest.mark.parametrize("argv", [["init"], ["run"], ["stats"]])
def test_a_store_from_a_newer_tape_is_refused_with_one_line(tmp_path, monkeypatch, capsys, argv):
    path = tmp_path / "t.db"
    with closing(db.connect(path)) as conn:
        conn.execute(f"PRAGMA user_version = {len(db.MIGRATIONS) + 1}")
    monkeypatch.setenv("TAPE_DB_PATH", str(path))

    with respx.mock(assert_all_called=False) as router:
        assert main(argv) == 2
    assert not router.calls

    captured = capsys.readouterr()
    assert captured.err == (
        f"error: the Tape store at {path} has schema version {len(db.MIGRATIONS) + 1}, newer than this Tape "
        f"knows ({len(db.MIGRATIONS)}); upgrade Tape to use it\n"
    )
    assert captured.out == ""


def test_init_creates_the_store_and_its_folder(tmp_path, monkeypatch, capsys):
    path = tmp_path / "data" / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))

    assert main(["init"]) == 0

    assert path.is_file()
    assert f"store ready at {path}" in capsys.readouterr().out


@respx.mock
def test_run_creates_a_missing_store(tmp_path, monkeypatch):
    path = _edgar_env(tmp_path, monkeypatch)
    assert not path.exists()
    respx.get(FEED_URL).mock(return_value=httpx.Response(503))
    # Status doesn't matter here: the store has to exist for the run to be recorded either way.
    main(["run"])
    assert path.is_file()


def test_format_reroute_lists_moves_then_totals():
    from collections import Counter

    from tape.pipeline import RerouteReport

    report = RerouteReport(
        totals=Counter(now=37, digest=412, log=8123),
        moves=Counter({("digest", "now"): 12, (None, "log"): 3, ("now", "digest"): 12}),
    )

    assert format_reroute(report).splitlines() == [
        "digest -> now: 12",
        "now -> digest: 12",
        "new -> log: 3",
        "27 changed; routes now: now 37, digest 412, log 8123",
    ]


def test_format_reroute_says_when_nothing_moved():
    from collections import Counter

    from tape.pipeline import RerouteReport

    out = format_reroute(RerouteReport(totals=Counter(log=4)))

    assert out.splitlines() == ["no routes changed", "0 changed; routes now: log 4"]


def test_reroute_prints_the_moves(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    _seed(path)  # materiality 4.4, routed 'now'
    monkeypatch.setenv("TAPE_BRIEF_NOW", "4.5")

    assert main(["reroute"]) == 0

    assert capsys.readouterr().out.splitlines()[0] == "now -> digest: 1"


def test_reroute_dry_run_prints_moves_without_writing(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    acc = _seed(path)
    monkeypatch.setenv("TAPE_BRIEF_NOW", "4.5")

    assert main(["reroute", "--dry-run"]) == 0

    out = capsys.readouterr().out.splitlines()
    assert out[:2] == ["dry run, nothing written", "now -> digest: 1"]
    with closing(db.connect(path)) as conn:
        assert conn.execute("SELECT route FROM briefs WHERE accession_no = ?", (acc,)).fetchone()[0] == "now"


def test_reroute_waits_for_a_running_pass(tmp_path, monkeypatch, capsys):
    from tape.lock import pipeline_lock

    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    acc = _seed(path)  # materiality 4.4, routed 'now'
    monkeypatch.setenv("TAPE_BRIEF_NOW", "4.5")

    with pipeline_lock(path):
        assert main(["reroute"]) == 1

    assert capsys.readouterr().err.strip() == (
        "another tape run or backfill is in progress; nothing rerouted; try again when it finishes")
    with closing(db.connect(path)) as conn:
        assert conn.execute("SELECT route FROM briefs WHERE accession_no = ?", (acc,)).fetchone()[0] == "now"


def test_reroute_dry_run_needs_no_lock(tmp_path, monkeypatch, capsys):
    from tape.lock import pipeline_lock

    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    _seed(path)
    monkeypatch.setenv("TAPE_BRIEF_NOW", "4.5")

    with pipeline_lock(path):
        assert main(["reroute", "--dry-run"]) == 0

    assert capsys.readouterr().out.splitlines()[:2] == ["dry run, nothing written", "now -> digest: 1"]


def _given_up_store(path):
    conn = db.connect(path)
    stuck = make_filing(1)
    db.upsert_filing(conn, stuck)
    for _ in range(db.MAX_SCORE_ATTEMPTS):
        db.record_score_failure(conn, stuck.accession_no, "KeyError: 'materiality'", at="2026-11-05T15:00:00Z")
    gone = "0000000001-26-000099"
    for _ in range(db.MAX_FETCH_ATTEMPTS):
        db.record_fetch_failure(conn, gone, "HTTPStatusError: 404", at="2026-11-05T16:00:00Z")
    conn.commit()
    conn.close()
    return stuck.accession_no, gone


def _counts(path):
    with closing(db.connect(path)) as conn:
        return len(db.given_up(conn)), len(db.fetch_given_up(conn))


def test_retry_lists_given_up_filings_without_clearing_them(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    stuck, gone = _given_up_store(path)

    assert main(["retry"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        f"score  {stuck}  attempts=3  2026-11-05T15:00:00Z  KeyError: 'materiality'",
        f"fetch  {gone}  attempts=3  2026-11-05T16:00:00Z  HTTPStatusError: 404",
    ]
    assert main(["retry", "--accession", gone]) == 0
    assert capsys.readouterr().out.split()[:2] == ["fetch", gone]
    assert _counts(path) == (1, 1)


def test_retry_prints_each_given_up_filing_on_one_line(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    stuck, gone = _given_up_store(path)
    with closing(db.connect(path)) as conn, conn:
        # Stored before errors were collapsed on the way in.
        conn.execute("UPDATE fetch_failures SET last_error = ?",
                     ("HTTPStatusError: Client error '404 Not Found'\nFor more information check: https://x",))

    assert main(["retry"]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2
    assert lines[1] == (f"fetch  {gone}  attempts=3  2026-11-05T16:00:00Z  "
                        "HTTPStatusError: Client error '404 Not Found' For more information check: https://x")


def test_retry_with_nothing_given_up(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    db.connect(path).close()
    assert main(["retry"]) == 0
    assert capsys.readouterr().out.strip() == "nothing given up"


def test_commands_leave_planner_statistics_in_the_store(tmp_path, monkeypatch):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    with closing(db.connect(path)) as conn:
        for n in range(20):
            db.upsert_filing(conn, make_filing(n))
        conn.commit()
    assert main(["retry"]) == 0
    with closing(sqlite3.connect(path)) as raw:
        assert raw.execute("SELECT 1 FROM sqlite_master WHERE name = 'sqlite_stat1'").fetchone()


@pytest.mark.parametrize(("flags", "message", "left"), [
    (["--score"], "cleared 1 to score;", (0, 1)),
    (["--fetch"], "cleared 1 to fetch;", (1, 0)),
    (["--score", "--fetch"], "cleared 1 to score, 1 to fetch;", (0, 0)),
])
def test_retry_clears_each_kind(flags, message, left, tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    _given_up_store(path)
    assert main(["retry", *flags]) == 0
    assert capsys.readouterr().out.startswith(message)
    assert _counts(path) == left


def test_retry_one_accession(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    stuck, gone = _given_up_store(path)
    assert main(["retry", "--score", "--fetch", "--accession", gone]) == 0
    assert capsys.readouterr().out.startswith("cleared 0 to score, 1 to fetch;")
    assert _counts(path) == (1, 0)


@pytest.mark.parametrize("flags", [[], ["--score"], ["--fetch"], ["--score", "--fetch"]])
def test_retry_unknown_accession_is_an_error(flags, tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    _given_up_store(path)
    assert main(["retry", *flags, "--accession", "0000000000-00-000000"]) == 1
    out, err = capsys.readouterr()
    assert out == ""
    assert err.startswith("error: 0000000000-00-000000 is not a given-up filing")
    assert _counts(path) == (1, 1)


def test_retry_needs_an_existing_store(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    assert main(["retry", "--score"]) == 2
    assert not path.exists()


def _cut_store(path, days_ago=1):
    """A store with one filing cut at the deadline, accepted `days_ago` days ago, at the fixture's index URL."""
    from tests.test_edgar import INDEX

    accepted = (datetime.now(UTC) - timedelta(days=days_ago)).isoformat(timespec="seconds")
    f = make_filing(101, cik="0000000001", url=INDEX, accepted_at=accepted, clean_text="Cut-off release.",
                    truncated=True, cut_at_deadline=True)
    with closing(db.connect(path)) as conn, conn:
        db.upsert_filing(conn, f)
        db.upsert_score(conn, make_score(f.accession_no))
        db.set_route(conn, f.accession_no, "log")
    return f.accession_no, accepted


def test_retry_lists_deadline_cut_filings(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    acc, accepted = _cut_store(path)
    assert main(["retry"]) == 0
    assert capsys.readouterr().out.splitlines() == [
        f"cut    {acc}  accepted {accepted}  text cut off at the download deadline"]
    assert main(["retry", "--accession", acc]) == 0
    assert capsys.readouterr().out.split()[:2] == ["cut", acc]


def test_retry_lists_deadline_cut_filings_only_in_the_window(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    acc, _ = _cut_store(path, days_ago=10)
    assert main(["retry"]) == 0
    assert capsys.readouterr().out.strip() == "nothing given up"
    assert main(["retry", "--days", "14"]) == 0
    assert capsys.readouterr().out.split()[:2] == ["cut", acc]


def test_retry_lists_a_deadline_cut_filing_named_by_accession_outside_the_window(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    acc, _ = _cut_store(path, days_ago=10)
    assert main(["retry", "--accession", acc]) == 0
    assert capsys.readouterr().out.split()[:2] == ["cut", acc]


@respx.mock
def test_retry_truncated_fetches_a_filing_named_by_accession_outside_the_window(tmp_path, monkeypatch, capsys):
    from tests.test_edgar import _mock_filing

    path = _edgar_env(tmp_path, monkeypatch)
    acc, _ = _cut_store(path, days_ago=30)
    _mock_filing(respx)
    assert main(["retry", "--truncated", "--accession", acc]) == 0
    assert capsys.readouterr().out.startswith("fetched 1 in full")
    with closing(db.connect(path)) as conn:
        assert [r["accession_no"] for r in db.unscored(conn)] == [acc]


def test_retry_truncated_with_score_on_an_accession_that_is_not_cut(tmp_path, monkeypatch, capsys):
    path = _edgar_env(tmp_path, monkeypatch)
    stuck, _ = _given_up_store(path)
    assert main(["retry", "--truncated", "--score", "--accession", stuck]) == 0
    assert capsys.readouterr().out.splitlines() == [
        "cleared 1 to score; the next pass retries them", f"{stuck} is not deadline-cut; nothing re-fetched"]


@respx.mock
def test_retry_truncated_fetches_again_and_queues_for_scoring(tmp_path, monkeypatch, capsys):
    from tests.test_edgar import _mock_filing

    path = _edgar_env(tmp_path, monkeypatch)
    acc, _ = _cut_store(path)
    _mock_filing(respx)
    assert main(["retry", "--truncated"]) == 0
    assert capsys.readouterr().out.startswith("fetched 1 in full (the next pass scores them again); 0 cut off again")
    with closing(db.connect(path)) as conn:
        assert "interim Chief Executive Officer" in conn.execute("SELECT clean_text FROM filings").fetchone()[0]
        assert [r["accession_no"] for r in db.unscored(conn)] == [acc]
    assert main(["retry", "--truncated"]) == 0
    assert capsys.readouterr().out.strip() == "no deadline-cut filings in the last 7 days"


@respx.mock
def test_retry_truncated_counts_filings_whose_text_came_back_unchanged(tmp_path, monkeypatch, capsys):
    from tests.test_edgar import _mock_filing

    path = _edgar_env(tmp_path, monkeypatch)
    acc, _ = _cut_store(path)
    _mock_filing(respx)
    assert main(["retry", "--truncated"]) == 0
    capsys.readouterr()
    # Flag it as cut again with the full text already stored, as a filing whose cut came after the
    # scored text ended was, and score it: a second full fetch finds nothing new.
    with closing(db.connect(path)) as conn, conn:
        conn.execute("UPDATE filings SET cut_at_deadline = 1")
        db.upsert_score(conn, make_score(acc))
        db.set_route(conn, acc, "log")
    assert main(["retry", "--truncated"]) == 0
    assert capsys.readouterr().out == ("fetched 0 in full (the next pass scores them again); "
                                       "1 in full with unchanged text (scores kept); 0 cut off again, 0 failed\n")
    with closing(db.connect(path)) as conn:
        assert db.unscored(conn) == []
        assert conn.execute("SELECT cut_at_deadline FROM filings").fetchone()[0] == 0


def test_retry_truncated_waits_for_a_running_pass(tmp_path, monkeypatch, capsys):
    from tape.lock import pipeline_lock

    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    monkeypatch.setenv("TAPE_USER_AGENT", "Tape test@acme.co")
    _cut_store(path)
    with pipeline_lock(path):
        assert main(["retry", "--truncated"]) == 1
    assert "nothing re-fetched" in capsys.readouterr().err
    with closing(db.connect(path)) as conn:
        assert conn.execute("SELECT cut_at_deadline FROM filings").fetchone()[0] == 1


def test_retry_truncated_with_nothing_cut_is_one_quiet_line(tmp_path, monkeypatch, capsys):
    # The 6:30 am job runs this every weekday; most mornings there is nothing to fetch, and the job
    # log should say so in one line without touching EDGAR (respx isn't active: any request would fail).
    path = _edgar_env(tmp_path, monkeypatch)
    with closing(db.connect(path)) as conn, conn:
        db.upsert_filing(conn, make_filing(1))
    assert main(["retry", "--truncated"]) == 0
    captured = capsys.readouterr()
    assert captured.out == "no deadline-cut filings in the last 7 days\n"
    assert captured.err == ""


@respx.mock
def test_retry_truncated_blocked_is_one_line_and_tempfail(tmp_path, monkeypatch, capsys):
    from tests.test_edgar import INDEX

    path = _edgar_env(tmp_path, monkeypatch)
    _cut_store(path)
    respx.get(INDEX).respond(403, text=BLOCK_PAGE)

    assert main(["retry", "--truncated"]) == EXIT_TEMPFAIL
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "EDGAR is blocking requests from this host; try again in about 10 minutes\n"
    with closing(db.connect(path)) as conn:
        row = conn.execute("SELECT clean_text, cut_at_deadline FROM filings").fetchone()
        assert tuple(row) == ("Cut-off release.", 1)


@respx.mock
def test_retry_truncated_with_edgar_down_still_exits_0(tmp_path, monkeypatch, capsys):
    # An outage stops the re-fetch early but is reported in the summary, not the exit status, so the
    # backfill chained after it in the morning job isn't treated as following a failure.
    from tests.test_edgar import INDEX

    path = _edgar_env(tmp_path, monkeypatch)
    _cut_store(path)
    respx.get(INDEX).respond(503)

    assert main(["retry", "--truncated"]) == 0
    assert capsys.readouterr().out.startswith("fetched 0 in full (the next pass scores them again); "
                                              "0 cut off again, 1 failed")
    with closing(db.connect(path)) as conn:
        assert conn.execute("SELECT cut_at_deadline FROM filings").fetchone()[0] == 1


@respx.mock
def test_retry_truncated_with_score_and_fetch_clears_first(tmp_path, monkeypatch, capsys):
    # The morning job clears given-up filings and re-fetches cut ones in one command, under one lock.
    from tests.test_edgar import _mock_filing

    path = _edgar_env(tmp_path, monkeypatch)
    _given_up_store(path)
    _cut_store(path)
    _mock_filing(respx)

    assert main(["retry", "--truncated", "--score", "--fetch"]) == 0

    out = capsys.readouterr().out.splitlines()
    assert out[0] == "cleared 1 to score, 1 to fetch; the next pass retries them"
    assert out[1].startswith("fetched 1 in full")
    assert _counts(path) == (0, 0)


def test_retry_truncated_with_edgar_unreachable_is_tempfail(tmp_path, monkeypatch, capsys):
    path = _edgar_env(tmp_path, monkeypatch)
    _cut_store(path)

    def unreachable(*_a, **_k):
        raise httpx.ConnectTimeout("timed out")

    monkeypatch.setattr("tape.pipeline.refetch_cut", unreachable)

    assert main(["retry", "--truncated"]) == EXIT_TEMPFAIL
    captured = capsys.readouterr()
    assert captured.out == ""
    assert captured.err == "EDGAR request failed (timed out); try again later\n"


@respx.mock
def test_retry_truncated_reports_filings_left_when_edgar_is_down(tmp_path, monkeypatch, capsys):
    from tape.pipeline import FETCH_OUTAGE_STOP_AFTER

    path = _edgar_env(tmp_path, monkeypatch)
    accepted = (datetime.now(UTC) - timedelta(days=1)).isoformat(timespec="seconds")
    with closing(db.connect(path)) as conn, conn:
        for n in range(FETCH_OUTAGE_STOP_AFTER + 2):
            db.upsert_filing(conn, make_filing(200 + n, accepted_at=accepted, truncated=True, cut_at_deadline=True,
                                               url=f"https://www.sec.gov/Archives/edgar/data/1/{n}-index.htm"))
    respx.get(url__regex=r"-index\.htm$").respond(503)

    assert main(["retry", "--truncated"]) == 0

    assert capsys.readouterr().out == (
        f"fetched 0 in full (the next pass scores them again); 0 cut off again, {FETCH_OUTAGE_STOP_AFTER} failed, "
        "2 not tried (EDGAR looks to be down)\n")
    with closing(db.connect(path)) as conn:
        assert conn.execute("SELECT COUNT(*) FROM filings WHERE cut_at_deadline = 1").fetchone()[0] == (
            FETCH_OUTAGE_STOP_AFTER + 2)


def test_retry_truncated_unknown_accession_is_an_error(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    monkeypatch.setenv("TAPE_USER_AGENT", "Tape test@acme.co")
    _cut_store(path)
    assert main(["retry", "--truncated", "--accession", "0000000000-00-000000"]) == 1
    assert "is not a given-up or deadline-cut filing" in capsys.readouterr().err


@respx.mock
def test_digest_send_logs_why_telegram_refused(tmp_path, monkeypatch, caplog):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    _seed(path)
    token = "123456:SECRET"
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", token)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "c")
    respx.post(API.format(token=token)).respond(
        400, json={"ok": False, "error_code": 400, "description": "Bad Request: chat not found"})

    assert main(["digest", "--send"]) == 1
    assert "digest not sent" in caplog.text
    assert "Bad Request: chat not found" in caplog.text
    assert token not in caplog.text


@respx.mock
def test_digest_send_logs_a_partial_send(tmp_path, monkeypatch, caplog):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    _seed(path)
    token = "123456:SECRET"
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", token)
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "c")
    monkeypatch.setattr("tape.notify.chunks", lambda text: ["first", "second", "third"])
    respx.post(API.format(token=token)).mock(side_effect=[
        httpx.Response(200, json={"ok": True}),
        httpx.Response(403, json={"ok": False, "description": "Forbidden: bot was blocked by the user"}),
    ])

    assert main(["digest", "--send"]) == 1
    assert "digest partly sent (1 of 3 messages, 0 of 1 filings marked)" in caplog.text
    assert "bot was blocked by the user" in caplog.text
    assert "digest not sent" not in caplog.text
    assert token not in caplog.text
    # None of the delivered text is the filing's line, so it stays for the next digest.
    assert all(v is None for v in _digested(path).values())


def _route(path, n, materiality, route="digest", hours_ago=1, event="guidance"):
    with closing(db.connect(path)) as conn:
        f = make_filing(n, accepted_at=(datetime.now(UTC) - timedelta(hours=hours_ago)).isoformat())
        db.upsert_filing(conn, f)
        db.upsert_score(conn, make_score(f.accession_no, materiality, event=event))
        db.set_route(conn, f.accession_no, route)
        conn.commit()
    return f.accession_no


def _fail_after(sent: int, limit: int):
    """A send_telegram stand-in that splits like the real one at `limit` and fails after `sent` messages."""
    from tape.notify import PartialSend, chunks

    def send(text):
        parts = chunks(text, limit)
        raise PartialSend(f"{sent} of {len(parts)} messages sent: boom", sent, len(parts), tuple(parts[:sent]))
    return send


def test_digest_partial_send_marks_the_filings_already_in_the_chat(tmp_path, monkeypatch, capsys, caplog):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    accs = [_route(path, n, 4.6 - n / 10) for n in range(5)]
    # One line per message: the title, then a filing each. The third message is the last to arrive.
    assert _send_digest(monkeypatch, _fail_after(3, 100)) == 1
    marked = _digested(path)
    assert [a for a in accs if marked[a] is not None] == accs[:2]
    assert "digest partly sent (3 of 6 messages, 2 of 5 filings marked)" in caplog.text
    capsys.readouterr()

    sent = []
    assert _send_digest(monkeypatch, sent.append) == 0
    lines = sent[0].splitlines()
    assert lines[0] == "Tape digest: 3 filings worth a look"
    assert [line[:3] for line in lines[1:]] == ["4.4", "4.3", "4.2"]


def test_digest_partial_send_marks_one_filing_per_delivered_line(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    # Same score, ticker, event and URL: both filings print the same digest line.
    first = _route(path, 1, 4.0, hours_ago=1)
    second = _route(path, 2, 4.0, hours_ago=2)
    assert _send_digest(monkeypatch, _fail_after(2, 100)) == 1
    assert _digested(path)[first] is not None
    assert _digested(path)[second] is None


def test_digest_partial_send_leaves_a_line_split_across_messages_unmarked(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    acc = _route(path, 1, 4.0)
    # Each line is spread over several messages; only part of the filing's line went out.
    assert _send_digest(monkeypatch, _fail_after(2, 30)) == 1
    assert _digested(path) == {acc: None}


def test_digest_json_lists_the_text_digests_filings_in_the_same_order(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    low = _route(path, 1, 3.1)
    high = _route(path, 2, 4.2, route="now", event="mna")
    tie_older = _route(path, 3, 3.1, hours_ago=5)
    _route(path, 4, 1.0, route="log")

    assert main(["digest", "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)
    assert [r["accession_no"] for r in rows] == [high, low, tie_older]
    assert rows[0]["materiality"] == 4.2 and rows[0]["event"] == "mna"
    assert {"ticker", "company", "url", "direction", "accepted_at"} <= rows[0].keys()

    assert main(["digest"]) == 0
    lines = capsys.readouterr().out.splitlines()[1:]
    assert [line.split()[-1] for line in lines] == [r["url"] for r in rows]


def test_digest_marks_filings_already_briefed_in_text_and_json(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    briefed = _route(path, 1, 4.6, route="now")
    over_cap = _route(path, 2, 4.4, route="now")
    digest_only = _route(path, 3, 3.2)
    assert main(["brief", briefed, "--text", "Guidance raised."]) == 0
    capsys.readouterr()

    assert main(["digest", "--json"]) == 0
    rows = {r["accession_no"]: r for r in json.loads(capsys.readouterr().out)}
    assert rows[briefed]["briefed"] is True and rows[briefed]["route"] == "now"
    assert rows[over_cap]["briefed"] is False and rows[over_cap]["route"] == "now"
    assert rows[digest_only]["briefed"] is False and rows[digest_only]["route"] == "digest"

    assert main(["digest"]) == 0
    lines = capsys.readouterr().out.splitlines()[1:]
    assert [line.startswith("[briefed] ") for line in lines] == [True, False, False]


def test_digest_json_prints_an_empty_list_and_marks_nothing(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    acc = _route(path, 1, 3.1)
    with closing(db.connect(path)) as conn, db.transaction(conn):
        db.mark_digested(conn, [acc], "2026-01-01T00:00:00Z")

    assert main(["digest", "--json"]) == 0
    assert json.loads(capsys.readouterr().out) == []


def _json_digest(capsys):
    assert main(["digest", "--json"]) == 0
    return [r["accession_no"] for r in json.loads(capsys.readouterr().out)]


def _age_claims(path, minutes):
    at = (datetime.now(UTC) - timedelta(minutes=minutes)).strftime("%Y-%m-%dT%H:%M:%SZ")
    with closing(db.connect(path)) as conn, db.transaction(conn):
        conn.execute("UPDATE briefs SET digest_claimed_at = ? WHERE digest_claimed_at IS NOT NULL", (at,))


def test_two_json_digests_in_a_row_list_disjoint_filings(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    first = _route(path, 1, 3.4)
    assert _json_digest(capsys) == [first]

    second = _route(path, 2, 3.2)  # routed while the first turn is still sending
    assert _json_digest(capsys) == [second]
    assert _json_digest(capsys) == []
    # A person reading the plain digest still sees everything not yet reported.
    assert main(["digest"]) == 0
    assert len(capsys.readouterr().out.splitlines()) == 3


def test_digest_json_lists_a_filing_again_once_its_claim_expires(tmp_path, monkeypatch, capsys):
    # The turn that claimed it died before --mark; the next digest picks it up instead of losing it.
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    acc = _route(path, 1, 3.4)
    assert _json_digest(capsys) == [acc]

    _age_claims(path, DIGEST_CLAIM_MINUTES - 1)
    assert _json_digest(capsys) == []
    _age_claims(path, DIGEST_CLAIM_MINUTES + 1)
    assert _json_digest(capsys) == [acc]


def test_mark_after_a_json_claim_marks_as_before(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    acc = _route(path, 1, 3.4)
    assert _json_digest(capsys) == [acc]

    assert main(["digest", "--mark", acc]) == 0
    assert _digested(path)[acc] is not None
    _age_claims(path, DIGEST_CLAIM_MINUTES + 1)
    assert _json_digest(capsys) == []


def test_digest_send_skips_filings_an_agent_turn_has_claimed(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    claimed = _route(path, 1, 3.4)
    assert _json_digest(capsys) == [claimed]
    _route(path, 2, 3.2, event="mna")

    sent = []
    assert _send_digest(monkeypatch, sent.append) == 0
    assert len(sent) == 1 and "mna" in sent[0] and "guidance" not in sent[0]
    # Left for the agent's --mark, not marked by a send that never listed it.
    assert _digested(path)[claimed] is None


def test_json_digest_says_when_another_turn_holds_what_it_left_out(tmp_path, monkeypatch, capsys):
    # A retried job reading while the first turn sends: an empty list alone would read as a quiet day.
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    _route(path, 1, 3.4)
    _route(path, 2, 3.2)
    assert _json_digest(capsys) and capsys.readouterr().err == ""

    assert main(["digest", "--json"]) == 0
    out, err = capsys.readouterr()
    assert json.loads(out) == []
    assert err == "note: 2 filings are being sent by another tape digest; not listed here\n"

    fresh = _route(path, 3, 3.0)
    assert main(["digest", "--json"]) == 0
    out, err = capsys.readouterr()
    assert [r["accession_no"] for r in json.loads(out)] == [fresh]
    assert "note: 2 filings" in err

    _age_claims(path, DIGEST_CLAIM_MINUTES + 1)
    assert len(_json_digest(capsys)) == 3
    assert capsys.readouterr().err == ""


def test_digest_send_sends_nothing_when_every_filing_is_claimed(tmp_path, monkeypatch, capsys, caplog):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    claimed = _route(path, 1, 3.4)
    assert _json_digest(capsys) == [claimed]

    sent = []
    assert _send_digest(monkeypatch, sent.append) == 0
    assert sent == []  # not a "nothing material today" next to the agent's digest
    assert "note: 1 filing is being sent" in capsys.readouterr().err
    assert "claimed by another tape digest" in caplog.text
    assert _digested(path)[claimed] is None


def test_stats_counts_claimed_but_unmarked_filings_as_unreported(tmp_path, monkeypatch, capsys):
    from tape.stats import collect

    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    _route(path, 1, 3.4)
    assert len(_json_digest(capsys)) == 1
    with closing(db.connect(path)) as conn:
        assert collect(conn, 7, digest_window_hours=DIGEST_LOOKBACK_HOURS).undigested == 1


def test_stats_flags_a_digest_claim_that_expired_without_a_mark(tmp_path, monkeypatch, capsys):
    # The agent read the digest and sent it, but its --mark call never ran.
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    acc = _route(path, 1, 3.4)
    assert _json_digest(capsys) == [acc]
    line = "1 filing(s) handed to the agent's digest but never marked"

    assert main(["stats"]) == 0
    assert line not in capsys.readouterr().out  # still inside the claim window

    _age_claims(path, DIGEST_CLAIM_MINUTES + 1)
    assert main(["stats"]) == 0
    assert line in capsys.readouterr().out

    assert main(["digest", "--mark", acc]) == 0
    capsys.readouterr()
    assert main(["stats"]) == 0
    assert "never marked" not in capsys.readouterr().out


def test_digest_json_cannot_be_sent(capsys):
    with pytest.raises(SystemExit):
        main(["digest", "--json", "--send"])


def test_digest_mark_with_accessions_marks_only_those(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    sent = _route(path, 1, 3.4)
    assert main(["digest", "--json"]) == 0
    assert [r["accession_no"] for r in json.loads(capsys.readouterr().out)] == [sent]
    # Routed by a 5-minute pass while the agent was sending: it wasn't in the digest it sent.
    routed_meanwhile = _route(path, 2, 3.9)

    assert main(["digest", "--mark", sent]) == 0
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""
    digested = _digested(path)
    assert digested[sent] is not None
    assert digested[routed_meanwhile] is None

    assert main(["digest", "--json"]) == 0
    assert [r["accession_no"] for r in json.loads(capsys.readouterr().out)] == [routed_meanwhile]


def test_digest_mark_reports_accessions_it_cannot_mark(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    good = _route(path, 1, 3.4)
    logged = _route(path, 2, 1.0, route="log")

    assert main(["digest", "--mark", good, "0000000001-26-999999", logged, good]) == 1
    err = capsys.readouterr().err.splitlines()
    assert err == [
        "error: no filing 0000000001-26-999999 routed now or digest; not marked",
        f"error: no filing {logged} routed now or digest; not marked",
    ]
    digested = _digested(path)
    assert digested[good] is not None
    assert digested[logged] is None


def test_digest_mark_keeps_the_first_mark_time(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    acc = _route(path, 1, 3.4)
    with closing(db.connect(path)) as conn, db.transaction(conn):
        db.mark_digested(conn, [acc], "2026-01-01T00:00:00Z")

    assert main(["digest", "--mark", acc]) == 0
    assert _digested(path)[acc] == "2026-01-01T00:00:00Z"


@pytest.mark.parametrize("flag", ["--send", "--json"])
def test_digest_mark_with_accessions_refuses_send_and_json(tmp_path, monkeypatch, capsys, flag):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    acc = _route(path, 1, 3.4)

    assert main(["digest", flag, "--mark", acc]) == 2
    assert "can't be combined" in capsys.readouterr().err
    assert _digested(path)[acc] is None


ACC = "0000000001-26-000001"


@pytest.mark.parametrize("typed", [ACC, "000000000126000001", f" {ACC}\n", "000000000126000001\n"])
def test_accession_arguments_accept_the_undashed_form_and_stray_whitespace(typed, tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    stuck, _ = _given_up_store(path)
    assert stuck == ACC
    assert main(["retry", "--accession", typed]) == 0
    assert capsys.readouterr().out.split()[:2] == ["score", ACC]
    assert main(["retry", "--score", "--accession", typed]) == 0
    assert _counts(path) == (0, 1)


def test_brief_and_digest_mark_accept_the_undashed_form(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    acc = _seed(path)
    undashed = acc.replace("-", "")
    assert main(["brief", undashed, "--text", "Deal announced."]) == 0
    assert capsys.readouterr().out.strip() == f"saved brief for {acc}"
    assert main(["digest", "--mark", f"{undashed}\n"]) == 0
    assert capsys.readouterr().err == ""
    assert _digested(path)[acc] is not None


@pytest.mark.parametrize("argv", [
    ["brief", "0000000001-26-00001", "--text", "x"],
    ["digest", "--mark", "acc-1"],
    ["retry", "--accession", "0000000001_26_000001"],
    ["retry", "--accession", ""],
])
def test_malformed_accession_numbers_are_usage_errors(argv, tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    with pytest.raises(SystemExit) as exc:
        main(argv)
    assert exc.value.code == 2
    assert "expected an accession number like 0000320193-26-000101" in capsys.readouterr().err
    assert not path.exists()


@respx.mock
def test_run_prints_its_summary_and_exits_0(tmp_path, monkeypatch, capsys):
    # The job log and the agent read this one line to see what a pass did.
    from tests.test_edgar import FIX, _mock_filing

    path = _edgar_env(tmp_path, monkeypatch)
    respx.get(FEED_URL).respond(200, text=(FIX / "feed.atom").read_text())
    _mock_filing(respx)

    assert main(["run"]) == 0

    captured = capsys.readouterr()
    assert captured.err == ""
    assert captured.out.startswith("discovered=1 fetched=1 errors=0 scored=1 now=1 digest=0 log=0 cost=$")
    assert captured.out.count("\n") == 1
    (run,) = _runs(path)
    assert run["kind"] == "pass" and run["error"] is None


@respx.mock
def test_backfill_prints_its_summary_and_exits_0(tmp_path, monkeypatch, capsys):
    from tests.test_edgar import FIX, _mock_filing

    path = _edgar_env(tmp_path, monkeypatch)
    # A one-day backfill reads yesterday's index, which a Sunday or Monday run would skip as a
    # weekend; pin today to the Wednesday after the fixture's filing date.
    monkeypatch.setattr("tape.pipeline.today_et", lambda now=None: date(2026, 10, 14))
    respx.get(url__regex=r"/daily-index/").respond(200, text=(FIX / "form.idx").read_text())
    _mock_filing(respx)

    assert main(["backfill", "--days", "1"]) == 0

    captured = capsys.readouterr()
    assert captured.err == ""
    assert captured.out.startswith("discovered=1 fetched=1 errors=0 scored=1 ")
    (run,) = _runs(path)
    assert run["kind"] == "backfill" and run["error"] is None


class _WeekdayPrices:
    """Closes on every weekday of the requested window: SPY flat, the stock down 1% a day."""

    def closes(self, tickers, start, end):
        days = [d.date() for d in pd.bdate_range(start, end)]
        data = {"SPY": [100.0] * len(days), "EXMP": [50.0 * 0.99 ** i for i in range(len(days))]}
        return pd.DataFrame({t: data[t] for t in tickers if t in data}, index=days)


def test_evaluate_prints_how_many_outcomes_it_added(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    accepted = (datetime.now(ZoneInfo("America/New_York")) - timedelta(days=10)).replace(hour=12)
    f = make_filing(1, accepted_at=accepted.isoformat(timespec="seconds"))
    with closing(db.connect(path)) as conn, conn:
        db.upsert_filing(conn, f)
        db.upsert_score(conn, make_score(f.accession_no))
    monkeypatch.setattr("tape.evaluate.YFinancePrices", _WeekdayPrices)

    assert main(["evaluate", "--out", str(tmp_path / "eval.json")]) == 0

    assert "outcomes added: 1\n" in capsys.readouterr().out
    with closing(db.connect(path)) as conn:
        (ar,) = conn.execute("SELECT abnormal_return FROM outcomes").fetchone()
    assert ar == pytest.approx(-0.01)


def test_evaluate_names_a_session_with_no_market_close(tmp_path, monkeypatch, capsys):
    # A filing from a session the download has no row for waits on it, as does none other here.
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    today = datetime.now(ZoneInfo("America/New_York")).date()
    hole = nyse_sessions(today - timedelta(days=20), today - timedelta(days=10))[-1]
    f = make_filing(1, accepted_at=f"{hole}T12:00:00-05:00")
    with closing(db.connect(path)) as conn, conn:
        db.upsert_filing(conn, f)
        db.upsert_score(conn, make_score(f.accession_no))

    class HolePrices(_WeekdayPrices):
        def closes(self, tickers, start, end):
            return super().closes(tickers, start, end).drop(index=hole)

    monkeypatch.setattr("tape.evaluate.YFinancePrices", HolePrices)
    assert main(["evaluate", "--out", str(tmp_path / "eval.json")]) == 0

    out = capsys.readouterr().out
    assert "outcomes added: 0\n" in out
    assert (f"no market close for {hole} (1 filing waiting); "
            "if NYSE was closed that day, add it to NYSE_UNSCHEDULED_CLOSURES\n") in out


def test_evaluate_prints_no_missing_session_line_for_a_full_download(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    accepted = (datetime.now(ZoneInfo("America/New_York")) - timedelta(days=10)).replace(hour=12)
    f = make_filing(1, accepted_at=accepted.isoformat(timespec="seconds"))
    with closing(db.connect(path)) as conn, conn:
        db.upsert_filing(conn, f)
        db.upsert_score(conn, make_score(f.accession_no))
    monkeypatch.setattr("tape.evaluate.YFinancePrices", _WeekdayPrices)

    assert main(["evaluate", "--out", str(tmp_path / "eval.json")]) == 0
    assert "no market close" not in capsys.readouterr().out


class _NoisyPrices:
    """Logs the way yfinance does for a ticker Yahoo doesn't carry, then returns what it has."""

    def closes(self, tickers, start, end):
        logging.getLogger("yfinance").error("1 Failed download: ['EXMP']: YFTzMissingError('possibly delisted')")
        return pd.DataFrame({"SPY": [400.0, 404.0]}, index=[date(2026, 10, 5), date(2026, 10, 6)])


def test_evaluate_keeps_yfinance_per_ticker_errors_out_of_the_log(tmp_path, monkeypatch, capsys, caplog):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    _seed(path)
    monkeypatch.setattr("tape.evaluate.YFinancePrices", _NoisyPrices)

    with caplog.at_level(logging.WARNING):
        assert main(["evaluate", "--out", str(tmp_path / "eval.json")]) == 0

    assert not [r for r in caplog.records if r.name == "yfinance"]
    assert "Yahoo had no prices for 1 ticker: EXMP" in capsys.readouterr().out


def test_evaluate_prints_no_ticker_summary_when_every_ticker_priced(tmp_path, monkeypatch, capsys):
    path = tmp_path / "t.db"
    monkeypatch.setenv("TAPE_DB_PATH", str(path))
    _seed(path)

    class _FullPrices:
        def closes(self, tickers, start, end):
            return pd.DataFrame({t: [100.0, 101.0] for t in tickers}, index=[date(2026, 10, 5), date(2026, 10, 6)])

    monkeypatch.setattr("tape.evaluate.YFinancePrices", _FullPrices)
    assert main(["evaluate", "--out", str(tmp_path / "eval.json")]) == 0
    assert "Yahoo had no prices" not in capsys.readouterr().out


def test_no_prices_text_caps_the_list():
    tickers = [f"T{i:02d}" for i in range(13)]
    assert _no_prices_text(tickers) == (
        "Yahoo had no prices for 13 tickers: T00, T01, T02, T03, T04, T05, T06, T07, T08, T09 and 3 more")
