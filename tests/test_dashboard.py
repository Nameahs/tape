import dataclasses
import json
from datetime import UTC, datetime

import pytest

from tape import db
from tape.dashboard import (
    BRIEFED_NOW_SQL,
    CONFIDENCE_DIFF,
    CONFIDENCE_METRICS,
    DAILY_SQL,
    DIRECTION_METRICS,
    EVENT_METRICS,
    FORWARD_METRICS,
    RECENT_SQL,
    REPORT_METRICS,
    REQUIRED_METRICS,
    SPEND_SQL,
    UNCHECKED_REPORT_FIELDS,
    _daily,
    _daily_chart,
    _recent,
    build,
    write,
)
from tape.evaluate import Report, evaluate
from tests.conftest import make_filing, make_score
from tests.test_evaluate import _confident, _frame

NOW = datetime(2026, 10, 13, 22, 0, tzinfo=UTC)
REPORT = {
    "n": 1200, "gap_ratio": 2.4, "random_gap_ratio": 1.0, "spearman": 0.21, "random_spearman": 0.0,
    "rule_flagged": 300, "rule_lift": 1.5, "jev_lift_same_budget": 2.1,
    "by_score": {"1": {"n": 500, "mean_abs_ar": 0.012}, "3": {"n": 400, "mean_abs_ar": 0.02},
                 "5": {"n": 30, "mean_abs_ar": 0.061}},
}


def _seed(conn):
    f = make_filing(1, company="Example <Corp>", accepted_at="2026-10-13T16:31:02-04:00")
    db.upsert_filing(conn, f)
    db.upsert_score(conn, make_score(f.accession_no, 4.6, cost_usd=0.0001))
    db.set_route(conn, f.accession_no, "now")
    old = make_filing(2, accepted_at="2026-10-01T10:00:00-04:00")
    db.upsert_filing(conn, old)
    db.upsert_score(conn, make_score(old.accession_no, 4.9))


def test_build_with_report(conn):
    _seed(conn)
    html = build(conn, REPORT, NOW)
    assert "Example &lt;Corp&gt;" in html  # escaped
    assert html.count("<tr><td class=\"num\">") == 1  # the old filing is outside the 24h window
    assert "2.40x" in html and "random 1.00x" in html
    assert html.count('class="bar"') == 3  # buckets 2 and 4 are absent
    assert "6.1%" in html  # bucket 5 label
    assert "Table view" in html
    assert "90% CI" not in html  # reports written before the interval existed


def test_build_lists_score_buckets_in_score_order(conn):
    # Inserted out of order, as a hand-edited report might be.
    report = {**REPORT, "by_score": {"5": _BUCKETS["5"], "1": _BUCKETS["1"], "3": _BUCKETS["3"]}}
    html = build(conn, report, NOW)
    rows = [html.index(f"<tr><td>{k}</td>") for k in ("1", "3", "5")]
    assert rows == sorted(rows)


def test_build_escapes_score_bucket_labels(conn):
    # build() is public and takes the dict as given, without _read_report's checks.
    report = {**REPORT, "by_score": {**REPORT["by_score"], "<i>x</i>": {"n": 1, "mean_abs_ar": 0.01}}}
    html = build(conn, report, NOW)
    assert "<i>x</i>" not in html


def test_build_shows_gap_interval(conn):
    html = build(conn, {**REPORT, "gap_ci_low": 1.9, "gap_ci_high": 2.95}, NOW)
    assert "90% CI 1.90-2.95x, random 1.00x" in html
    html = build(conn, {**REPORT, "gap_ci_low": float("nan"), "gap_ci_high": float("nan")}, NOW)
    assert "90% CI" not in html


def test_build_shows_spearman_interval(conn):
    html = build(conn, {**REPORT, "spearman_ci_low": 0.05, "spearman_ci_high": 0.23}, NOW)
    assert '<span class="muted">90% CI 0.05 to 0.23, random ' in html
    html = build(conn, {**REPORT, "spearman_ci_low": -0.04, "spearman_ci_high": 0.2}, NOW)
    assert "90% CI -0.04 to 0.20, random " in html


def test_build_says_how_many_days_the_headline_intervals_resample(conn):
    report = {**REPORT, "gap_ci_low": 1.9, "gap_ci_high": 2.95, "spearman_ci_low": 0.05, "spearman_ci_high": 0.23,
              "ci_days": 240}
    html = build(conn, report, NOW)
    assert "90% CI 1.90-2.95x over 240 days, random 1.00x" in html
    assert "90% CI 0.05 to 0.23 over 240 days, random " in html
    # The filing-level intervals kept for comparison aren't shown, and a bad one doesn't take the page down.
    assert "0.11" not in build(conn, {**report, "gap_ci_iid_low": 0.11, "gap_ci_iid_high": "x"}, NOW)


def test_build_shows_permutation_p_next_to_the_random_baseline(conn):
    html = build(conn, {**REPORT, "random_gap_p": 0.004975, "random_spearman_p": 0.31}, NOW)
    assert "random 1.00x, p=0.005" in html and "random 0.00, p=0.310" in html


def test_build_shows_the_within_day_p_after_the_whole_sample_one(conn):
    html = build(conn, {**REPORT, "random_gap_p": 0.004975, "day_shuffled_gap_p": 0.0901,
                        "random_spearman_p": 0.31, "day_shuffled_spearman_p": 0.6}, NOW)
    assert "random 1.00x, p=0.005, within-day p=0.090" in html
    assert "random 0.00, p=0.310, within-day p=0.600" in html


def test_build_says_how_many_shuffles_the_p_values_are_over(conn):
    html = build(conn, {**REPORT, "random_gap_p": 0.0004998, "random_spearman_p": 0.31, "shuffles": 2000}, NOW)
    assert "random 1.00x, p=0.0005 over 2,000 shuffles" in html
    assert "random 0.00, p=0.310 over 2,000 shuffles" in html


@pytest.mark.parametrize("extra", [{}, {"shuffles": 0}, {"shuffles": None}])
def test_build_leaves_out_the_shuffle_count_when_unknown(extra, conn):
    html = build(conn, {**REPORT, "random_gap_p": 0.02, "random_spearman_p": 0.03, **extra}, NOW)
    assert "p=0.020<" in html and "shuffles" not in html


def test_build_leaves_out_the_shuffle_count_without_a_p_value(conn):
    assert "shuffles" not in build(conn, {**REPORT, "shuffles": 2000}, NOW)


@pytest.mark.parametrize("extra", [{}, {"day_shuffled_gap_p": None, "day_shuffled_spearman_p": float("nan")}])
def test_build_leaves_out_a_missing_or_undefined_within_day_p(extra, conn):
    html = build(conn, {**REPORT, "random_gap_p": 0.02, "random_spearman_p": 0.03, **extra}, NOW)
    assert "random 1.00x, p=0.020<" in html and "within-day" not in html and "nan" not in html


def test_write_shows_the_within_day_p_from_a_real_report(conn, tmp_path):
    report_path = tmp_path / "eval.json"
    report_path.write_text(evaluate(_frame(signal=1.0, n=300)).to_json(), encoding="utf-8")
    html = write(conn, tmp_path / "index.html", report_path).read_text(encoding="utf-8")
    # The gap, the Spearman, Jev's lift at the rule's budget and the top-10 hit rate.
    assert html.count(", within-day p=") == 4


@pytest.mark.parametrize("extra", [{}, {"random_gap_p": None, "random_spearman_p": float("nan")}])
def test_build_leaves_out_a_missing_or_undefined_permutation_p(extra, conn):
    html = build(conn, {**REPORT, **extra}, NOW)
    assert "p=" not in html and "nan" not in html


@pytest.mark.parametrize("extra", [{"spearman_ci_low": None, "spearman_ci_high": None},
                                   {"spearman_ci_low": float("nan"), "spearman_ci_high": 0.2}])
def test_build_leaves_out_an_undefined_spearman_interval(extra, conn):
    html = build(conn, {**REPORT, **extra}, NOW)
    assert "90% CI" not in html and "nan" not in html


UNDEFINED = {"rule_flagged": 0, "rule_lift": None, "jev_lift_same_budget": None, "spearman": None,
             "random_spearman": None, "gap_ci_low": None, "gap_ci_high": None}


def test_build_shows_na_for_undefined_metrics(conn):
    html = build(conn, {**REPORT, **UNDEFINED}, NOW)
    assert "Item-code rule (0 flags): lift n/a." in html
    assert "Jev at the same alert volume: lift n/a." in html
    assert "<b>n/a</b><span class=\"muted\">random n/a</span>" in html  # rank correlation tile
    assert "90% CI" not in html
    assert "nan" not in html


def test_build_shows_na_for_nan_in_older_reports(conn, tmp_path):
    # Reports written before undefined metrics became null hold bare NaN tokens, which json.loads accepts.
    report = tmp_path / "eval.json"
    report.write_text(json.dumps({**REPORT, "rule_flagged": 0, "rule_lift": float("nan"),
                                  "jev_lift_same_budget": float("nan"), "spearman": float("nan")}))
    html = write(conn, tmp_path / "dash.html", report).read_text()
    assert "Item-code rule (0 flags): lift n/a." in html
    assert "Rank correlation" in html and "nanx" not in html


def test_build_shows_the_lift_difference_interval(conn):
    html = build(conn, {**REPORT, "lift_diff_ci_low": 0.05, "lift_diff_ci_high": 0.4}, NOW)
    assert "lift 2.10x. Jev minus rule, 90% CI: +0.05 to +0.40.</p>" in html
    html = build(conn, {**REPORT, "lift_diff_ci_low": -0.12, "lift_diff_ci_high": 0.3}, NOW)
    assert "Jev minus rule, 90% CI: -0.12 to +0.30 (no clear edge either way).</p>" in html


@pytest.mark.parametrize("extra", [{}, {"lift_diff_ci_low": None, "lift_diff_ci_high": None},
                                   {"lift_diff_ci_low": float("nan"), "lift_diff_ci_high": 0.2}])
def test_build_leaves_out_a_missing_lift_difference_interval(extra, conn):
    html = build(conn, {**REPORT, **extra}, NOW)
    assert "Jev minus rule" not in html and "nan" not in html


def test_build_without_report_or_data(conn):
    html = build(conn, None, NOW)
    assert "No evaluation yet" in html and "Nothing scored" in html
    assert "No Jev calls in the last 14 days" in html


def test_write(conn, tmp_path):
    _seed(conn)
    out = write(conn, tmp_path / "d" / "dash.html", tmp_path / "missing.json")
    assert out.read_text().startswith("<!doctype html>")


@pytest.mark.parametrize("text", ['{"n": 1200, "gap_rat', "", "[]", "null"])
def test_write_with_unusable_report_leaves_out_evaluation(text, conn, tmp_path, caplog):
    _seed(conn)
    report = tmp_path / "eval.json"
    report.write_text(text)

    html = write(conn, tmp_path / "dash.html", report).read_text()

    assert "No evaluation yet" in html
    assert str(report) in caplog.text
    assert report.read_text() == text  # left for someone to look at


_BUCKETS = REPORT["by_score"]


@pytest.mark.parametrize("report, reason", [
    ({k: v for k, v in REPORT.items() if k != "n"}, "'n' missing"),
    ({k: v for k, v in REPORT.items() if k != "by_score"}, "'by_score' missing"),
    ({k: v for k, v in REPORT.items() if k != "rule_flagged"}, "'rule_flagged' missing"),
    ({**REPORT, "n": "1200"}, "'n' missing or not a number"),
    ({**REPORT, "by_score": [1, 2]}, "'by_score' missing or not an object"),
    ({**REPORT, "by_score": {**_BUCKETS, "3": {"n": 2}}}, "score bucket '3'"),
    ({**REPORT, "by_score": {**_BUCKETS, "4": {"n": 2, "mean_abs_ar": None}}}, "score bucket '4'"),
    ({**REPORT, "by_score": {**_BUCKETS, "5": 0.06}}, "score bucket '5'"),
    ({**REPORT, "by_score": {**_BUCKETS, "6": {"n": 2, "mean_abs_ar": 0.01}}}, "score bucket '6' is not one of"),
    ({**REPORT, "by_score": {**_BUCKETS, "0": {"n": 2, "mean_abs_ar": 0.01}}}, "score bucket '0' is not one of"),
    ({**REPORT, "by_score": {"3.0": {"n": 2, "mean_abs_ar": 0.01}}}, "score bucket '3.0' is not one of"),
    ({**REPORT, "by_score": {"<b>4</b>": {"n": 2, "mean_abs_ar": 0.01}}}, "score bucket '<b>4</b>' is not one of"),
    ({**REPORT, "gap_ratio": "2.4"}, "'gap_ratio' not a number"),
    ({**REPORT, "gap_ci_low": "1.9"}, "'gap_ci_low' not a number"),
    ({**REPORT, "gap_ci_high": [3.1]}, "'gap_ci_high' not a number"),
    ({**REPORT, "ci_days": "240"}, "'ci_days' not a number"),
    ({**REPORT, "random_gap_ratio": {"value": 1.0}}, "'random_gap_ratio' not a number"),
    ({**REPORT, "spearman": "0.21"}, "'spearman' not a number"),
    ({**REPORT, "random_gap_p": "0.03"}, "'random_gap_p' not a number"),
    ({**REPORT, "random_spearman_p": [0.5]}, "'random_spearman_p' not a number"),
    ({**REPORT, "day_shuffled_gap_p": "0.09"}, "'day_shuffled_gap_p' not a number"),
    ({**REPORT, "shuffles": "2000"}, "'shuffles' not a number"),
    ({**REPORT, "day_shuffled_spearman_p": True}, "'day_shuffled_spearman_p' not a number"),
    ({**REPORT, "random_spearman": False}, "'random_spearman' not a number"),
    ({**REPORT, "rule_lift": "1.6x"}, "'rule_lift' not a number"),
    ({**REPORT, "jev_lift_same_budget": [2.1]}, "'jev_lift_same_budget' not a number"),
    ({**REPORT, "random_lift_p": "0.01"}, "'random_lift_p' not a number"),
    ({**REPORT, "day_shuffled_lift_p": True}, "'day_shuffled_lift_p' not a number"),
    ({**REPORT, "hit_rate_top10_daily": "41%"}, "'hit_rate_top10_daily' not a number"),
    ({**REPORT, "big_move_base_rate": [0.38]}, "'big_move_base_rate' not a number"),
    ({**REPORT, "top10_days": "20"}, "'top10_days' not a number"),
    ({**REPORT, "hit_rate_top10_diff_ci_low": "4%"}, "'hit_rate_top10_diff_ci_low' not a number"),
    ({**REPORT, "hit_rate_top10_diff_ci_high": [0.15]}, "'hit_rate_top10_diff_ci_high' not a number"),
    ({**REPORT, "day_shuffled_hit_rate_p": "0.01"}, "'day_shuffled_hit_rate_p' not a number"),
    ({**REPORT, "lift_diff_ci_low": "0.1"}, "'lift_diff_ci_low' not a number"),
    ({**REPORT, "lift_diff_ci_high": [0.4]}, "'lift_diff_ci_high' not a number"),
    ({**REPORT, "spearman_ci_low": "0.05"}, "'spearman_ci_low' not a number"),
    ({**REPORT, "spearman_ci_high": True}, "'spearman_ci_high' not a number"),
    ({**REPORT, "event_spearman_k": "3"}, "'event_spearman_k' not a number"),
    ({**REPORT, "event_ci_level": [0.97]}, "'event_ci_level' not a number"),
    ({**REPORT, "direction_ci_k": "4"}, "'direction_ci_k' not a number"),
    ({**REPORT, "direction_ci_level": "97.5%"}, "'direction_ci_level' not a number"),
    ({**REPORT, "by_event": [1]}, "'by_event' not an object"),
    ({**REPORT, "by_event": {"mna": {"n": 9}}}, "event 'mna'"),
    ({**REPORT, "by_event": {"mna": {"n": 9, "mean_abs_ar": 0.02, "spearman": "0.3"}}}, "event 'mna'"),
    ({**REPORT, "by_event": {"mna": {"n": 9, "mean_abs_ar": 0.02, "spearman": 0.3, "spearman_ci_low": "0.1"}}},
     "event 'mna'"),
    ({**REPORT, "by_direction": [1]}, "'by_direction' not an object"),
    ({**REPORT, "by_direction": {"good": {"n": 9}}}, "direction 'good'"),
    ({**REPORT, "by_direction": {"good": {"n": 9, "mean_ar": None}}}, "direction 'good'"),
    ({**REPORT, "by_direction": {"bad": {"n": 9, "mean_ar": -0.01, "hit_rate": "60%"}}}, "direction 'bad'"),
    ({**REPORT, "by_direction": {"bad": {"n": 9, "mean_ar": -0.01, "material_hit_rate": 0.6}}}, "direction 'bad'"),
    ({**REPORT, "by_direction": {"bad": {"n": 9, "mean_ar": -0.01, "material_n": 7,
                                         "material_hit_rate": "60%"}}}, "direction 'bad'"),
    ({**REPORT, "by_direction": {"bad": {"n": 9, "mean_ar": -0.01, "material_n": "7"}}}, "direction 'bad'"),
    ({**REPORT, "by_direction": {"bad": {"n": 9, "mean_ar": -0.01, "base_rate": "47%"}}}, "direction 'bad'"),
    ({**REPORT, "by_direction": {"bad": {"n": 9, "mean_ar": -0.01, "material_base_rate": [0.5]}}}, "direction 'bad'"),
    ({**REPORT, "by_direction": {"bad": {"n": 9, "mean_ar": -0.01, "hit_diff_ci_low": "5%"}}}, "direction 'bad'"),
    ({**REPORT, "by_direction": {"good": {"n": 9, "mean_ar": 0.01, "material_hit_diff_ci_high": True}}},
     "direction 'good'"),
    ({**REPORT, "by_confidence": [1]}, "'by_confidence' not an object"),
    ({**REPORT, "by_confidence": {"materiality": {"median": 0.7, "low": {"n": 30}, "high": {"n": 30},
                                                  "spearman_diff_ci_low": "0.1"}}},
     "non-numeric 'spearman_diff_ci' bound"),
    ({**REPORT, "by_confidence": {"direction": {"median": 0.6, "low": {"n": 30}, "high": {"n": 30},
                                                "hit_rate_diff_ci_high": [0.2]}}},
     "non-numeric 'hit_rate_diff_ci' bound"),
    ({**REPORT, "by_confidence": {"materiality": {"low": {"n": 3}, "high": {"n": 3}}}}, "split 'materiality'"),
    ({**REPORT, "by_confidence": {"direction": {"median": 0.5, "low": {"n": 30, "hit_rate": 0.5}}}},
     "'high' half"),
    ({**REPORT, "forward_n": "12"}, "'forward_n' not a number"),
    ({**REPORT, "forward_n": 40, "forward": [1]}, "'forward' not an object"),
    ({**REPORT, "forward_n": 40, "forward": {"n": 40, "spearman": "0.2"}}, "forward 'spearman' not a number"),
    ({**REPORT, "forward_n": 40, "forward": {"n": 40, "random_gap_p": "0.1"}}, "forward 'random_gap_p' not a number"),
    ({**REPORT, "forward_n": 40, "forward": {"n": 40, "day_shuffled_spearman_p": "0.1"}},
     "forward 'day_shuffled_spearman_p' not a number"),
    ({**REPORT, "forward_n": 40, "forward": {"n": 40, "ci_days": "12"}}, "forward 'ci_days' not a number"),
    ({**REPORT, "forward_n": 40, "forward": {"n": 40, "rule_lift": "1.2"}}, "forward 'rule_lift' not a number"),
    ({**REPORT, "forward_n": 40, "forward": {"n": 40, "random_lift_p": [0.1]}}, "forward 'random_lift_p' not a number"),
    ({**REPORT, "forward_n": 40, "forward": {"n": 40, "rule_flagged": "3"}}, "forward 'rule_flagged' not a number"),
    ({**REPORT, "forward_n": 40, "forward": {"n": 40, "day_shuffled_hit_rate_p": True}},
     "forward 'day_shuffled_hit_rate_p' not a number"),
    ({**REPORT, "forward_n": 40, "forward": {"n": 40, "direction_ci_k": "2"}}, "forward 'direction_ci_k' not a number"),
    ({**REPORT, "forward_n": 40, "forward": {"n": 40, "by_direction": [1]}}, "forward 'by_direction' not an object"),
    ({**REPORT, "forward_n": 40, "forward": {"n": 40, "by_direction": {"good": {"n": 9}}}},
     "forward direction 'good'"),
    ({**REPORT, "forward_n": 40, "forward": {"n": 40, "by_direction": {"bad": {"n": 9, "mean_ar": -0.01,
                                                                               "hit_rate": "60%"}}}},
     "forward direction 'bad'"),
    ({**REPORT, "by_confidence": {"direction": {"median": 0.5, "low": {"n": 30, "hit_rate": "50%"},
                                                "high": {"n": 30}}}}, "'low' half"),
])
def test_write_with_malformed_report_leaves_out_evaluation(report, reason, conn, tmp_path, caplog):
    _seed(conn)
    path = tmp_path / "eval.json"
    path.write_text(json.dumps(report))

    html = write(conn, tmp_path / "dash.html", path).read_text()

    assert "No evaluation yet" in html
    assert "Filings scored, 24h" in html  # the rest of the page still renders
    assert str(path) in caplog.text and reason in caplog.text


def test_write_accepts_report_with_only_required_keys(conn, tmp_path):
    path = tmp_path / "eval.json"
    path.write_text(json.dumps({"n": 3, "rule_flagged": 0, "by_score": {"2": {"n": 3, "mean_abs_ar": 0.01}}}))

    html = write(conn, tmp_path / "dash.html", path).read_text()

    assert "3 filings with next-day prices" in html
    assert "Rank correlation" in html and "nan" not in html


def test_failed_write_keeps_previous_dashboard(conn, tmp_path, monkeypatch):
    out = tmp_path / "dash.html"
    out.write_text("old page")

    def fail(src, dst):
        raise OSError("disk full")

    monkeypatch.setattr("os.replace", fail)
    with pytest.raises(OSError):
        write(conn, out, None)
    assert out.read_text() == "old page"


def _score_at(conn, n, scored_at, cost):
    f = make_filing(n)
    db.upsert_filing(conn, f)
    db.upsert_score(conn, make_score(f.accession_no, cost_usd=cost))
    conn.execute("UPDATE scores SET scored_at = ? WHERE accession_no = ?", (scored_at, f.accession_no))


def test_daily_buckets_by_eastern_day_of_scoring(conn):
    _score_at(conn, 1, "2026-10-13T21:00:00Z", 0.002)  # 17:00 ET on the 13th
    _score_at(conn, 2, "2026-10-13T03:30:00Z", 0.001)  # 23:30 ET on the 12th
    _score_at(conn, 3, "2026-10-13T04:30:00Z", None)   # 00:30 ET on the 13th, no cost recorded
    _score_at(conn, 4, "2026-09-01T12:00:00Z", 0.5)    # outside the window
    daily = _daily(conn, NOW)
    assert len(daily) == 14
    assert daily[0][0].isoformat() == "2026-09-30" and daily[-1][0].isoformat() == "2026-10-13"
    by_day = {d.isoformat(): (n, round(c, 6), u) for d, n, c, u in daily}
    assert by_day["2026-10-13"] == (2, 0.002, 1)
    assert by_day["2026-10-12"] == (1, 0.001, 0)
    assert by_day["2026-10-11"] == (0, 0.0, 0)


def test_build_shows_daily_section(conn):
    _score_at(conn, 1, "2026-10-13T21:00:00Z", 0.0025)
    _score_at(conn, 2, "2026-10-10T15:00:00Z", 0.001)
    html = build(conn, None, NOW)
    assert "Jev volume and cost, last 14 days" in html
    assert "<td>Tue Oct 13</td>" in html and "<td>Wed Oct 07</td>" in html  # empty days are listed
    assert "$0.0035" in html  # window total


def test_daily_chart(conn):
    _score_at(conn, 1, "2026-10-13T21:00:00Z", 0.0025)
    _score_at(conn, 2, "2026-10-10T15:00:00Z", 0.001)
    _score_at(conn, 3, "2026-10-09T15:00:00Z", None)  # a call with no cost draws no bar
    svg = _daily_chart(_daily(conn, NOW))
    assert svg.count('class="bar"') == 2
    assert "Tue Oct 13: $0.0025, 1 calls" in svg
    assert svg.count('class="val"') == 1 and ">$0.0025</text>" in svg  # only the peak is labeled
    assert ">10-13<" in svg and ">10-12<" not in svg  # alternate day labels, today always shown


def test_daily_chart_empty_when_no_spend(conn):
    _score_at(conn, 1, "2026-10-13T21:00:00Z", None)
    assert _daily_chart(_daily(conn, NOW)) == ""
    html = build(conn, None, NOW)
    assert "Table view" in html and "No Jev calls" not in html  # calls but no recorded cost


def test_daily_query_seeks_on_the_scored_at_index(conn):
    window = ("2026-10-01T00:00:00+00:00",)
    plan = " ".join(r["detail"] for r in conn.execute("EXPLAIN QUERY PLAN " + DAILY_SQL, window))
    assert "USING INDEX idx_scores_scored_jd" in plan


def _tile_value(html, label):
    start = html.index(f'<span class="muted">{label}</span><b>') + len(f'<span class="muted">{label}</span><b>')
    return html[start:html.index("</b>", start)]


def test_24h_tiles_count_backfill_spend_by_when_jev_was_called(conn):
    old = make_filing(1, accepted_at="2020-03-02T09:00:00-05:00")
    db.upsert_filing(conn, old)
    db.upsert_score(conn, make_score(old.accession_no, cost_usd=1.25))
    db.set_route(conn, old.accession_no, "now")
    conn.execute("UPDATE scores SET scored_at = ?", ("2026-10-13T20:00:00Z",))

    html = build(conn, None, NOW)

    assert _tile_value(html, "Filings scored, 24h") == "1"
    assert _tile_value(html, "Jev cost, 24h") == "$1.2500"
    assert "<td>Tue Oct 13</td><td class=\"num\">1</td><td class=\"num\">$1.2500</td>" in html  # agrees with daily
    assert _tile_value(html, "Briefed now") == "0"  # a 2020 filing isn't news


def test_24h_tiles_leave_out_calls_outside_the_window(conn):
    _score_at(conn, 1, "2026-10-12T21:59:00Z", 0.5)   # just over 24 hours before NOW
    _score_at(conn, 2, "2026-10-13T22:30:00Z", 0.25)  # after NOW, e.g. a run still writing
    _score_at(conn, 3, "2026-10-13T12:00:00Z", 0.003)
    html = build(conn, None, NOW)
    assert _tile_value(html, "Filings scored, 24h") == "1"
    assert _tile_value(html, "Jev cost, 24h") == "$0.0030"


def test_briefed_now_tile_counts_recent_filings_routed_now(conn):
    _seed(conn)
    db.set_route(conn, make_filing(2).accession_no, "now")  # accepted Oct 1, outside the window
    assert _tile_value(build(conn, None, NOW), "Briefed now") == "1"


def test_24h_cost_tile_notes_scores_of_unknown_cost(conn):
    _score_at(conn, 1, "2026-10-13T12:00:00Z", 0.003)
    _score_at(conn, 2, "2026-10-13T13:00:00Z", None)
    _score_at(conn, 3, "2026-10-13T14:00:00Z", None)
    _score_at(conn, 4, "2026-10-12T12:00:00Z", None)  # outside the 24h window, still in the daily table
    html = build(conn, None, NOW)
    assert _tile_value(html, "Jev cost, 24h") == "$0.0030"
    assert '<b>$0.0030</b><span class="muted">2 of unknown cost</span>' in html
    assert '<td>Tue Oct 13</td><td class="num">3</td><td class="num">$0.0030 (2 unknown)</td>' in html
    assert '<td>Mon Oct 12</td><td class="num">1</td><td class="num">$0.0000 (1 unknown)</td>' in html
    assert '<th class="num">$0.0030 (3 unknown)</th>' in html  # window total


def test_cost_shows_no_unknown_note_when_every_cost_is_known(conn):
    _score_at(conn, 1, "2026-10-13T12:00:00Z", 0.003)
    _score_at(conn, 2, "2026-10-13T13:00:00Z", 0.0)  # a free call is known, not unknown
    html = build(conn, None, NOW)
    assert "unknown" not in html
    assert '<b>$0.0030</b></div>' in html


def test_spend_query_seeks_on_the_scored_at_index(conn):
    window = ("2026-10-12T22:00:00+00:00", "2026-10-13T22:00:00+00:00")
    plan = " ".join(r["detail"] for r in conn.execute("EXPLAIN QUERY PLAN " + SPEND_SQL, window))
    assert "USING INDEX idx_scores_scored_jd" in plan


@pytest.mark.parametrize("sql", [RECENT_SQL, BRIEFED_NOW_SQL], ids=["recent", "briefed_now"])
def test_24h_filings_queries_seek_on_the_accepted_at_index(conn, sql):
    # Both should read one day of filings however large the store gets: no scan of filings, and the
    # briefed-now count must not start from every 'now' brief ever sent (idx_briefs_route).
    plan = " ".join(r["detail"] for r in conn.execute("EXPLAIN QUERY PLAN " + sql, ("2026-10-12T22:00:00+00:00",)))
    assert plan.startswith("SEARCH f USING INDEX idx_filings_accepted_jd")
    assert "SCAN" not in plan
    assert "idx_briefs_route" not in plan


def test_recent_table_cuts_score_ties_newest_first(conn):
    # 22 filings above the tie, then six tied at 3.0 inserted out of acceptance order: only three fit
    # under the 25-row limit, and they should be the three newest. Filings 23 and 24 share an
    # acceptance time and fall back to accession number.
    for n in range(1, 23):
        f = make_filing(n, company=f"Co {n}", accepted_at=f"2026-10-13T{n - 1:02d}:00:00+00:00")
        db.upsert_filing(conn, f)
        db.upsert_score(conn, make_score(f.accession_no, 4.5))
    tied = {23: "2026-10-13T12:00:00-04:00", 24: "2026-10-13T12:00:00-04:00", 25: "2026-10-13T08:00:00-04:00",
            26: "2026-10-13T00:30:00+00:00", 27: "2026-10-12T21:00:00-04:00", 28: "2026-10-13T13:00:00-04:00"}
    for n in (25, 24, 27, 28, 26, 23):
        f = make_filing(n, company=f"Co {n}", accepted_at=tied[n])
        db.upsert_filing(conn, f)
        db.upsert_score(conn, make_score(f.accession_no, 3.0))

    rows = _recent(conn, "2026-10-12T22:00:00+00:00")
    assert len(rows) == 25
    assert [r["company"] for r in rows[22:]] == ["Co 28", "Co 23", "Co 24"]
    assert [r["company"] for r in rows[:22]] == [f"Co {n}" for n in range(22, 0, -1)]


BY_EVENT = {
    "other": {"n": 12, "mean_abs_ar": 0.008, "spearman": None},
    "mna": {"n": 42, "mean_abs_ar": 0.0184, "spearman": 0.31},
    "<x>": {"n": 12, "mean_abs_ar": 0.01, "spearman": 0.05},
}


def test_build_still_shows_small_group_spearman_from_older_reports(conn):
    # Reports written before MIN_EVENT_SPEARMAN carry a value for groups under 20; they render as stored.
    html = build(conn, {**REPORT, "by_event": {"restructuring": {"n": 7, "mean_abs_ar": 0.02, "spearman": 0.7}}}, NOW)
    row = html[html.index("<td>restructuring</td>"):].split("</tr>")[0]
    assert "0.70" in row


def test_build_shows_results_within_each_event(conn):
    html = build(conn, {**REPORT, "by_event": BY_EVENT}, NOW)
    assert "Within each event type" in html
    assert html.index("<td>mna</td>") < html.index("<td>&lt;x&gt;</td>") < html.index("<td>other</td>")
    mna_row = html[html.index("<td>mna</td>"):].split("</tr>")[0]
    assert "42" in mna_row and "1.84%" in mna_row and "0.31" in mna_row
    other_row = html[html.index("<td>other</td>"):].split("</tr>")[0]
    assert "n/a" in other_row


@pytest.mark.parametrize("by_event", [None, {}])
def test_build_leaves_out_event_table_when_report_has_none(by_event, conn):
    report = REPORT if by_event is None else {**REPORT, "by_event": by_event}
    assert "Within each event type" not in build(conn, report, NOW)


def test_write_shows_event_table_from_a_report_on_disk(conn, tmp_path):
    path = tmp_path / "eval.json"
    path.write_text(json.dumps({**REPORT, "by_event": BY_EVENT}))
    html = write(conn, tmp_path / "dash.html", path).read_text()
    assert "Within each event type" in html and "No evaluation yet" not in html


BY_DIRECTION = {
    "mixed": {"n": 80, "mean_ar": 0.001, "hit_rate": None},
    "bad": {"n": 55, "mean_ar": -0.0213, "hit_rate": 0.64, "material_n": 1234, "material_hit_rate": 0.71,
            "base_rate": 0.47, "material_base_rate": 0.52, "hit_diff_ci_low": 0.05, "hit_diff_ci_high": 0.29,
            "material_hit_diff_ci_low": -0.04, "material_hit_diff_ci_high": 0.41},
    "good": {"n": 140, "mean_ar": 0.0087, "hit_rate": 0.58},
    "<y>": {"n": 6, "mean_ar": 0.0, "hit_rate": None},
}


def test_build_shows_results_by_direction(conn):
    html = build(conn, {**REPORT, "by_direction": BY_DIRECTION}, NOW)
    assert "Does the direction call get the sign right?" in html
    rows = ["<td>good</td>", "<td>bad</td>", "<td>mixed</td>", "<td>&lt;y&gt;</td>"]
    assert [html.index(r) for r in rows] == sorted(html.index(r) for r in rows)
    bad_row = html[html.index("<td>bad</td>"):].split("</tr>")[0]
    assert "55" in bad_row and "-2.13%" in bad_row and "64%" in bad_row
    good_row = html[html.index("<td>good</td>"):].split("</tr>")[0]
    assert "+0.87%" in good_row
    mixed_row = html[html.index("<td>mixed</td>"):].split("</tr>")[0]
    assert "n/a" in mixed_row


def test_build_shows_material_hit_rate_and_na_without_one(conn):
    html = build(conn, {**REPORT, "by_direction": BY_DIRECTION}, NOW)
    assert "Moved that way, score 3+" in html
    bad_row = html[html.index("<td>bad</td>"):].split("</tr>")[0]
    assert "71% of 1,234" in bad_row
    good_row = html[html.index("<td>good</td>"):].split("</tr>")[0]  # a report from before the column
    assert good_row.endswith('<td class="num">n/a</td>')


def test_build_gives_the_material_count_when_the_rate_is_withheld(conn):
    by_direction = {"good": {"n": 40, "mean_ar": 0.01, "hit_rate": 0.6, "material_n": 12, "material_hit_rate": None},
                    "mixed": {"n": 30, "mean_ar": 0.0, "hit_rate": None, "material_n": 25}}
    html = build(conn, {**REPORT, "by_direction": by_direction}, NOW)
    assert "wait for 20 such filings" in html
    good_row = html[html.index("<td>good</td>"):].split("</tr>")[0]
    assert '<span class="muted">n/a, 12 so far</span>' in good_row
    mixed_row = html[html.index("<td>mixed</td>"):].split("</tr>")[0]  # makes no call, so no count either
    assert "so far" not in mixed_row


def test_build_still_shows_a_small_material_hit_rate_from_an_older_report(conn):
    old = {"bad": {"n": 9, "mean_ar": -0.01, "hit_rate": 0.6, "material_n": 5, "material_hit_rate": 0.8}}
    html = build(conn, {**REPORT, "by_direction": old}, NOW)
    assert "80% of 5" in html


def test_build_shows_base_rates_beside_the_hit_rates(conn):
    html = build(conn, {**REPORT, "by_direction": BY_DIRECTION}, NOW)
    assert "All filings, score 3+" in html
    bad_row = html[html.index("<td>bad</td>"):].split("</tr>")[0]
    cells = bad_row.split('<td class="num">')[1:]
    assert [c.removesuffix("</td>") for c in cells[2:]][::3] == ["64%", "71% of 1,234"]
    assert [c.removesuffix("</td>") for c in cells[2:]][1::3] == ["47%", "52%"]
    good_row = html[html.index("<td>good</td>"):].split("</tr>")[0]  # a report from before the base rates
    cells = good_row.split('<td class="num">')[1:]
    assert [c.removesuffix("</td>") for c in cells[2:]] == ["58%", "n/a", "n/a", "n/a", "n/a", "n/a"]


def test_build_shows_hit_rate_minus_base_rate_intervals(conn):
    html = build(conn, {**REPORT, "by_direction": BY_DIRECTION}, NOW)
    assert "Minus all, 90% CI" in html and "Minus all, score 3+, 90% CI" in html
    bad_row = html[html.index("<td>bad</td>"):].split("</tr>")[0]
    cells = [c.removesuffix("</td>") for c in bad_row.split('<td class="num">')[1:]]
    assert cells[4] == "+5% to +29%"
    assert cells[7] == '<span class="muted">-4% to +41%</span>'  # spans 0: no clear edge
    mixed_row = html[html.index("<td>mixed</td>"):].split("</tr>")[0]
    assert [c.removesuffix("</td>") for c in mixed_row.split('<td class="num">')[1:]][4::3] == ["n/a", "n/a"]


def test_build_says_na_for_a_half_missing_hit_diff_interval(conn):
    by_direction = {"bad": {**BY_DIRECTION["bad"], "hit_diff_ci_high": None}}
    html = build(conn, {**REPORT, "by_direction": by_direction}, NOW)
    bad_row = html[html.index("<td>bad</td>"):].split("</tr>")[0]
    assert [c.removesuffix("</td>") for c in bad_row.split('<td class="num">')[1:]][4] == "n/a"


def test_build_shows_top10_hit_rate_against_its_base_rate(conn):
    html = build(conn, {**REPORT, "hit_rate_top10_daily": 0.41, "big_move_base_rate": 0.38, "top10_days": 20}, NOW)
    tile = html[html.index("Top-10 daily picks &gt; 3%"):].split("</div>")[0]
    assert "<b>41%</b>" in tile
    assert tile.endswith('<span class="muted">38% of all filings those days, 20 days; minus all, 90% CI n/a</span>')


@pytest.mark.parametrize(("low", "high", "text"), [
    (0.04, 0.15, "+4% to +15%"),
    (-0.06, 0.09, "-6% to +9% (no clear edge)"),
    (None, None, "n/a"),
    (float("nan"), 0.1, "n/a"),
])
def test_build_top10_tile_shows_the_interval_over_the_base_rate(low, high, text, conn):
    html = build(conn, {**REPORT, "hit_rate_top10_daily": 0.41, "big_move_base_rate": 0.38, "top10_days": 20,
                        "hit_rate_top10_diff_ci_low": low, "hit_rate_top10_diff_ci_high": high}, NOW)
    tile = html[html.index("Top-10 daily picks &gt; 3%"):].split("</div>")[0]
    assert tile.endswith(f'20 days; minus all, 90% CI {text}</span>')


@pytest.mark.parametrize(("extra", "tail"), [
    ({"day_shuffled_hit_rate_p": 0.0123, "shuffles": 2000}, "+4% to +15%, within-day p=0.012 over 2,000 shuffles"),
    ({"day_shuffled_hit_rate_p": 0.0123}, "+4% to +15%, within-day p=0.012"),
    ({"day_shuffled_hit_rate_p": None, "shuffles": 2000}, "+4% to +15%"),
    ({"day_shuffled_hit_rate_p": float("nan")}, "+4% to +15%"),
    ({}, "+4% to +15%"),
])
def test_build_top10_tile_shows_the_within_day_p(extra, tail, conn):
    html = build(conn, {**REPORT, "hit_rate_top10_daily": 0.41, "big_move_base_rate": 0.38, "top10_days": 20,
                        "hit_rate_top10_diff_ci_low": 0.04, "hit_rate_top10_diff_ci_high": 0.15, **extra}, NOW)
    tile = html[html.index("Top-10 daily picks &gt; 3%"):].split("</div>")[0]
    assert tile.endswith(f"20 days; minus all, 90% CI {tail}</span>")


def test_build_forward_top10_tile_uses_the_reports_shuffle_count(conn):
    forward = {"n": 200, "hit_rate_top10_daily": 0.6, "big_move_base_rate": 0.4, "top10_days": 10,
               "hit_rate_top10_diff_ci_low": 0.1, "hit_rate_top10_diff_ci_high": 0.3, "day_shuffled_hit_rate_p": 0.004}
    html = build(conn, {**REPORT, "shuffles": 2000, "forward_n": 200, "forward": forward}, NOW)
    section = html.split("<h3>Live forward period</h3>")[1]
    tile = section[section.index("Top-10 daily picks &gt; 3%"):].split("</div>")[0]
    assert tile.endswith("10 days; minus all, 90% CI +10% to +30%, within-day p=0.004 over 2,000 shuffles</span>")


def test_build_top10_tile_has_no_interval_without_a_qualifying_day(conn):
    html = build(conn, {**REPORT, "hit_rate_top10_daily": None, "big_move_base_rate": None, "top10_days": 0,
                        "hit_rate_top10_diff_ci_low": None, "hit_rate_top10_diff_ci_high": None}, NOW)
    tile = html[html.index("Top-10 daily picks &gt; 3%"):].split("</div>")[0]
    assert "minus all" not in tile


@pytest.mark.parametrize(("extra", "value", "note"), [
    ({"hit_rate_top10_daily": 0.41, "top10_days": 1}, "41%",
     "n/a of all filings those days, 1 day; minus all, 90% CI n/a"),
    ({"hit_rate_top10_daily": None, "big_move_base_rate": None, "top10_days": 0}, "n/a",
     "n/a of all filings those days, 0 days"),
    ({}, "n/a", "n/a of all filings those days"),
])
def test_build_top10_tile_says_na_for_what_a_report_lacks(extra, value, note, conn):
    html = build(conn, {**REPORT, **extra}, NOW)
    tile = html[html.index("Top-10 daily picks &gt; 3%"):].split("</div>")[0]
    assert f"<b>{value}</b>" in tile
    assert tile.endswith(f'<span class="muted">{note}</span>')


@pytest.mark.parametrize("by_direction", [None, {}])
def test_build_leaves_out_direction_table_when_report_has_none(by_direction, conn):
    report = REPORT if by_direction is None else {**REPORT, "by_direction": by_direction}
    assert "direction call" not in build(conn, report, NOW)


def test_write_shows_direction_table_from_a_report_on_disk(conn, tmp_path):
    path = tmp_path / "eval.json"
    path.write_text(json.dumps({**REPORT, "by_direction": BY_DIRECTION}))
    html = write(conn, tmp_path / "dash.html", path).read_text()
    assert "direction call" in html and "No evaluation yet" not in html


def test_build_says_means_are_capped(conn):
    html = build(conn, {**REPORT, "abs_ar_cap": 0.142, "capped": 12}, NOW)
    assert "Means cap |abnormal return| at 14.20% (12 filings capped)." in html
    html = build(conn, {**REPORT, "abs_ar_cap": 0.05, "capped": 1}, NOW)
    assert "(1 filing capped)" in html


@pytest.mark.parametrize("extra", [{}, {"abs_ar_cap": None, "capped": 0}, {"abs_ar_cap": "x", "capped": 3}])
def test_build_leaves_out_cap_note_without_a_usable_cap(extra, conn):
    html = build(conn, {**REPORT, **extra}, NOW)
    assert "Means cap" not in html
    assert "n/a" not in html.split("Does a higher score")[1].split("Item-code rule")[0]


def test_build_says_how_many_scored_filings_were_never_priced(conn):
    html = build(conn, {**REPORT, "unpriced": 38, "no_ticker": 21}, NOW)
    assert "filings with next-day prices (38 scored filings not priced, 21 with no ticker)." in html
    assert "(1 scored filing not priced)." in build(conn, {**REPORT, "unpriced": 1, "no_ticker": 0}, NOW)


def test_build_says_how_many_same_day_filings_were_folded(conn):
    html = build(conn, {**REPORT, "same_day_folded": 4, "unpriced": 2, "no_ticker": 0}, NOW)
    assert ("filings with next-day prices (4 same-day filings folded into the company's most material one, "
            "2 scored filings not priced).") in html


@pytest.mark.parametrize("extra", [{}, {"unpriced": 0, "no_ticker": 0}, {"unpriced": None, "no_ticker": "x"},
                                   {"same_day_folded": 0}, {"same_day_folded": "x"}])
def test_build_leaves_out_coverage_note_without_counts(extra, conn):
    # Reports written before the counts existed, a fully priced sample, and hand-edited junk.
    assert f"{REPORT['n']:,} filings with next-day prices. " in build(conn, {**REPORT, **extra}, NOW)


def test_write_shows_cap_note_from_a_report_on_disk(conn, tmp_path):
    report_path = tmp_path / "eval.json"
    report_path.write_text(evaluate(_frame(signal=1.0, n=300)).to_json(), encoding="utf-8")
    out = write(conn, tmp_path / "index.html", report_path)
    assert "Means cap |abnormal return| at " in out.read_text(encoding="utf-8")


def test_header_shows_when_the_last_pass_started_in_et(conn):
    db.finish_run(conn, db.start_run(conn, "pass", started_at="2026-10-13T19:55:00+00:00"))
    db.finish_run(conn, db.start_run(conn, "pass", started_at="2026-10-13T20:00:00+00:00"))
    html = build(conn, None, NOW)
    assert "Last pipeline pass: 2026-10-13 16:00 ET." in html


def test_header_ignores_backfills_for_the_last_pass(conn):
    # Backfills are started by hand, so they say nothing about whether the schedule is firing.
    db.finish_run(conn, db.start_run(conn, "pass", started_at="2026-10-13T21:00:00+00:00"))
    db.finish_run(conn, db.start_run(conn, "backfill", started_at="2026-10-13T21:30:00+00:00"))
    assert "Last pipeline pass: 2026-10-13 17:00 ET." in build(conn, None, NOW)


def test_header_warns_when_no_pass_has_run(conn):
    html = build(conn, None, NOW)
    assert '<p class="warn" role="status">No pipeline pass has run yet' in html


def test_recent_pass_is_not_a_warning(conn):
    db.finish_run(conn, db.start_run(conn, "pass", started_at="2026-10-13T20:00:00+00:00"))  # exactly 2h before
    html = build(conn, None, NOW)
    assert '<p class="muted">Last pipeline pass: 2026-10-13 16:00 ET.</p>' in html
    assert 'class="warn"' not in html


def test_header_warns_when_the_last_pass_is_stale(conn):
    db.finish_run(conn, db.start_run(conn, "pass", started_at="2026-10-13T19:59:00+00:00"))
    html = build(conn, None, NOW)
    assert ('<p class="warn" role="status">Last pipeline pass: 2026-10-13 15:59 ET, 2 hours before this page '
            "was built.") in html


def test_page_built_on_a_weekend_does_not_warn_about_fridays_last_pass(conn):
    db.finish_run(conn, db.start_run(conn, "pass", started_at="2026-10-09T23:55:00+00:00"))  # Fri 7:55 pm ET
    html = build(conn, None, datetime(2026, 10, 11, 18, 0, tzinfo=UTC))  # Sunday afternoon
    assert '<p class="muted">Last pipeline pass: 2026-10-09 19:55 ET.</p>' in html
    assert 'class="warn"' not in html


def test_stale_warning_counts_days_once_the_gap_is_long(conn):
    db.finish_run(conn, db.start_run(conn, "pass", started_at="2026-10-09T20:00:00+00:00"))
    assert "Last pipeline pass: 2026-10-09 16:00 ET, 4 days before this page was built." in build(conn, None, NOW)


BY_CONFIDENCE = {
    "materiality": {"median": 0.72, "low": {"n": 1500, "spearman": 0.08, "gap_ratio": 1.21},
                    "high": {"n": 1520, "spearman": 0.31, "gap_ratio": None},
                    "spearman_diff_ci_low": 0.12, "spearman_diff_ci_high": 0.34},
    "direction": {"median": 0.6, "low": {"n": 400, "hit_rate": 0.51}, "high": {"n": 410, "hit_rate": 0.66},
                  "hit_rate_diff_ci_low": -0.03, "hit_rate_diff_ci_high": 0.21},
}


def test_build_shows_confidence_split(conn):
    html = build(conn, {**REPORT, "by_confidence": BY_CONFIDENCE}, NOW)
    assert "Does Jev's confidence mean anything?" in html
    rows = [r for r in html.split("<tr>") if r.startswith("<td>materiality</td>") or r.startswith("<td>direction</td>")]
    assert len(rows) == 4
    assert "below 0.72" in rows[0] and "1,500" in rows[0] and "0.08" in rows[0] and "1.21x" in rows[0]
    assert "0.72+" in rows[1] and "0.31" in rows[1] and rows[1].count("n/a") == 2
    assert "below 0.60" in rows[2] and "51%" in rows[2]
    assert "0.60+" in rows[3] and "66%" in rows[3]


def test_build_shows_confidence_intervals_under_the_table(conn):
    html = build(conn, {**REPORT, "by_confidence": BY_CONFIDENCE}, NOW)
    assert ("High minus low, 90% CI: rank correlation +0.12 to +0.34; "
            "moved that way -3% to +21% (no clear difference).") in html


def test_build_shows_n_a_for_a_split_without_an_interval(conn):
    old = {answer: {k: v for k, v in split.items() if "_diff_ci_" not in k}
           for answer, split in BY_CONFIDENCE.items()}
    html = build(conn, {**REPORT, "by_confidence": old}, NOW)
    assert "High minus low, 90% CI: rank correlation n/a; moved that way n/a." in html


@pytest.mark.parametrize("by_confidence", [None, {}, {"surprise": {"median": 0.5}}])
def test_build_leaves_out_confidence_table_without_a_split_it_knows(by_confidence, conn):
    report = REPORT if by_confidence is None else {**REPORT, "by_confidence": by_confidence}
    assert "confidence mean anything" not in build(conn, report, NOW)


def test_write_shows_confidence_table_from_a_report_on_disk(conn, tmp_path):
    path = tmp_path / "eval.json"
    path.write_text(json.dumps({**REPORT, "by_confidence": BY_CONFIDENCE}))
    html = write(conn, tmp_path / "dash.html", path).read_text()
    assert "confidence mean anything" in html and "No evaluation yet" not in html


def test_build_shows_each_event_spearman_interval(conn):
    by_event = {
        "mna": {"n": 42, "mean_abs_ar": 0.0184, "spearman": 0.31, "spearman_ci_low": 0.08, "spearman_ci_high": 0.52},
        "earnings": {"n": 30, "mean_abs_ar": 0.02, "spearman": 0.12, "spearman_ci_low": -0.2,
                     "spearman_ci_high": 0.41},
        "other": {"n": 12, "mean_abs_ar": 0.008, "spearman": None, "spearman_ci_low": None, "spearman_ci_high": None},
    }
    html = build(conn, {**REPORT, "by_event": by_event}, NOW)
    row = lambda ev: html[html.index(f"<td>{ev}</td>"):].split("</tr>")[0]  # noqa: E731
    assert "+0.08 to +0.52" in row("mna") and "muted" not in row("mna")
    assert '<span class="muted">-0.20 to +0.41</span>' in row("earnings")
    assert row("other").count("n/a") == 2


def test_build_labels_direction_intervals_family_wise(conn):
    html = build(conn, {**REPORT, "by_direction": BY_DIRECTION, "direction_ci_k": 4, "direction_ci_level": 0.975}, NOW)
    assert '<th class="num">Minus all, 90% family-wise CI over 4</th>' in html
    assert '<th class="num">Minus all, score 3+, 90% family-wise CI over 4</th>' in html
    assert "across all 4 of them" in html


@pytest.mark.parametrize("extra", [{}, {"direction_ci_k": 1, "direction_ci_level": 0.9},
                                   {"direction_ci_k": None, "direction_ci_level": None}])
def test_build_keeps_the_plain_90_direction_headings_for_older_and_single_difference_reports(extra, conn):
    html = build(conn, {**REPORT, "by_direction": BY_DIRECTION, **extra}, NOW)
    assert '<th class="num">Minus all, 90% CI</th>' in html
    assert "family-wise" not in html


def test_build_labels_a_real_reports_direction_intervals(conn):
    df = _frame(signal=0.0, n=200)
    df["direction"] = ["good", "bad"] * 100
    report = json.loads(evaluate(df).to_json())
    assert report["direction_ci_k"] >= 2
    assert f"Minus all, 90% family-wise CI over {report['direction_ci_k']}" in build(conn, report, NOW)


def test_build_labels_event_intervals_family_wise(conn):
    html = build(conn, {**REPORT, "by_event": BY_EVENT, "event_spearman_k": 8, "event_ci_level": 0.9875}, NOW)
    assert '<th class="num">90% family-wise CI over 8 events</th>' in html
    assert "across all 8 events" in html


@pytest.mark.parametrize("extra", [{}, {"event_spearman_k": 1, "event_ci_level": 0.9},
                                   {"event_spearman_k": 0, "event_ci_level": None}])
def test_build_keeps_the_plain_90_heading_for_older_and_single_event_reports(extra, conn):
    html = build(conn, {**REPORT, "by_event": BY_EVENT, **extra}, NOW)
    assert '<th class="num">90% CI</th>' in html
    assert "family-wise" not in html


def test_build_labels_a_real_reports_event_intervals(conn):
    df = _frame(signal=1.0, n=200)
    df["event"] = ["mna"] * 100 + ["earnings_guidance"] * 100
    report = json.loads(evaluate(df).to_json())
    assert "90% family-wise CI over 2 events" in build(conn, report, NOW)


def test_build_shows_na_interval_for_events_in_older_reports(conn):
    html = build(conn, {**REPORT, "by_event": BY_EVENT}, NOW)
    mna_row = html[html.index("<td>mna</td>"):].split("</tr>")[0]
    assert "0.31" in mna_row and mna_row.endswith('<td class="num">n/a</td>')


def test_build_shows_nothing_for_the_forward_period_in_older_reports(conn):
    assert "Live forward period" not in build(conn, REPORT, NOW)


def test_build_shows_how_many_forward_filings_there_are_before_it_can_evaluate_them(conn):
    html = build(conn, {**REPORT, "forward_n": 12, "forward": {}}, NOW)
    assert "<h3>Live forward period</h3>" in html
    assert "12 filings scored before their event day's close so far, too few to evaluate" in html
    assert html.count("Rank correlation") == 1  # only the full-sample tile


def test_build_shows_forward_period_tiles(conn, tmp_path):
    df = _frame(signal=2.0)
    df["forward"] = True
    path = tmp_path / "eval.json"
    path.write_text(evaluate(df).to_json())

    html = write(conn, tmp_path / "dash.html", path).read_text()

    forward = html.split("<h3>Live forward period</h3>")[1]
    assert "400 filings scored before their event day's close" in forward
    assert "Rank correlation" in forward and "Top-10 daily picks" in forward
    assert "90% CI" in forward and "random" not in forward.split("</div></div>")[0]
    assert "nan" not in html


def test_build_shows_na_for_undefined_forward_metrics(conn):
    forward = {"n": 25, "gap_ratio": None, "spearman": None, "top10_days": 0}
    html = build(conn, {**REPORT, "forward_n": 25, "forward": forward}, NOW)
    section = html.split("<h3>Live forward period</h3>")[1]
    assert "<b>n/a</b>" in section and "nan" not in html


def test_build_shows_forward_permutation_p_values(conn):
    forward = {"n": 40, "gap_ratio": 1.4, "gap_ci_low": 0.9, "gap_ci_high": 2.1, "random_gap_p": 0.1204,
               "spearman": 0.1, "spearman_ci_low": -0.2, "spearman_ci_high": 0.4, "random_spearman_p": 0.2,
               "top10_days": 0}
    html = build(conn, {**REPORT, "forward_n": 40, "forward": forward}, NOW)
    section = html.split("<h3>Live forward period</h3>")[1]
    assert "90% CI 0.90-2.10x, p=0.120" in section
    assert "90% CI -0.20 to 0.40, p=0.200" in section
    assert "random" not in section.split("</div></div>")[0]


def test_build_says_how_many_days_the_forward_intervals_resample(conn):
    forward = {"n": 40, "gap_ratio": 1.4, "gap_ci_low": 0.9, "gap_ci_high": 2.1, "spearman": 0.1,
               "spearman_ci_low": -0.2, "spearman_ci_high": 0.4, "ci_days": 12, "top10_days": 0}
    html = build(conn, {**REPORT, "forward_n": 40, "forward": forward}, NOW)
    section = html.split("<h3>Live forward period</h3>")[1]
    assert "90% CI 0.90-2.10x over 12 days" in section
    assert "90% CI -0.20 to 0.40 over 12 days" in section
    assert html.count(" over 12 days") == 2  # the full-sample tiles resample filings, and don't say so


def test_build_shows_forward_within_day_p_values(conn):
    forward = {"n": 40, "gap_ratio": 1.4, "gap_ci_low": 0.9, "gap_ci_high": 2.1, "random_gap_p": 0.1204,
               "day_shuffled_gap_p": 0.3, "spearman": 0.1, "spearman_ci_low": -0.2, "spearman_ci_high": 0.4,
               "random_spearman_p": 0.2, "day_shuffled_spearman_p": 0.45, "top10_days": 0}
    html = build(conn, {**REPORT, "forward_n": 40, "forward": forward, "shuffles": 2000}, NOW)
    section = html.split("<h3>Live forward period</h3>")[1]
    assert "90% CI 0.90-2.10x, p=0.120, within-day p=0.300 over 2,000 shuffles" in section
    assert "90% CI -0.20 to 0.40, p=0.200, within-day p=0.450 over 2,000 shuffles" in section


def test_build_shows_a_forward_within_day_p_without_the_whole_sample_one(conn):
    forward = {"n": 40, "gap_ratio": 1.4, "gap_ci_low": 0.9, "gap_ci_high": 2.1, "random_gap_p": None,
               "day_shuffled_gap_p": 0.3, "spearman": None, "top10_days": 0}
    html = build(conn, {**REPORT, "forward_n": 40, "forward": forward, "shuffles": 2000}, NOW)
    assert "90% CI 0.90-2.10x, within-day p=0.300 over 2,000 shuffles" in html.split("Live forward period")[1]


@pytest.mark.parametrize("p", [None, float("nan")])
def test_build_leaves_out_undefined_forward_p_values(conn, p):
    forward = {"n": 40, "gap_ratio": 1.4, "gap_ci_low": 0.9, "gap_ci_high": 2.1, "random_gap_p": p,
               "day_shuffled_gap_p": p, "spearman": None, "random_spearman_p": p, "day_shuffled_spearman_p": p,
               "top10_days": 0}
    section = build(conn, {**REPORT, "forward_n": 40, "forward": forward}, NOW).split("Live forward period")[1]
    assert "p=" not in section and "nan" not in section


def test_build_shows_forward_p_from_a_real_report(conn, tmp_path):
    df = _frame(signal=2.0)
    df["forward"] = True
    path = tmp_path / "eval.json"
    path.write_text(evaluate(df).to_json())
    forward = write(conn, tmp_path / "dash.html", path).read_text().split("<h3>Live forward period</h3>")[1]
    assert "x over 20 days, p=0.0005, within-day p=0.0005 over 2,000 shuffles" in forward


def test_build_shows_the_forward_rule_comparison(conn):
    forward = {"n": 40, "gap_ratio": 1.4, "spearman": 0.1, "top10_days": 0, "rule_flagged": 9, "rule_lift": 1.31,
               "jev_lift_same_budget": 1.87, "lift_diff_ci_low": -0.2, "lift_diff_ci_high": 1.1}
    html = build(conn, {**REPORT, "forward_n": 40, "forward": forward}, NOW)
    section = html.split("<h3>Live forward period</h3>")[1]
    assert ("Item-code rule (9 flags): lift 1.31x. Jev at the same alert volume: lift 1.87x. "
            "Jev minus rule, 90% CI: -0.20 to +1.10 (no clear edge either way).") in section


def test_build_shows_the_lift_p_values_after_jevs_lift(conn):
    html = build(conn, {**REPORT, "random_lift_p": 0.0004998, "day_shuffled_lift_p": 0.03, "shuffles": 2000}, NOW)
    assert ("Jev at the same alert volume: lift 2.10x (p=0.0005, within-day p=0.030 over 2,000 shuffles).") in html
    html = build(conn, {**REPORT, "random_lift_p": None, "day_shuffled_lift_p": 0.03}, NOW)
    assert "Jev at the same alert volume: lift 2.10x (within-day p=0.030)." in html


@pytest.mark.parametrize("extra", [{}, {"random_lift_p": None, "day_shuffled_lift_p": float("nan")}])
def test_build_leaves_the_lift_bare_without_lift_p_values(extra, conn):
    assert "Jev at the same alert volume: lift 2.10x.<" in build(conn, {**REPORT, **extra, "shuffles": 2000}, NOW)


def test_build_shows_the_forward_lift_p_values(conn):
    forward = {"n": 40, "gap_ratio": 1.4, "spearman": 0.1, "top10_days": 0, "rule_flagged": 9, "rule_lift": 1.31,
               "jev_lift_same_budget": 1.87, "random_lift_p": 0.12, "day_shuffled_lift_p": 0.4}
    html = build(conn, {**REPORT, "forward_n": 40, "forward": forward, "shuffles": 2000}, NOW)
    section = html.split("<h3>Live forward period</h3>")[1]
    assert "lift 1.87x (p=0.120, within-day p=0.400 over 2,000 shuffles)." in section


def test_build_shows_lift_p_from_a_real_report(conn, tmp_path):
    df = _frame(signal=2.0)
    df["forward"] = True
    path = tmp_path / "eval.json"
    path.write_text(evaluate(df).to_json())
    html = write(conn, tmp_path / "dash.html", path).read_text()
    full, forward = html.split("<h3>Live forward period</h3>")
    assert "x (p=0.0005, within-day p=0.0005 over 2,000 shuffles)." in full
    assert "x (p=0.0005, within-day p=0.0005 over 2,000 shuffles)." in forward


def test_build_shows_na_for_forward_rule_lifts_when_the_rule_flags_nothing(conn):
    forward = {"n": 40, "gap_ratio": 1.4, "spearman": 0.1, "top10_days": 0, "rule_flagged": 0, "rule_lift": None,
               "jev_lift_same_budget": None, "lift_diff_ci_low": None, "lift_diff_ci_high": None}
    html = build(conn, {**REPORT, "forward_n": 40, "forward": forward}, NOW)
    section = html.split("<h3>Live forward period</h3>")[1]
    assert "Item-code rule (0 flags): lift n/a. Jev at the same alert volume: lift n/a.</p>" in section


def test_build_leaves_out_the_forward_rule_comparison_in_older_reports(conn):
    forward = {"n": 40, "gap_ratio": 1.4, "spearman": 0.1, "top10_days": 0}
    html = build(conn, {**REPORT, "forward_n": 40, "forward": forward}, NOW)
    assert "Item-code rule" not in html.split("<h3>Live forward period</h3>")[1]


def test_build_shows_the_forward_direction_table(conn):
    forward = {"n": 40, "gap_ratio": 1.4, "spearman": 0.1, "top10_days": 0, "by_direction": BY_DIRECTION,
               "direction_ci_k": 3, "direction_ci_level": 1 - 0.10 / 3}
    html = build(conn, {**REPORT, "forward_n": 40, "forward": forward}, NOW)
    section = html.split("<h3>Live forward period</h3>")[1]
    assert "<h3>Does the direction call get the sign right on live filings?</h3>" in section
    assert "90% family-wise CI over 3" in section
    bad_row = section[section.index("<td>bad</td>"):].split("</tr>")[0]
    assert "-2.13%" in bad_row and "64%" in bad_row and "+5% to +29%" in bad_row


@pytest.mark.parametrize("by_direction", [None, {}])
def test_build_leaves_out_the_forward_direction_table_when_there_is_none(by_direction, conn):
    forward = {"n": 40, "gap_ratio": 1.4, "spearman": 0.1, "top10_days": 0}
    if by_direction is not None:
        forward |= {"by_direction": by_direction, "direction_ci_k": 0, "direction_ci_level": None}
    html = build(conn, {**REPORT, "forward_n": 40, "forward": forward}, NOW)
    assert "on live filings" not in html


def test_build_shows_a_real_reports_forward_direction_table(conn, tmp_path):
    df = _frame(signal=2.0)
    df["forward"] = [i < 200 for i in range(len(df))]
    path = tmp_path / "eval.json"
    path.write_text(evaluate(df, shuffles=50).to_json())
    html = write(conn, tmp_path / "dash.html", path).read_text()
    section = html.split("<h3>Live forward period</h3>")[1]
    assert "on live filings" in section and "<td>good</td>" in section and "nan" not in html


def _numeric_report_fields() -> set[str]:
    # Report's annotations are strings (from __future__ import annotations).
    return {f.name for f in dataclasses.fields(Report) if f.type in ("int", "float", int, float)}


def test_every_numeric_report_field_is_validated_or_deliberately_left_out():
    listed = set(REQUIRED_METRICS) | set(REPORT_METRICS)
    missing = _numeric_report_fields() - listed - set(UNCHECKED_REPORT_FIELDS)
    assert not missing, f"add to REPORT_METRICS, or to UNCHECKED_REPORT_FIELDS if build() never formats it: {missing}"


def test_validation_lists_name_only_real_report_fields():
    # A typo or a field renamed in Report would leave the real key unchecked while this list still looks complete.
    fields = _numeric_report_fields()
    listed = [*REQUIRED_METRICS, *REPORT_METRICS, *UNCHECKED_REPORT_FIELDS]
    assert set(listed) <= fields
    assert len(listed) == len(set(listed))


def test_every_forward_metric_the_evaluator_writes_is_validated():
    df = _frame(signal=1.0, n=400)
    df["forward"] = [i % 4 != 0 for i in range(len(df))]
    forward = evaluate(df, shuffles=50).forward
    assert forward  # enough forward rows for the block, so the test sees every key it writes
    missing = set(forward) - {"n", "by_direction"} - set(FORWARD_METRICS)
    assert not missing, f"add to FORWARD_METRICS: {missing}"
    # The nested direction table is checked entry by entry, against the same list as the full-sample one.
    for label, v in forward["by_direction"].items():
        assert not set(v) - {"n", "mean_ar"} - set(DIRECTION_METRICS), f"add to DIRECTION_METRICS ({label})"


def test_every_nested_metric_the_evaluator_writes_is_validated():
    df = _confident()
    df["event"] = ["mna", "other"] * (len(df) // 2)
    r = evaluate(df, shuffles=50)
    assert r.by_event and r.by_direction and r.by_confidence  # every nested block the page reads is present
    for ev, v in r.by_event.items():
        assert not set(v) - {"n", "mean_abs_ar"} - set(EVENT_METRICS), f"add to EVENT_METRICS ({ev})"
    for label, v in r.by_direction.items():
        assert not set(v) - {"n", "mean_ar"} - set(DIRECTION_METRICS), f"add to DIRECTION_METRICS ({label})"
    for answer, split in r.by_confidence.items():
        assert answer in CONFIDENCE_METRICS, f"add {answer!r} to CONFIDENCE_METRICS"
        diff = CONFIDENCE_DIFF[answer][0]
        assert set(split) <= {"median", "low", "high", f"{diff}_low", f"{diff}_high"}
        for half in ("low", "high"):
            assert set(split[half]) - {"n"} <= set(CONFIDENCE_METRICS[answer]), f"add to CONFIDENCE_METRICS[{answer!r}]"
