"""A single static HTML page: what Jev flagged recently, and whether its scores have tracked real moves."""

from __future__ import annotations

import json
import logging
import math
import sqlite3
from datetime import UTC, date, datetime, time, timedelta
from html import escape
from pathlib import Path
from zoneinfo import ZoneInfo

from tape.files import write_atomic
from tape.fmt import fmt_metric, fmt_p
from tape.stats import LAST_PASS_SQL, describe_age, pass_is_stale

log = logging.getLogger(__name__)
ET = ZoneInfo("America/New_York")
DAILY_DAYS = 14
# The materiality buckets `tape evaluate` writes, in score order. The chart has a column for each.
SCORE_BUCKETS = ("1", "2", "3", "4", "5")
# Top-level report metrics build() needs: without them there is no evaluation section to draw.
REQUIRED_METRICS = ("n", "rule_flagged")
# Optional top-level metrics build() formats; _report_problem checks each. Undefined ones are null, and some are
# absent in older reports. Every top-level metric build() formats belongs here (or in REQUIRED_METRICS), or a bad
# value reaches fmt_metric and takes down the whole page; tests compare this to the fields of Report.
REPORT_METRICS = ("gap_ratio", "gap_ci_low", "gap_ci_high", "random_gap_ratio", "spearman", "random_spearman",
                  "random_gap_p", "random_spearman_p", "day_shuffled_gap_p", "day_shuffled_spearman_p",
                  "spearman_ci_low", "spearman_ci_high", "rule_lift", "jev_lift_same_budget", "lift_diff_ci_low",
                  "lift_diff_ci_high", "random_lift_p", "day_shuffled_lift_p", "hit_rate_top10_daily",
                  "big_move_base_rate", "top10_days", "hit_rate_top10_diff_ci_low", "hit_rate_top10_diff_ci_high",
                  "day_shuffled_hit_rate_p", "event_spearman_k", "event_ci_level", "direction_ci_k",
                  "direction_ci_level", "shuffles", "ci_days")
# Numeric top-level fields of Report that _report_problem leaves to their reader: the notes that show them check
# each value themselves and drop just that note (forward_n has its own check), and the rest the page never reads.
UNCHECKED_REPORT_FIELDS = ("forward_n", "abs_ar_cap", "capped", "unpriced", "no_ticker", "same_day_folded",
                           "top10_mean", "bottom50_mean", "cost_per_filing_usd", "median_latency_ms", "cost_unknown",
                           "gap_ci_iid_low", "gap_ci_iid_high", "spearman_ci_iid_low", "spearman_ci_iid_high")
# Optional metrics of a by_event entry, besides its required n and mean_abs_ar; checked the same way.
EVENT_METRICS = ("spearman", "spearman_ci_low", "spearman_ci_high")
# What the forward-period tiles format from the report's `forward` block; _report_problem checks each, and tests
# check that every key the evaluator writes there (but n) is listed.
FORWARD_METRICS = ("gap_ratio", "gap_ci_low", "gap_ci_high", "spearman", "spearman_ci_low", "spearman_ci_high",
                   "hit_rate_top10_daily", "big_move_base_rate", "top10_days", "hit_rate_top10_diff_ci_low",
                   "hit_rate_top10_diff_ci_high", "random_gap_p", "random_spearman_p", "day_shuffled_gap_p",
                   "day_shuffled_spearman_p", "ci_days", "rule_flagged", "rule_lift", "jev_lift_same_budget",
                   "lift_diff_ci_low", "lift_diff_ci_high", "random_lift_p", "day_shuffled_lift_p",
                   "day_shuffled_hit_rate_p", "direction_ci_k", "direction_ci_level")
# The 24 hours' filings, both seeking on idx_filings_accepted_jd (keep the exact julianday(f.accepted_at)
# expression); tests check the plans. The recent table sorts only that window's rows.
RECENT_SQL = """
SELECT f.ticker, f.company, f.url, f.accepted_at, s.materiality, s.event, s.direction, b.route
FROM filings f JOIN scores s USING (accession_no) LEFT JOIN briefs b USING (accession_no)
WHERE julianday(f.accepted_at) >= julianday(?)
ORDER BY s.materiality DESC, julianday(f.accepted_at) DESC, f.accession_no LIMIT 25
"""

# CROSS JOIN fixes the join order: left to itself SQLite starts from idx_briefs_route, which reads every
# 'now' brief ever sent and grows with the store, instead of the one day of filings.
BRIEFED_NOW_SQL = """
SELECT COUNT(*) FROM filings f CROSS JOIN briefs b USING (accession_no)
WHERE b.route = 'now' AND julianday(f.accepted_at) >= julianday(?)
"""

# Must keep the exact julianday(scored_at) expression so SQLite seeks on idx_scores_scored_jd.
DAILY_SQL = "SELECT scored_at, cost_usd FROM scores WHERE julianday(scored_at) >= julianday(?)"
# The 24h tiles count Jev calls by when they were made, so backfill spend shows up; same index rule as above.
SPEND_SQL = """
SELECT COUNT(*) AS n, COALESCE(SUM(cost_usd), 0) AS cost, COALESCE(SUM(cost_usd IS NULL), 0) AS unknown
FROM scores
WHERE julianday(scored_at) >= julianday(?) AND julianday(scored_at) <= julianday(?)
"""

CSS = """
.viz-root { color-scheme: light; --surface-1:#fcfcfb; --surface-2:#f3f2ef; --rule:#e4e2dc;
  --text-primary:#0b0b0b; --text-secondary:#52514e; --series-1:#2a78d6; --warn:#b54708; }
@media (prefers-color-scheme: dark) { :root:where(:not([data-theme="light"])) .viz-root {
  color-scheme: dark; --surface-1:#1a1a19; --surface-2:#242422; --rule:#353532;
  --text-primary:#f0efec; --text-secondary:#c3c2b7; --series-1:#3987e5; --warn:#f0a35e; } }
:root[data-theme="dark"] .viz-root { color-scheme: dark; --surface-1:#1a1a19; --surface-2:#242422;
  --rule:#353532; --text-primary:#f0efec; --text-secondary:#c3c2b7; --series-1:#3987e5; --warn:#f0a35e; }
* { box-sizing: border-box; }
body { margin: 0; }
.viz-root { background: var(--surface-1); color: var(--text-primary); min-height: 100vh;
  font: 14px/1.45 system-ui, -apple-system, "Segoe UI", sans-serif; padding: 24px 16px; }
main { max-width: 960px; margin: 0 auto; }
h1 { font-size: 22px; margin: 0 0 4px; } h2 { font-size: 16px; margin: 32px 0 8px; }
h3 { font-size: 14px; margin: 20px 0 6px; }
.muted { color: var(--text-secondary); }
.warn { color: var(--warn); font-weight: 600; border-left: 3px solid var(--warn); padding-left: 8px; }
.tiles { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 12px; margin-top: 20px; }
.tile { background: var(--surface-2); border-radius: 8px; padding: 12px 14px; }
.tile b { display: block; font-size: 24px; font-variant-numeric: tabular-nums; }
.chart { width: 100%; max-width: 640px; height: auto; display: block; }
.chart .bar { fill: var(--series-1); } .chart .bar:hover { opacity: .8; }
.chart text { fill: var(--text-secondary); font-size: 12px; }
.chart .val { fill: var(--text-primary); font-weight: 600; }
.chart line { stroke: var(--rule); }
.scroll { overflow-x: auto; }
table { border-collapse: collapse; width: 100%; font-variant-numeric: tabular-nums; }
th, td { text-align: left; padding: 6px 10px 6px 0; border-bottom: 1px solid var(--rule); white-space: nowrap; }
th { color: var(--text-secondary); font-weight: 500; }
td.num, th.num { text-align: right; }
a { color: inherit; }
"""


def _tile(label: str, value: str, note: str = "") -> str:
    note_html = f'<span class="muted">{escape(note)}</span>' if note else ""
    return f'<div class="tile"><span class="muted">{escape(label)}</span><b>{escape(value)}</b>{note_html}</div>'


def _bar_chart(by_score: dict[str, dict[str, float]]) -> str:
    """Columns of mean |abnormal return| by score bucket, one series, labeled values."""
    keys = [k for k in SCORE_BUCKETS if k in by_score]
    if not keys:
        return ""
    w, h, left, bottom, top = 640, 280, 48, 56, 24
    plot_w, plot_h = w - left - 16, h - top - bottom
    peak = max(by_score[k]["mean_abs_ar"] for k in keys) or 1.0
    step = plot_w / 5
    bar_w = step * 0.56
    parts = [f'<svg class="chart" viewBox="0 0 {w} {h}" role="img" '
             'aria-label="Mean absolute next-day abnormal return by Jev materiality score">']
    for frac in (0.5, 1.0):
        y = top + plot_h * (1 - frac)
        parts.append(f'<line x1="{left}" x2="{w - 16}" y1="{y:.1f}" y2="{y:.1f}"/>'
                     f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end">{peak * frac:.1%}</text>')
    parts.append(f'<line x1="{left}" x2="{w - 16}" y1="{top + plot_h}" y2="{top + plot_h}"/>')
    for i, k in enumerate(SCORE_BUCKETS):
        cx = left + step * i + step / 2
        parts.append(f'<text x="{cx:.1f}" y="{top + plot_h + 18}" text-anchor="middle">{k}</text>')
        if k not in by_score:
            continue
        v, n = by_score[k]["mean_abs_ar"], by_score[k]["n"]
        bh = max(2.0, plot_h * v / peak)
        x, y = cx - bar_w / 2, top + plot_h - bh
        r = min(4.0, bh / 2)
        # Rounded top, square base on the axis.
        d = (f"M{x:.1f},{top + plot_h}V{y + r:.1f}Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f}"
             f"H{x + bar_w - r:.1f}Q{x + bar_w:.1f},{y:.1f} {x + bar_w:.1f},{y + r:.1f}V{top + plot_h}Z")
        parts.append(f'<path class="bar" d="{d}"><title>Score {k}: {v:.2%} mean move, {n} filings</title></path>'
                     f'<text class="val" x="{cx:.1f}" y="{y - 6:.1f}" text-anchor="middle">{v:.1%}</text>')
    parts.append(f'<text x="{left + plot_w / 2:.1f}" y="{h - 4}" text-anchor="middle">Jev materiality score</text>')
    parts.append("</svg>")
    return "".join(parts)


def _recent(conn: sqlite3.Connection, since: str) -> list[sqlite3.Row]:
    # Ties broken like the digest, newest first then by accession number, so the 25-row cut through
    # a run of equal scores keeps the same filings from one render to the next.
    return conn.execute(RECENT_SQL, (since,)).fetchall()


Day = tuple[date, int, float, int]


def _unknown_note(unknown: int) -> str:
    return f" ({unknown:,} unknown)" if unknown else ""


def _daily(conn: sqlite3.Connection, now: datetime, days: int = DAILY_DAYS) -> list[Day]:
    """(day, scores made, Jev cost, scores of unknown cost) for the last `days` Eastern-time days,
    today included, oldest first.

    Bucketed by when Jev was called (scored_at), not by the filing's date, so a backfill shows up as
    spend on the day it ran. Days with no calls are present with zeros so gaps are visible. A score
    Jev returned no token usage for has no cost: it is counted as unknown rather than as free.
    """
    today = now.astimezone(ET).date()
    first = today - timedelta(days=days - 1)
    start_utc = datetime.combine(first, time(), ET).astimezone(UTC)
    buckets = {first + timedelta(days=i): [0, 0.0, 0] for i in range(days)}
    rows = conn.execute(
        DAILY_SQL, (start_utc.isoformat(),),
    )
    for r in rows:
        b = buckets.get(datetime.fromisoformat(r["scored_at"]).astimezone(ET).date())
        if b is not None:
            b[0] += 1
            if r["cost_usd"] is None:
                b[2] += 1
            else:
                b[1] += r["cost_usd"]
    return [(d, int(n), float(c), int(u)) for d, (n, c, u) in sorted(buckets.items())]


def _daily_chart(daily: list[Day]) -> str:
    """Columns of Jev cost per day; hover shows the day's call count. Only the peak is labeled so
    fourteen values don't crowd the bars."""
    peak = max(c for _, _, c, _ in daily)
    if peak <= 0:
        return ""
    w, h, left, bottom, top = 640, 220, 56, 40, 24
    plot_w, plot_h = w - left - 16, h - top - bottom
    step = plot_w / len(daily)
    bar_w = step * 0.64
    base = top + plot_h
    parts = [f'<svg class="chart" viewBox="0 0 {w} {h}" role="img" aria-label="Jev cost per day">']
    for frac in (0.5, 1.0):
        y = top + plot_h * (1 - frac)
        parts.append(f'<line x1="{left}" x2="{w - 16}" y1="{y:.1f}" y2="{y:.1f}"/>'
                     f'<text x="{left - 8}" y="{y + 4:.1f}" text-anchor="end">${peak * frac:.4f}</text>')
    parts.append(f'<line x1="{left}" x2="{w - 16}" y1="{base}" y2="{base}"/>')
    peak_i = max(range(len(daily)), key=lambda i: daily[i][2])
    for i, (d, n, c, _) in enumerate(daily):
        cx = left + step * i + step / 2
        if i % 2 == (len(daily) - 1) % 2:  # every other day, always including today
            parts.append(f'<text x="{cx:.1f}" y="{base + 18}" text-anchor="middle">{d:%m-%d}</text>')
        if c <= 0:
            continue
        bh = max(2.0, plot_h * c / peak)
        x, y = cx - bar_w / 2, base - bh
        r = min(3.0, bh / 2, bar_w / 2)
        d_attr = (f"M{x:.1f},{base}V{y + r:.1f}Q{x:.1f},{y:.1f} {x + r:.1f},{y:.1f}"
                  f"H{x + bar_w - r:.1f}Q{x + bar_w:.1f},{y:.1f} {x + bar_w:.1f},{y + r:.1f}V{base}Z")
        parts.append(f'<path class="bar" d="{d_attr}"><title>{d:%a %b %d}: ${c:.4f}, {n:,} calls</title></path>')
        if i == peak_i:
            parts.append(f'<text class="val" x="{cx:.1f}" y="{y - 6:.1f}" text-anchor="middle">${c:.4f}</text>')
    parts.append("</svg>")
    return "".join(parts)


def _daily_table(daily: list[Day]) -> str:
    if not any(n for _, n, _, _ in daily):
        return f'<p class="muted">No Jev calls in the last {len(daily)} days.</p>'
    rows = "".join(
        f'<tr><td>{d:%a %b %d}</td><td class="num">{n:,}</td><td class="num">${c:.4f}{_unknown_note(u)}</td></tr>'
        for d, n, c, u in reversed(daily)
    )
    total_n = sum(n for _, n, _, _ in daily)
    total = f"${sum(c for _, _, c, _ in daily):.4f}{_unknown_note(sum(u for _, _, _, u in daily))}"
    return (_daily_chart(daily)
            + '<details><summary class="muted">Table view</summary><div class="scroll"><table>'
            '<tr><th>Day (ET)</th><th class="num">Scored</th><th class="num">Jev cost</th></tr>'
            + rows
            + f'<tr><th>Total</th><th class="num">{total_n:,}</th><th class="num">{total}</th></tr>'
            '</table></div></details>')


def _by_event_table(by_event: dict | None, k: object = None) -> str:
    """Score-vs-move within each event type. Absent from reports written before it existed. With `k` (the report's
    event_spearman_k) above 1 the intervals are family-wise over that many events, and the column says so; older
    reports and single-event ones keep the plain 90% heading."""
    if not by_event:
        return ""
    family = isinstance(k, int) and not isinstance(k, bool) and k > 1
    heading = f"90% family-wise CI over {k:,} events" if family else "90% CI"
    family_note = (f" Each interval is widened so that across all {k:,} events the chance any of them clears 0 when "
                   "Jev has no skill on any stays near 10%." if family else "")
    rows = "".join(
        f'<tr><td>{escape(ev)}</td><td class="num">{v["n"]:,}</td><td class="num">{v["mean_abs_ar"]:.2%}</td>'
        f'<td class="num">{fmt_metric(v.get("spearman"), ".2f")}</td><td class="num">{_event_ci(v)}</td></tr>'
        for ev, v in sorted(by_event.items(), key=lambda kv: (-kv[1]["n"], kv[0]))
    )
    return ('<h3>Within each event type</h3><div class="scroll"><table>'
            '<tr><th>Event</th><th class="num">Filings</th><th class="num">Mean |abnormal return|</th>'
            f'<th class="num">Rank correlation</th><th class="num">{heading}</th></tr>' + rows + "</table></div>"
            '<p class="muted">A grey interval spans 0: on this many filings that event\'s correlation can\'t be told '
            f'from none.{family_note}</p>')


def _event_ci(v: dict) -> str:
    """"+0.05 to +0.48", greyed when it spans 0; n/a in reports written before the interval and for events too small
    to have a Spearman."""
    low, high = v.get("spearman_ci_low"), v.get("spearman_ci_high")
    if not (isinstance(low, (int, float)) and isinstance(high, (int, float)) and _is_number(low)
            and _is_number(high) and math.isfinite(low) and math.isfinite(high)):
        return "n/a"
    text = f"{low:+.2f} to {high:+.2f}"
    return f'<span class="muted">{text}</span>' if low <= 0 <= high else text


# Rows in this order, any label a newer report adds after them.
DIRECTION_ORDER = ("good", "bad", "mixed", "neutral")


def _by_direction_table(by_direction: dict | None, k: object = None,
                        title: str = "Does the direction call get the sign right?") -> str:
    """Signed move and hit rate by Jev's direction label. Absent from reports written before it existed. With `k`
    (the report's direction_ci_k) above 1 the hit-rate intervals are family-wise over that many differences, and
    the columns say so; older reports and ones with a single difference keep the plain 90% headings. `title` heads
    the table, so the forward block's copy can say whose filings it covers."""
    if not by_direction:
        return ""
    family = isinstance(k, int) and not isinstance(k, bool) and k > 1
    ci = f"90% family-wise CI over {k:,}" if family else "90% CI"
    family_note = (f" The intervals are widened so that across all {k:,} of them the chance any clears 0 when no "
                   "label has an edge stays near 10%." if family else "")
    order = {label: i for i, label in enumerate(DIRECTION_ORDER)}
    rows = "".join(
        f'<tr><td>{escape(label)}</td><td class="num">{v["n"]:,}</td><td class="num">{v["mean_ar"]:+.2%}</td>'
        f'<td class="num">{fmt_metric(v.get("hit_rate"), ".0%")}</td>'
        f'<td class="num">{fmt_metric(v.get("base_rate"), ".0%")}</td>'
        f'<td class="num">{_hit_diff_ci(v, "hit_diff_ci")}</td>'
        f'<td class="num">{_material_hit(v)}</td>'
        f'<td class="num">{fmt_metric(v.get("material_base_rate"), ".0%")}</td>'
        f'<td class="num">{_hit_diff_ci(v, "material_hit_diff_ci")}</td></tr>'
        for label, v in sorted(by_direction.items(), key=lambda kv: (order.get(kv[0], len(order)), kv[0]))
    )
    return (f'<h3>{escape(title)}</h3>'
            '<p class="muted">"All filings" is how many moved that way whatever their label: the bar a hit rate has '
            f'to clear. "Minus all, {ci}" is a bootstrap interval for the difference; a grey one spans 0, so the '
            'label shows no edge over a label-blind call. The score 3+ columns wait for 20 such filings per label.'
            f'{family_note}</p>'
            '<div class="scroll"><table>'
            '<tr><th>Direction</th><th class="num">Filings</th><th class="num">Mean abnormal return</th>'
            f'<th class="num">Moved that way</th><th class="num">All filings</th><th class="num">Minus all, {ci}</th>'
            '<th class="num">Moved that way, score 3+</th><th class="num">All filings, score 3+</th>'
            f'<th class="num">Minus all, score 3+, {ci}</th></tr>'
            + rows + "</table></div>")


# Each direction's intervals for hit rate minus base rate, as key prefixes (each has _low and _high).
HIT_DIFF_KEYS = ("hit_diff_ci", "material_hit_diff_ci")
# Optional metrics of a by_direction entry, besides its required n and mean_ar; _report_problem checks each, and
# tests check that every key the evaluator writes there is listed. material_hit_rate also needs a material_n.
DIRECTION_METRICS = ("hit_rate", "base_rate", "material_hit_rate", "material_n", "material_base_rate",
                     *(f"{p}_{end}" for p in HIT_DIFF_KEYS for end in ("low", "high")))


def _hit_diff_ci(v: dict, key: str) -> str:
    """"+3% to +11%", greyed when it spans 0 (no evidence the label beats the base rate); n/a when the report has
    no interval there (older reports, labels without a call, too few material filings)."""
    low, high = v.get(f"{key}_low"), v.get(f"{key}_high")
    if not (isinstance(low, (int, float)) and isinstance(high, (int, float)) and _is_number(low)
            and _is_number(high) and math.isfinite(low) and math.isfinite(high)):
        return "n/a"
    text = f"{low:+.0%} to {high:+.0%}"
    return f'<span class="muted">{text}</span>' if low <= 0 <= high else text


def _material_hit(v: dict) -> str:
    """Hit rate over the filings scored 3 or higher, with how many there were; n/a in older reports. A report that
    withholds the rate (fewer than 20 such filings) still gives the count, so the cell says why it is n/a."""
    rate = fmt_metric(v.get("material_hit_rate"), ".0%")
    if rate != "n/a":
        return f"{rate} of {v['material_n']:,}"
    n = v.get("material_n")
    if isinstance(n, (int, float)) and _is_number(n) and n > 0 and v.get("hit_rate") is not None:
        return f'<span class="muted">n/a, {n:,} so far</span>'
    return rate


# The metrics each confidence split reports per half; anything else in a half is ignored.
CONFIDENCE_METRICS = {"materiality": ("spearman", "gap_ratio"), "direction": ("hit_rate",)}
# Each split's interval for high minus low: its key prefix, what it measures, and how a bound is formatted.
CONFIDENCE_DIFF = {"materiality": ("spearman_diff_ci", "rank correlation", "+.2f"),
                   "direction": ("hit_rate_diff_ci", "moved that way", "+.0%")}


def _by_confidence_table(by_confidence: dict | None) -> str:
    """Each half of the median-confidence splits. Absent from reports written before it, and from ones with too few
    scores that carry a confidence."""
    if not by_confidence:
        return ""
    rows, diffs = "", []
    for answer in CONFIDENCE_METRICS:
        split = by_confidence.get(answer)
        if not split:
            continue
        diffs.append(_confidence_diff(answer, split))
        median = split["median"]
        for half, label in (("low", f"below {median:.2f}"), ("high", f"{median:.2f}+")):
            v = split[half]
            rows += (f'<tr><td>{answer}</td><td>{label}</td><td class="num">{v["n"]:,}</td>'
                     f'<td class="num">{fmt_metric(v.get("spearman"), ".2f")}</td>'
                     f'<td class="num">{fmt_metric(v.get("gap_ratio"), ".2f", "x")}</td>'
                     f'<td class="num">{fmt_metric(v.get("hit_rate"), ".0%")}</td></tr>')
    if not rows:
        return ""
    return ('<h3>Does Jev\'s confidence mean anything?</h3>'
            '<p class="muted">Split at the median confidence; the confident half should rank and call the sign '
            'better.</p><div class="scroll"><table>'
            '<tr><th>Answer</th><th>Confidence</th><th class="num">Filings</th><th class="num">Rank correlation</th>'
            '<th class="num">Top 10% / bottom 50%</th><th class="num">Moved that way</th></tr>'
            + rows + "</table></div>"
            f'<p class="muted">High minus low, 90% CI: {"; ".join(diffs)}.</p>')


def _confidence_diff(answer: str, split: dict) -> str:
    """"rank correlation +0.05 to +0.31", marked when it spans 0 (no evidence either way); n/a in older reports."""
    key, label, spec = CONFIDENCE_DIFF[answer]
    low, high = split.get(f"{key}_low"), split.get(f"{key}_high")
    if not (isinstance(low, (int, float)) and isinstance(high, (int, float)) and _is_number(low)
            and _is_number(high) and math.isfinite(low) and math.isfinite(high)):
        return f"{label} n/a"
    text = f"{label} {low:{spec}} to {high:{spec}}"
    return text + " (no clear difference)" if low <= 0 <= high else text


def _confidence_problem(by_confidence: object) -> str | None:
    if not isinstance(by_confidence, dict):
        return "'by_confidence' not an object"
    for answer, split in by_confidence.items():
        if answer not in CONFIDENCE_METRICS:
            continue  # a split a newer report adds; the table doesn't show it
        if not (isinstance(split, dict) and _is_number(split.get("median")) and math.isfinite(split["median"])):
            return f"confidence split {answer!r} needs a numeric 'median'"
        for half in ("low", "high"):
            v = split.get(half)
            if not (isinstance(v, dict) and _is_number(v.get("n"))
                    and all(v.get(k) is None or _is_number(v[k]) for k in CONFIDENCE_METRICS[answer])):
                return f"confidence split {answer!r} needs a {half!r} half with numeric 'n' and metrics"
        key = CONFIDENCE_DIFF[answer][0]
        if not all(split.get(k) is None or _is_number(split[k]) for k in (f"{key}_low", f"{key}_high")):
            return f"confidence split {answer!r} has a non-numeric {key!r} bound"
    return None


def _headline_tiles(m: dict, random: tuple[str, str] | None = None, report: dict | None = None) -> list[str]:
    """Gap, rank correlation and top-10 hit rate tiles for the full report or its forward block, which share
    keys. `random` is the shuffled-baseline note for the gap and the correlation tiles, when there is one.
    `report` is the full report, for its shuffle count; `m` itself when omitted.

    Undefined metrics are null in the report (NaN in reports written before that) and show as n/a.
    """
    gap_note, rho_note = random or ("", "")
    report = m if report is None else report
    # The gap and Spearman intervals resample whole event days; ci_days is absent in reports written before they did.
    days = m.get("ci_days")
    over = f" over {days:,.0f} days" if _is_number(days) else ""
    ci = fmt_metric(m.get("gap_ci_low"), ".2f"), fmt_metric(m.get("gap_ci_high"), ".2f")
    if "n/a" not in ci:  # absent in older reports
        gap_note = ", ".join(filter(None, (f"90% CI {ci[0]}-{ci[1]}x{over}", gap_note)))
    rho_ci = fmt_metric(m.get("spearman_ci_low"), ".2f"), fmt_metric(m.get("spearman_ci_high"), ".2f")
    if "n/a" not in rho_ci:  # absent in reports written before the interval existed
        rho_note = ", ".join(filter(None, (f"90% CI {rho_ci[0]} to {rho_ci[1]}{over}", rho_note)))
    return [
        _tile("Top 10% / bottom 50%", fmt_metric(m.get("gap_ratio"), ".2f", "x"), gap_note),
        _tile("Rank correlation", fmt_metric(m.get("spearman"), ".2f"), rho_note),
        _tile("Top-10 daily picks > 3%", fmt_metric(m.get("hit_rate_top10_daily"), ".0%"), _top10_note(m, report)),
    ]


def _p_note(p: float | None, label: str = "p") -> str:
    """", p=0.030" after a shuffled-baseline note; nothing when the p-value is undefined or, in reports written
    before it was recorded, absent."""
    return f", {label}={fmt_p(p)}" if p is not None and math.isfinite(p) else ""


def _shuffles_note(report: dict, p: float | None) -> str:
    """" over 2,000 shuffles" after a shown p-value; nothing when it isn't shown or the report predates the count."""
    n = report.get("shuffles")
    if not (isinstance(n, (int, float)) and _is_number(n) and n > 0 and isinstance(p, (int, float))
            and _is_number(p) and math.isfinite(p)):
        return ""
    return f" over {n:,.0f} shuffles"


def _shuffle_p_note(report: dict, m: dict, metric: str) -> str:
    """"p=0.120, within-day p=0.300 over 2,000 shuffles" for `metric` ("gap", "spearman" or "lift") of `m`, the
    full report or its forward block, leaving out either p-value when it is undefined or, in older reports,
    absent."""
    whole, day = m.get(f"random_{metric}_p"), m.get(f"day_shuffled_{metric}_p")
    note = (_p_note(whole) + _p_note(day, "within-day p")).removeprefix(", ")
    shown = next((p for p in (whole, day) if _p_note(p)), None)
    return note + _shuffles_note(report, shown)


def _forward_section(report: dict) -> str:
    """The live forward period as its own row of tiles: filings scored before their event day's close, the clean
    test of whether Jev ranks news it can't have seen. Its size alone while it is too small to evaluate; nothing
    for reports written before it was recorded."""
    n = report.get("forward_n")
    if not _is_number(n):
        return ""
    head = '<h3>Live forward period</h3><p class="muted">'
    count = f"{n:,.0f} filing{'' if n == 1 else 's'} scored before their event day's close"
    forward = report.get("forward")
    if not forward:
        return f"{head}{count} so far, too few to evaluate on their own yet.</p>"
    # No shuffled mean for the forward period, just how often a shuffle of its scores (over all forward filings,
    # then within each forward day) matches or beats Jev.
    gap_note, rho_note = (_shuffle_p_note(report, forward, metric) for metric in ("gap", "spearman"))
    p_notes = (gap_note, rho_note)
    # The rule comparison is absent in reports written before it was computed over the forward rows.
    rule = _rule_paragraph(report, forward) if _is_number(forward.get("rule_flagged")) else ""
    # The direction table too is absent in reports written before it was computed over the forward rows; a backfill
    # hit rate can be Jev remembering which way the stock went, so this is the one a live brief's tone rests on.
    direction = _by_direction_table(forward.get("by_direction"), forward.get("direction_ci_k"),
                                    "Does the direction call get the sign right on live filings?")
    return (f"{head}{count}, so the move each is judged on was still to come when Jev scored it. "
            f'The cleaner test of the numbers above.</p><div class="tiles">'
            f'{"".join(_headline_tiles(forward, p_notes, report))}</div>{rule}{direction}')


def _rule_paragraph(report: dict, m: dict) -> str:
    """The item-code rule's flag count and lift against Jev's lift at the same alert volume, for `m`, the full
    report or its forward block, which share keys. Jev's lift carries how often a shuffle of the scores reaches it at
    the same k, when the report has those p-values."""
    note = _shuffle_p_note(report, m, "lift")
    return (f'<p class="muted">Item-code rule ({m["rule_flagged"]:,.0f} flags): '
            f'lift {fmt_metric(m.get("rule_lift"), ".2f", "x")}. '
            f'Jev at the same alert volume: lift {fmt_metric(m.get("jev_lift_same_budget"), ".2f", "x")}'
            f'{f" ({note})" if note else ""}.'
            f'{_lift_diff_note(m)}</p>')


def _lift_diff_note(report: dict) -> str:
    """" Jev minus rule, 90% CI: +0.05 to +0.40." after the lifts, marked when it spans 0 so it reads as no clear edge
    either way; nothing when the interval is missing (older reports) or undefined."""
    low, high = report.get("lift_diff_ci_low"), report.get("lift_diff_ci_high")
    if not (isinstance(low, (int, float)) and isinstance(high, (int, float)) and _is_number(low)
            and _is_number(high) and math.isfinite(low) and math.isfinite(high)):
        return ""
    text = f" Jev minus rule, 90% CI: {low:+.2f} to {high:+.2f}"
    return text + (" (no clear edge either way)." if low <= 0 <= high else ".")


def _top10_note(m: dict, report: dict) -> str:
    """What the top-10 hit rate of `m` (the full report or its forward block) is up against: the share of every
    filing on the same days that moved over 3% (n/a in reports written before it was recorded), how many days it
    pools, and, when there are any, the 90% interval for the hit rate minus that share (n/a in reports written
    before the interval) and how often a within-day shuffle of the scores picks as many movers (left out when
    undefined or absent). `report` is the full report, for its shuffle count."""
    note = f"{fmt_metric(m.get('big_move_base_rate'), '.0%')} of all filings those days"
    days = m.get("top10_days")  # absent in the oldest reports
    if _is_number(days):
        note += f", {days:,} day{'' if days == 1 else 's'}"
        if isinstance(days, (int, float)) and days > 0:
            p = m.get("day_shuffled_hit_rate_p")
            note += f"; minus all, 90% CI {_top10_diff_ci(m)}{_p_note(p, 'within-day p')}{_shuffles_note(report, p)}"
    return note


def _top10_diff_ci(report: dict) -> str:
    low, high = report.get("hit_rate_top10_diff_ci_low"), report.get("hit_rate_top10_diff_ci_high")
    if not (isinstance(low, (int, float)) and isinstance(high, (int, float)) and _is_number(low)
            and _is_number(high) and math.isfinite(low) and math.isfinite(high)):
        return "n/a"
    text = f"{low:+.0%} to {high:+.0%}"
    return text + " (no clear edge)" if low <= 0 <= high else text


def _coverage_note(report: dict) -> str:
    """How many filings were folded into another of the same company-day, and how many scored filings the
    evaluation left out for lack of prices; empty in older reports."""
    parts = []
    folded = report.get("same_day_folded")
    if isinstance(folded, (int, float)) and _is_number(folded) and folded > 0:
        parts.append(f"{folded:,.0f} same-day filing{'s' if folded != 1 else ''} folded into the company's most "
                     "material one")
    unpriced, no_ticker = report.get("unpriced"), report.get("no_ticker")
    if isinstance(unpriced, (int, float)) and _is_number(unpriced) and unpriced > 0:
        parts.append(f"{unpriced:,.0f} scored filing{'s' if unpriced != 1 else ''} not priced")
    if isinstance(no_ticker, (int, float)) and _is_number(no_ticker) and no_ticker > 0:
        parts.append(f"{no_ticker:,.0f} with no ticker")
    return f" ({', '.join(parts)})" if parts else ""


def _cap_note(report: dict) -> str:
    """Says the means are capped and how many filings the cap touched; empty for reports without a cap."""
    cap, capped = report.get("abs_ar_cap"), report.get("capped")  # absent in older reports
    if not (isinstance(cap, (int, float)) and _is_number(cap) and math.isfinite(cap) and _is_number(capped)):
        return ""
    return (f'<p class="muted">Means cap |abnormal return| at {cap:.2%} '
            f'({capped:,} filing{"s" if capped != 1 else ""} capped).</p>')


def _last_pass(conn: sqlite3.Connection) -> datetime | None:
    """When the most recent scheduled pass started, the same reading `tape stats` gives; None if none has."""
    row = conn.execute(LAST_PASS_SQL).fetchone()
    return datetime.fromisoformat(row["started_at"]) if row else None


def _last_pass_html(last: datetime | None, now: datetime) -> str:
    """The last pass time, as a warning when none has run or it is stale at build time (pass_is_stale):
    without it an empty 24-hour section from a stopped schedule reads like a quiet day."""
    if last is None:
        return ('<p class="warn" role="status">No pipeline pass has run yet, so nothing below is live. '
                'Check that the scheduled job is set up.</p>')
    when = f"{last.astimezone(ET):%Y-%m-%d %H:%M} ET"
    age = now - last
    if not pass_is_stale(last, now):
        return f'<p class="muted">Last pipeline pass: {escape(when)}.</p>'
    return (f'<p class="warn" role="status">Last pipeline pass: {escape(when)}, {describe_age(age)} before this '
            'page was built. '
            'If that isn\'t a weekend or holiday, check that the scheduled job is still running.</p>')


def build(conn: sqlite3.Connection, report: dict | None, now: datetime | None = None) -> str:
    now = now or datetime.now(UTC)
    since = (now - timedelta(hours=24)).isoformat()
    spend = conn.execute(SPEND_SQL, (since, now.isoformat())).fetchone()
    # "Briefed now" is about what is news, so it stays keyed on when EDGAR accepted the filing.
    briefs = conn.execute(BRIEFED_NOW_SQL, (since,)).fetchone()[0]

    tiles = [
        _tile("Filings scored, 24h", f"{spend['n']:,}"),
        _tile("Briefed now", f"{briefs:,}"),
        # Scores Jev returned no usage for aren't in the total; say how many so it isn't read as complete.
        _tile("Jev cost, 24h", f"${spend['cost']:.4f}",
              f"{spend['unknown']:,} of unknown cost" if spend["unknown"] else ""),
    ]
    eval_html = ('<p class="muted">No evaluation yet. Run <code>tape backfill</code> '
                 'then <code>tape evaluate</code>.</p>')
    if report:
        tiles.extend(_headline_tiles(report, (
            f"random {fmt_metric(report.get('random_gap_ratio'), '.2f', 'x')}{_p_note(report.get('random_gap_p'))}"
            f"{_p_note(report.get('day_shuffled_gap_p'), 'within-day p')}"
            f"{_shuffles_note(report, report.get('random_gap_p'))}",
            f"random {fmt_metric(report.get('random_spearman'), '.2f')}{_p_note(report.get('random_spearman_p'))}"
            f"{_p_note(report.get('day_shuffled_spearman_p'), 'within-day p')}"
            f"{_shuffles_note(report, report.get('random_spearman_p'))}",
        )))
        by_score = report["by_score"]
        # Same buckets and order as the chart; build() can be handed a report that never went through
        # _read_report, so the label is escaped like every other string from the report.
        rows = "".join(
            f'<tr><td>{escape(k)}</td><td class="num">{by_score[k]["n"]:,}</td>'
            f'<td class="num">{by_score[k]["mean_abs_ar"]:.2%}</td></tr>'
            for k in SCORE_BUCKETS if k in by_score
        )
        eval_html = (
            f'<p class="muted">{report["n"]:,} filings with next-day prices{_coverage_note(report)}. '
            'Higher scores should mean bigger moves.</p>'
            + _cap_note(report)
            + _bar_chart(report["by_score"])
            + '<details><summary class="muted">Table view</summary><div class="scroll"><table>'
            '<tr><th>Score</th><th class="num">Filings</th><th class="num">Mean |abnormal return|</th></tr>'
            + rows + "</table></div></details>"
            + _by_event_table(report.get("by_event"), report.get("event_spearman_k"))
            + _by_direction_table(report.get("by_direction"), report.get("direction_ci_k"))
            + _by_confidence_table(report.get("by_confidence"))
            + _rule_paragraph(report, report)
            + _forward_section(report)
        )

    recent = _recent(conn, since)
    recent_rows = "".join(
        f'<tr><td class="num">{r["materiality"]:.1f}</td><td>{escape(r["ticker"] or "")}</td>'
        f'<td><a href="{escape(r["url"])}">{escape(r["company"])}</a></td><td>{escape(r["event"])}</td>'
        f'<td>{escape(r["direction"])}</td><td>{escape(r["route"] or "")}</td></tr>'
        for r in recent
    ) or '<tr><td colspan="6" class="muted">Nothing scored in the last 24 hours.</td></tr>'

    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Tape dashboard</title><style>{CSS}</style></head>
<body><div class="viz-root"><main>
<h1>Tape</h1>
<p class="muted">SEC 8-K filings scored by Jev. Updated {now:%Y-%m-%d %H:%M} UTC.</p>
{_last_pass_html(_last_pass(conn), now)}
<div class="tiles">{"".join(tiles)}</div>
<h2>Does a higher score mean a bigger move?</h2>
{eval_html}
<h2>Jev volume and cost, last {DAILY_DAYS} days</h2>
{_daily_table(_daily(conn, now))}
<h2>Highest-scored filings, last 24 hours</h2>
<div class="scroll"><table>
<tr><th class="num">Score</th><th>Ticker</th><th>Company</th><th>Event</th><th>Direction</th><th>Route</th></tr>
{recent_rows}
</table></div>
</main></div></body></html>
"""


def write(conn: sqlite3.Connection, out: Path, report_path: Path | None) -> Path:
    report = _read_report(report_path) if report_path and report_path.exists() else None
    write_atomic(out, build(conn, report))
    return out


def _read_report(path: Path) -> dict | None:
    """The report, or None if it can't be used: one bad file shouldn't take the rest of the page down."""
    try:
        report = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as e:
        log.warning("ignoring unreadable eval report %s: %s", path, e)
        return None
    problem = "not a JSON object" if not isinstance(report, dict) else _report_problem(report)
    if problem:
        log.warning("ignoring unreadable eval report %s: %s", path, problem)
        return None
    return report


def _is_number(x: object) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool)


def _report_problem(report: dict) -> str | None:
    """What build() would trip over, if anything. Optional metrics may be missing or null; they show as n/a."""
    for key in REQUIRED_METRICS:
        if not _is_number(report.get(key)):
            return f"{key!r} missing or not a number"
    for key in REPORT_METRICS:
        if not (report.get(key) is None or _is_number(report[key])):
            return f"{key!r} not a number"
    by_score = report.get("by_score")
    if not isinstance(by_score, dict):
        return "'by_score' missing or not an object"
    for k, v in by_score.items():
        # Anything else would be listed in the table but have no column in the chart.
        if k not in SCORE_BUCKETS:
            return f"score bucket {k!r} is not one of {', '.join(SCORE_BUCKETS)}"
        if not (isinstance(v, dict) and _is_number(v.get("n")) and _is_number(v.get("mean_abs_ar"))
                and math.isfinite(v["mean_abs_ar"])):
            return f"score bucket {k!r} needs numeric 'n' and 'mean_abs_ar'"
    by_event = report.get("by_event")  # optional: older reports don't have it
    if by_event is not None:
        if not isinstance(by_event, dict):
            return "'by_event' not an object"
        for k, v in by_event.items():
            if not (isinstance(v, dict) and _is_number(v.get("n")) and _is_number(v.get("mean_abs_ar"))
                    and math.isfinite(v["mean_abs_ar"])
                    and all(v.get(key) is None or _is_number(v[key]) for key in EVENT_METRICS)):
                return f"event {k!r} needs numeric 'n' and 'mean_abs_ar'"
    problem = _direction_problem(report.get("by_direction"))  # optional: older reports don't have it
    if problem:
        return problem
    if not (report.get("forward_n") is None or _is_number(report["forward_n"])):  # absent in older reports
        return "'forward_n' not a number"
    forward = report.get("forward")
    if forward is not None:
        if not isinstance(forward, dict):
            return "'forward' not an object"
        for key in FORWARD_METRICS:
            if not (forward.get(key) is None or _is_number(forward[key])):
                return f"forward {key!r} not a number"
        problem = _direction_problem(forward.get("by_direction"), "forward ")  # absent in older reports
        if problem:
            return problem
    by_confidence = report.get("by_confidence")  # optional: older reports don't have it
    if by_confidence is not None:
        return _confidence_problem(by_confidence)
    return None


def _direction_problem(by_direction: object, where: str = "") -> str | None:
    """What the direction table would trip over in `by_direction` (the report's, or its forward block's when `where`
    is "forward "), if anything. None is fine: reports written before it existed have none."""
    if by_direction is None:
        return None
    if not isinstance(by_direction, dict):
        return f"{where}'by_direction' not an object"
    for k, v in by_direction.items():
        if not (isinstance(v, dict) and _is_number(v.get("n")) and _is_number(v.get("mean_ar"))
                and math.isfinite(v["mean_ar"])
                and all(v.get(key) is None or _is_number(v[key]) for key in DIRECTION_METRICS)
                and (v.get("material_hit_rate") is None or _is_number(v.get("material_n")))):
            return f"{where}direction {k!r} needs numeric 'n' and 'mean_ar'"
    return None
