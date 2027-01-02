# Tape: Architecture

Tape reads every new SEC 8-K filing, uses Jev to score how material each one is, and has an always-on Agent37 agent brief you on Telegram about only the few that matter.

## Overview

**Problem.** Companies file hundreds of 8-Ks a day. Most are routine (a bylaw tweak, a shareholder vote tally). A few move the stock: a CEO exit, a guidance cut, a large acquisition. Finding those means skimming everything.

**Split of work.**

- **Jev judges.** Fast, cheap yes/no, choice and score questions on every filing. It never writes text.
- **Agent37 acts.** It runs the schedule, reads the full text of the top filings, writes the briefs, and messages you.

**Success metric.** Filings Jev scores as highly material should move their stock more the next trading day than filings it scores as routine. The target is a clear, measurable gap: the top 10% by score showing at least 2x the average absolute next-day abnormal return of the bottom 50%.

## System diagram

```mermaid
flowchart LR
    EDGAR["SEC EDGAR<br/>8-K Atom feed"] --> INGEST
    subgraph WS["Agent37 workspace"]
        INGEST["Ingest + clean<br/>8-Ks every 5 min<br/>text + EX-99.1"] --> SCORER["Jev scorer<br/>5 questions"]
        SCORER --> ROUTER["Router<br/>score thresholds"]
        SCORER -- scores --> STORE[("SQLite store<br/>filings, scores,<br/>briefs, outcomes")]
        ROUTER -- now --> AGENT["Agent writes brief<br/>reads full filing<br/>3-line summary"]
        STORE --> EVAL["Nightly evaluator<br/>prices, returns<br/>builds dashboard"]
    end
    SCORER <--> JEV["Jev API (TypeSafe)"]
    ROUTER -- digest --> TG["Telegram"]
    AGENT -- brief --> TG
```

Every filing passes through ingest, Jev scoring and the router in a few seconds. Only filings routed `now` wake the agent, and `log` filings stop at the store.

## Components

Everything runs inside one Agent37 workspace. Plain Python does the repeatable work (fetch, score, store), and the agent is only asked to do judgment-heavy writing on the top filings. That keeps model credits low and the pipeline testable.

| Component | Module | Job | Runs as |
| --- | --- | --- | --- |
| Ingester | `tape/edgar.py` | Polls EDGAR's latest-filings Atom feed for 8-Ks, then pulls each filing's main document and press release exhibit (EX-99.1, or the first other EX-99 when there is none), reading at most 5 MB of each document and giving up on any EDGAR request that takes longer than 60 s (retried once, since a second attempt usually trickles too), except an exhibit, which is scored from what arrived by then if that is at least 500 characters of text, and the main document of a filing whose exhibit has text, which keeps what arrived and loses only its tail | Agent37 scheduled job, every 5 minutes in market hours |
| Cleaner | `tape/clean.py` | Strips HTML, keeps the item headings and the first part of the exhibit, labeled with its type, trims to Jev's input budget | Same job, after ingest |
| Scorer | `tape/score.py` | Sends each cleaned filing to Jev with the question set below; stores every answer and its cost | Same job, after clean |
| Router | `tape/route.py` | Applies thresholds: brief now, add to the evening digest, or log only | Same job, after score |
| Briefer | `skills/tape-brief.md` | Reads the full filing for routed items and writes a three-line brief | The Agent37 agent itself |
| Notifier | `tape/notify.py` | Sends briefs and the digest to Telegram | Agent37's Telegram integration, or the Bot API fallback |
| Store | `tape/db.py` | Filings, scores, briefs, price outcomes and a log of each pipeline pass | A SQLite file in the workspace |
| Evaluator | `tape/evaluate.py` | Pulls prices, computes next-day abnormal returns, compares score groups and baselines | Nightly scheduled job, plus a one-time backfill |
| Dashboard | `tape/dashboard.py` | One page: today's scored filings, mean move by score and the score-vs-move correlation within each event type with its 90% interval (family-wise over the event types once there are several), the live forward period on its own, cost per day | Static HTML rebuilt nightly |

**Feed gaps.** The feed holds the latest 100 entries, so filings can scroll off between passes. A pass flags a full feed that shares nothing with the store, and a daily `tape backfill` reads EDGAR's daily index to pick up whatever was missed. A weekday with no index is reported rather than treated as a day with no filings, since the index may be late or refused; federal holidays, when EDGAR is closed, are left out of that count.

**EDGAR rules to respect.** No API key is needed. The SEC caps automated access at 10 requests per second and blocks IPs that exceed it, so the ingester throttles to 5 per second and sends a descriptive User-Agent with a contact email ([SEC developer resources](https://www.sec.gov/about/developer-resources)).

## Jev question design

Each filing gets one Jev request with five questions answered in parallel. The `state` is a JSON object with the company name, the 8-K item numbers and the cleaned filing text.

| Key | Type | Question | Used for |
| --- | --- | --- | --- |
| `materiality` | score (5 levels) | How likely is this filing to change how investors value the company? Routine to market-moving | The main ranking |
| `event` | choice | What kind of event is this? Leadership change, earnings or guidance, M&A, financing or debt, legal or regulatory, restructuring or layoffs, routine governance, other | Labels, filters, eval by event type |
| `direction` | choice | Is the news good, bad, mixed or neutral for shareholders? | Brief tone, a second backtest |
| `surprise` | noul | Does this filing reveal something investors likely did not expect? | Separates a scheduled earnings release from a sudden CEO exit |
| `boilerplate` | noul | Is this mostly procedural or legal boilerplate? | Fast discard of noise |

Jev's score primitive returns an expected score from 0 to 4 for a five-level rubric. Tape stores it shifted to a 1 to 5 scale so it reads naturally.

**Routing rule (starting thresholds, tuned during evaluation).**

- **Brief now:** materiality of 4 or more, or materiality 3+ with `surprise` above 0.7.
- **Evening digest:** materiality of 2.75 or more.
- **Log only:** everything else, including any filing with `boilerplate` above 0.8.

Any cutoff can be overridden for one event label (for example a stricter brief-now bar for
`earnings_guidance`, which is scheduled and frequent) with `TAPE_<THRESHOLD>__<EVENT>`.

Jev answers in roughly 70 to 500 ms and input costs $0.042 per million tokens, with output free ([Builder.io](https://www.builder.io/blog/what-is-jev)). At roughly 300 filings a day and about 2,000 tokens each, scoring costs a few cents a day.

## Data model

Four SQLite tables, all keyed on the EDGAR accession number so every stage can be rerun without duplicates.

| Table | Key columns | Notes |
| --- | --- | --- |
| `filings` | accession_no (PK), cik, ticker, company, form, items, accepted_at (ET), url, clean_text, truncated, cut_at_deadline | `accepted_at` decides the event day: after the 4:00 pm ET close (1:00 pm on NYSE's early-close days) counts toward the next trading day. `truncated` is 1 when the body or exhibit was cut off at the download deadline or size cap before the scored text ended (a cut past what `state_text` keeps is not flagged); `cut_at_deadline` is 1 when that cut was the deadline, which a later fetch may get past |
| `scores` | accession_no, model, materiality, event, direction, surprise, boilerplate, raw_json, input_tokens, cost_usd, latency_ms, scored_at, materiality/event/direction_confidence, materiality_probs | Keeps the full Jev response so thresholds can be re-tuned without re-scoring; confidence columns flag uncertain scores for review, and the evaluator checks whether they track accuracy |
| `briefs` | accession_no, route (now / digest / log), brief_text, sent_at | Only routed filings get a brief |
| `outcomes` | accession_no, event_day, stock_return, market_return, abnormal_return, abs_abnormal_return | Filled by the evaluator once the next day's prices exist |

Filings without a listed ticker (private debt issuers, funds) are stored but skipped in the evaluation. A joint 8-K (a parent and its subsidiaries filing one document) is listed once per filer; it is fetched once and stored under the first filer the ticker map knows, so a subsidiary listed ahead of its parent doesn't leave it without one. If the ticker map can't be downloaded when a filing is fetched (or the download isn't a ticker map, such as an error body served with a 200, which is never cached), the filing is stored without one and each pass fills it in from the map for up to a week afterwards. `tape backfill` does the same for the days it covers, so rerunning one repairs older filings.

## Evaluation

The test: do higher Jev materiality scores line up with bigger next-day stock moves, and does Jev beat a dumb rule?

**Method.**

1. **Backfill.** Pull the last 3 months of 8-Ks for listed companies and score them all.
2. **Event day.** The trading day the market first saw the filing (`accepted_at` before 4:00 pm ET on a trading day = same day, otherwise the next trading day). On NYSE's early-close days (the day after Thanksgiving, and Dec 24 and Jul 3 when they fall Monday to Thursday) the close is 1:00 pm, so a filing after it counts toward the next trading day. Trading days come from NYSE's holiday schedule (plus past unscheduled closures), not from the price download, so a session the download is missing leaves its filings and the next day's unpriced until a later run fills it in, rather than folding two days into one. `tape evaluate` names any such session older than the newest settled one, with the number of filings waiting on it, so an unscheduled closure missing from the calendar gets noticed before its filings age out. Filings that never get an outcome (a ticker Yahoo doesn't carry, such as a preferred, warrant or delisted name, or no ticker at all) drop out of every metric; the report and the dashboard say how many scored filings that old went unpriced, so a skewed sample doesn't pass for a complete one.
3. **Move.** Abnormal return = stock return minus S&P 500 return (SPY) on the event day. Use the absolute value, since a big drop matters as much as a big jump. For the mean-based metrics (score buckets, gap ratio and its interval, lifts) it is capped at the 99th percentile of the evaluated sample, so one extreme move can't set a group's average on its own; the report says how many filings were capped.
4. **One draw per company-day.** The move is the ticker's on the event day, so two 8-Ks a company filed that day share one outcome. Each `(ticker, event_day)` is evaluated once, through its most material filing (ties to the lower accession number), carrying the union of the item codes filed that day so the rule baseline sees every flagged item rather than only those of the filing Jev ranked first, and the report and the dashboard say how many filings were folded that way, so the sample counts company-days rather than filings.
5. **Compare groups.** Average absolute abnormal return by materiality score, 1 through 5.

**Baselines Jev has to beat.**

- **Random:** shuffled scores, 2,000 times. Shows what no skill looks like, and the one-sided permutation p-value next to it (share of shuffles that match or beat Jev) says how unusual the gap and Spearman are at this sample size. A second, stricter p-value shuffles scores only among filings on the same event day: a model that only knows which days are volatile (heavy market days carry many big moves at once) passes the whole-sample shuffle but not this one, and ranking within a day is what the daily picks and routing use. The text report and the dashboard's gap and rank-correlation tiles print both with the shuffle count (`p=0.004, within-day p=0.090 over 2,000 shuffles`), and the report records it as `shuffles`; the within-day one is undefined when no day has two or more filings. The count sets how finely a p-value resolves: the smallest is 1/2,001 (printed `0.0005` rather than `0.000`), and near p = 0.05 its own Monte Carlo error is about 0.005, small enough that two printed p-values a few hundredths apart really differ. At 200 shuffles that error was 0.015. The shuffles are scored in batches from ranks computed once, so 2,000 of each kind on a few thousand filings take well under a second.
- **Item-code rule:** flag any 8-K with items 1.01 (major agreement), 2.01 (acquisition), 2.02 (earnings) or 5.02 (executive change). This is what a programmer would write without any AI, so beating it is the real proof.

**Metrics.**

| Metric | What it answers |
| --- | --- |
| Mean absolute abnormal return, top 10% vs bottom 50% | The headline gap |
| Rank correlation (Spearman) between score and move, with a 90% bootstrap interval that resamples whole event days | Does the whole ranking work, not just the top; the interval says how far it could move on another sample of the same number of days |
| Hit rate: share of top-10 daily picks that moved over 3%, pooled over days with more than 10 filings, beside the share of all filings on those days that did, with a 90% bootstrap interval for the difference that resamples whole days (picks on one day share a market), and a within-day permutation p-value (how often shuffling the scores among each day's filings picks as many movers; undefined without such a day) | Would the Telegram pings have been worth reading, or would any 10 of that day's filings have done as well; the interval says how precisely the edge over the base rate is measured, and the p-value how often a random 10 from each day would have matched the hit rate, which on a short period with few busy days can be common even when the interval clears 0 |
| Mean signed abnormal return by direction label, and the share of `good` and `bad` filings that moved that way (labels with 5+ filings; the mean is clipped at the same cap, on both tails), and that share again over filings scored 3+, the news briefs go out for (once a label has 20+ of them); each share next to its base rate, the share of all evaluated (or all 3+) filings that moved that way whatever their label, with a bootstrap interval for the difference; those intervals are family-wise over the k differences reported (each at 1 - 0.10 / k, the plain 90% interval when there is one), so one cleared label among eight isn't read off noise | Can the brief's tone be trusted, and is it better than a label-blind guess |
| Spearman and the top 10% / bottom 50% gap on each side of the median materiality confidence, and the direction hit rate on each side of the median direction confidence (each half needs 20+ filings; scores stored before confidence was recorded are left out), with a 90% bootstrap interval for high minus low on each, resampled within each half | Does a low-confidence score deserve less trust, or is passing confidence to the agent just noise; an interval spanning 0 means this sample can't tell |
| Lift of the item-code rule's flags, and of Jev's top k at the same alert volume (k = the rule's flag count), with a 90% bootstrap interval for Jev minus rule that recounts the flags and Jev's top k in each resample, and permutation p-values for Jev's lift (whole-sample and within-day: how often the top k of a score shuffle reaches it; undefined when the rule flags none or all filings) | Is Jev worth paying for over a regex; an interval spanning 0 means neither has a clear edge on this sample, and the p-values say whether a scorer with no information could have reached Jev's lift at that volume |
| Cost per filing and latency | Proof it is cheap enough to run on everything |

Every interval is a percentile bootstrap over 1000 resamples. The gap and Spearman intervals, on the full sample and the forward period alike, and the forward Jev-minus-rule interval draw whole event days rather than single filings: filings on one day share its market (a CPI print or a sector selloff moves them together, and on a busy earnings day dozens ride the same index move), so drawing them one at a time treats a few days' shocks as many independent draws and gives intervals that are too narrow. The report records how many days each is drawn over (`ci_days`), the text report and the dashboard print it beside the interval, and the interval is n/a below 10 days. For one release the report also keeps the filing-level full-sample intervals (`gap_ci_iid_low/high`, `spearman_ci_iid_low/high`) so the change in width can be seen; on a year of filings the day-clustered draws take about as long as those. A resample on which the statistic is undefined (no rule flag drawn, no filing with the label, a side with one value) is dropped, and when more than 10% of them are, the interval is reported as n/a: the draws left are the ones that happened to contain the rare rows, so their spread would understate how unsure the number is.

**Known weak spots.** Earnings releases are scheduled, so their moves are partly expected; the `surprise` question and a by-event-type breakdown address this. The breakdown lists every event type with 5+ filings but only gives its rank correlation from 20 filings up; below that it swings too much between samples to say anything about one kind of news. Each rank correlation comes with a bootstrap interval, and with several event types those intervals are family-wise: each is drawn at 1 - 0.10 / k for the k event types that have one, so the chance that any of them clears 0 when Jev has no skill on any stays near 10%, rather than better than even across eight plain 90% intervals. With one event type that is the plain 90% interval; the report records k and the level used. Jev may have seen some backfill-period news in training, so the live forward period is the cleaner test and is reported separately: a filing counts as forward when it was scored before its event day's close (1:00 pm on early-close days), before the move it is judged on could be known, and as backfill otherwise. A reroute keeps the original `scored_at`, so it doesn't move a filing between the two. `tape evaluate` always says how many forward filings there are and, from 20 of them, repeats the gap ratio, the Spearman (each with its 90% interval and a permutation p-value) and the top-10 hit rate against its base rate (with its within-day p-value) over just those. The forward gap and Spearman intervals resample whole event days rather than single filings: filings on one day share its market (a CPI print or a sector selloff moves them together), and the forward period covers few days, so a filing-level bootstrap would treat a few days' shocks as many independent draws and give intervals that clear 1x or 0 too easily. Each resample draws as many days as there are, with replacement, and takes every forward filing of each (a filing without a day is its own cluster); the report records how many days that is, and the intervals are n/a below 10. The full-sample intervals do the same. The forward gap uses the full sample's cap, so the two gaps are on one scale. The forward p-values shuffle scores among the forward filings only, so adding or reordering backfill doesn't move them; a small forward period is where a 1.4x gap is most often chance, and the p-value says how often. Each also gets a within-day p-value that shuffles scores only among forward filings on the same event day: the forward period covers few days, so a handful of heavy market days can carry most of its large moves, and a scorer that only rates those days higher passes the whole-sample shuffle but not this one. It is undefined while no forward day has two filings. The forward block also repeats the comparison with the item-code rule at the same alert volume, over the forward filings alone: k is the rule's forward flag count, and both lifts (and the p-values for Jev's) are undefined when the rule flags none of them. If Jev's edge over the rule on the full sample came from outcomes it saw in training, this is where it would vanish. Its Jev-minus-rule interval resamples whole forward days too, recounting the rule's flags and Jev's top k over the days each draw picks, since a rule flag and a top-k pick on the same day ride the same market; it is n/a below 10 days like the other two. The full-sample Jev-minus-rule interval still resamples single filings. It repeats the direction table too: each label's signed mean (clipped at the full sample's cap), its hit rate and the share of forward filings that moved that way, with family-wise intervals whose k is the number of forward differences reported. The direction label is the output most exposed to memorized outcomes, since for a backfilled filing Jev may simply know whether the stock rose, so this is the hit rate a live brief's tone should be judged by. The dashboard shows them as their own row of tiles, with the rule comparison and the forward direction table under them.

## Stack and layout

Python 3.12+, `typesafe_sdk` for Jev, httpx and feedparser for EDGAR, SQLite, pandas for the evaluation.

```
tape/
  config.py      # settings from environment
  db.py          # SQLite schema and helpers
  edgar.py       # EDGAR feed, filing documents, ticker map (throttled)
  clean.py       # HTML to text, trim to budget
  score.py       # Jev questions and call
  route.py       # thresholds -> now / digest / log
  pipeline.py    # one ingest -> score -> route pass
  evaluate.py    # prices, abnormal returns, metrics, baselines
  dashboard.py   # static HTML page
  notify.py      # Telegram digest fallback
  cli.py         # `tape` command
skills/
  tape-brief.md  # instructions the Agent37 agent follows to write a brief
deploy/
  agent37.md     # workspace setup and schedules
tests/
```

**Running cost.** Agent37 Basic at $3.99/month covers Telegram ([pricing](https://agent37.com/personal)). Jev scoring is cents per day. Agent credits are only spent on the handful of filings that get a brief.

## Build order

1. Ingest and store one day of 8-Ks.
2. Score them with Jev and eyeball the top and bottom 20.
3. Backfill 3 months, pull prices, run the evaluation against both baselines.
4. Tune thresholds from the results.
5. Deploy to Agent37: schedule, brief skill, Telegram.
6. Run live for 2 to 4 weeks and report the forward-period results on the dashboard.

## Open questions

- Can Agent37 scheduled jobs run Python directly, and how does a script wake the agent? Its developer API is not documented publicly in detail.
- Jev's maximum input size per request (sets how much of each filing we send).
- Price data source: yfinance is free but unofficial; a free-tier API is the fallback.
