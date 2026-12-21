# Deploying Tape on Agent37

Tape runs inside one Agent37 workspace. Python does the fetching and scoring; the hosted agent
only wakes up to write briefs. These steps assume the Basic plan or higher (needed for Telegram).

## 1. Workspace

In the workspace web terminal:

```bash
git clone https://github.com/Nameahs/tape.git && cd tape
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[prices]"
tape init
```

Add these as workspace secrets or to `~/.profile`:

| Variable | Value |
| --- | --- |
| `TYPESAFE_API_KEY` | from the TypeSafe console |
| `TAPE_USER_AGENT` | `Tape <your email>` (the SEC requires a contact) |
| `TAPE_DB_PATH` | `/workspace/tape/data/tape.db` (keep it on persistent storage) |

Smoke test: `tape run -v` should print a summary with `scored=` greater than zero during market hours.

## 2. Brief skill

Copy `skills/tape-brief.md` into the agent's skills folder so it can be invoked by name.

## 3. Telegram

Connect Telegram in the workspace's messaging settings so the agent can message you directly.
If you would rather send the digest from a script, create a bot with @BotFather, set
`TELEGRAM_BOT_TOKEN` and `TELEGRAM_CHAT_ID`, and use `tape digest --send`.

Either way, each digest lists the routed filings no earlier digest has reported, so a filing that
was only routed after the evening digest (a morning backfill, a Friday evening pass, a Jev outage)
goes out in the next one. `--send` marks them reported once Telegram accepts the digest, and leaves
them for the next run if it fails. The agent path prints the filings with `tape digest --json`, sends
them at most 15 to a message (Telegram rejects one over 4096 characters), and after each message marks
exactly its filings with `tape digest --mark ACC [ACC ...]`. A send that fails partway leaves only the
unsent filings for the next digest, as `--send` does, and a filing routed while the agent was sending
stays for the next digest too.
`--json` also claims what it lists for ten minutes, so a second turn reading the digest before the
first one marks it (a retried job, or a manual "send the digest") gets only the filings routed since,
and `--send` skips them too. Either way the filings left out for a live claim are counted on a
`note:` line on stderr, and a `--send` with nothing else to report sends nothing rather than "nothing
material today" next to the other turn's digest. A turn that dies before `--mark` only delays its filings: the claim
expires and the next digest lists them again. If a script `--send` is mid-delivery, `--json` exits 1
with "try again in a minute" on stderr rather than print an empty list that looks like a quiet day.
Filings accepted more than five days ago are left out (`--hours` changes that), so a reroute or a
long backfill doesn't flood the digest.

Briefs work the same way. The skill reads `tape pending --claim --limit 5`, which claims what it lists
for ten minutes, so two overlapping turns (a retried job, or a manual "check Tape" during a scheduled run)
don't both send the same filing. `--limit` matches the skill's 5-brief cap: filings past it are left
unclaimed for the next turn and counted on a `note:` line, instead of being held by a turn that won't
brief them. A busy hour therefore spreads its briefs over consecutive runs, 5 at a time and most material
first, and each run that leaves some out ends with "N more coming in the next run." Those filings still
appear in the evening digest, marked `[briefed]`. A plain `tape pending` claims nothing, so looking at the queue by
hand never holds a filing back. A turn that dies before `tape brief` only delays its filings until the
claim expires; `tape stats` counts claimed filings that never got a brief saved, which usually means
the agent sends briefs but its `tape brief` call is failing.

## 4. Schedules (all times ET)

| Schedule | Task given to the agent |
| --- | --- |
| 6:30 am, Mon to Fri | Run `tape retry --truncated; tape backfill --days 4` (no briefs) |
| Every 5 min, 7:00 am to 8:00 pm, Mon to Fri | "Use the tape-brief skill." |
| 6:00 pm, Mon to Fri | "Use the tape-brief skill, including the evening digest." |
| 9:00 pm, Mon to Fri | Run `tape evaluate && tape dashboard` (no briefs) |

If Yahoo is down, `tape evaluate` prints `prices unavailable; no outcomes added`, reports on the
outcomes it already has and exits 0, so the dashboard still refreshes and the next night catches up.
Exit status 2 means a setup problem, such as the `prices` extra not being installed.

A line starting `no market close for` names a trading day the price download has no SPY close for,
with the filings waiting on it. A partial download clears by itself on a later night. If the line
keeps coming back and NYSE was in fact closed that day (a national day of mourning, a weather
closure), add the date to `NYSE_UNSCHEDULED_CLOSURES` in `tape/holidays.py`; otherwise those filings
drop out of the evaluation once they are older than 30 days.

A line starting `Yahoo had no prices for` lists tickers the download returned nothing for, usually
preferreds, warrants, units or delisted names that Yahoo doesn't carry. It is expected on a normal
night and needs no action: those filings are counted as not priced in the report and stop being
retried after 30 days.

Most 5-minute runs find nothing pending and end after two commands, so they cost almost no
agent credit. Jev scoring costs cents per day.

The 6:30 am backfill is the safety net for the feed, which only holds the latest 100 entries. Filings
that scroll off between passes (overnight, or during an outage) are still in EDGAR's daily index, and
this picks them up. When nothing was missed it costs one request per day read and no Jev calls. Four
days reaches the previous Friday across a Monday holiday. A daily index is dated by filing date, so an
8-K accepted after 5:30 pm appears in the next business day's index and is picked up a day later.
A pass that thinks it missed something ends its summary with `gap`, and `tape stats` counts them.
EDGAR is closed on federal holidays, which aren't the market's: it is closed on Columbus Day and Veterans
Day and open on Good Friday. It also closes when an executive order gives federal offices the day off
(a Christmas Eve, a national day of mourning); those past days are in `FEDERAL_UNSCHEDULED_CLOSURES` in
`tape/holidays.py`, and a new one belongs there, and in `NYSE_UNSCHEDULED_CLOSURES` if the market closed
too. A backfill that finds no daily index for any other weekday logs a warning
naming the date, ends its summary with `missing_days=N` and is counted in `tape stats` too. So does an
index EDGAR still fails to serve (5xx, timeout) after retries: the backfill moves on to the next day, and
only stops, with exit status 75, after 3 failed indexes in a row. The next morning's window retries the
day, and once a day has aged out of it, rerun with a wider `--days`.

A filing Jev rejected, or one EDGAR kept failing to serve, is given up on after three attempts and
`tape stats` counts it. `tape retry` lists them with the last error. Once the cause is fixed (a key, a
parsing bug, a filing EDGAR has since repaired), `tape retry --score` or `--fetch` clears them, optionally
just one with `--accession ACC`, and the next pass tries them again. An `--accession` that isn't given up
(a typo, or a filing already retried) exits 1 with an error on stderr, whether listing or clearing. A fetch is retried only when the feed
or a backfill sees the filing again, so for an older one follow with `tape backfill --days N`.

`tape retry` also lists filings from the last 7 days (`--days N` for more) whose text came from a document
EDGAR was still sending at the download deadline, so their score may have missed the end of it. With
`--accession ACC` the window doesn't apply: a named filing is listed or re-fetched however old it is.
`tape retry --truncated` fetches those again right away (under the pipeline lock, so it exits 1 if a pass is
running). One that now arrives in full replaces the stored text and is scored again by the next pass, unless
its text is the same as what was stored (the cut came after the part that is scored): then only the cut flag is
cleared, and its score and route stand. One cut off again, or that fails, is left as it was. Filings a brief or digest has already reported are not listed or
re-fetched, since their score decided what was sent, and a document cut at the size cap comes out the same on
every fetch, so it isn't either.

The 6:30 am job runs `tape retry --truncated` first, while EDGAR is quiet, so the filings cut off at the
download deadline (mostly on busy afternoons, which are also the heaviest earnings days) are fetched again
before anyone has to remember to. The `;` is deliberate: unlike `tape evaluate && tape dashboard`, the backfill
runs whatever the retry's status. Status 1 means a pass was still running and nothing was re-fetched, and 75
means EDGAR blocked it; both are only worth a line in the job log, and the backfill reports a block itself.
On most mornings the retry prints just `no deadline-cut filings in the last 7 days` and makes no request.
A filing that comes back whole is scored again by the backfill that follows, before the first brief run
at 7:00 am.

### Exit status of `tape run` and `tape backfill`

| Status | Meaning |
| --- | --- |
| 0 | Pass finished. `blocked` at the end of the summary means EDGAR blocked part of it; the rest was scored. `outage` means EDGAR failed to serve some filings (timeouts, 5xx, or a page that isn't a filing index); they stay queued for a later pass and the rest was scored. `gap` means filings may have scrolled off the feed before this pass. `missing_days=N` means a backfill found no daily index, or failed to read it, for N weekdays. |
| 2 | Bad configuration or command line. One line on stderr starting `error:` (or argparse's usage message) says what to fix; rerunning won't help until it's fixed. |
| 75 | EDGAR blocked the host or could not be reached. One line on stderr says which; try again later (a block usually lifts in about 10 minutes). A `tape run` whose feed failed has still scored the filings it had stored. The run is still recorded in `tape stats`. |
| other | A real failure. Rerun with `-v` for the traceback. |

`tape run` and `tape backfill` create the store if it's missing. Every other command exits with status
2 and `error: no Tape store at ...` instead, so a wrong `TAPE_DB_PATH` or working directory can't pass
for a quiet day. If you see that line, fix the variable; `tape init` is only for a genuinely new store.

Every command, `tape run` included, also exits with status 2 and `error: the Tape store at ... has schema
version N, newer than this Tape knows` if a newer Tape has already migrated the store. That usually means
a deploy was rolled back after the new version ran: the store can't be migrated backwards, so deploy the
newer Tape again (or restore the store from before it ran).

## 5. Backfill (once)

```bash
tape backfill --days 90 -v
tape evaluate --days 95    # the backfill's 90 calendar days, plus the 4 days a daily index can lag
tape dashboard
```

If the backfill exits with status 75, EDGAR blocked or dropped it partway. A summary ending in `outage`
with status 0 means a few filings were skipped without stopping it. Either way, wait about 10 minutes
and run the same command again: filings already stored are not fetched or scored twice.

Then read `out/eval.json` and tune thresholds with the `TAPE_*` variables. Preview a change with
`tape reroute --dry-run`, which prints how many filings each route would gain or lose (`digest -> now: 12`)
without writing anything, then apply it to stored scores with `tape reroute` instead of re-scoring.

## Open item

Agent37's developer API isn't documented publicly in detail. This plan uses only what the product
page lists (scheduled jobs, web terminal, messaging). Confirm scheduled tasks can run shell
commands before relying on the 5-minute cadence; see the issue tracking this.
