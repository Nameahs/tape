# Tape

Companies file hundreds of SEC 8-Ks every day. Almost all of them are noise. A handful move the stock.

Tape reads every one, asks [Jev](https://www.builder.io/blog/what-is-jev) five quick questions about it, and lets an always-on [Agent37](https://agent37.com) agent spend its time only on the filings that matter. You get a three-line brief on Telegram for those, and nothing for the rest.

The question Tape is built to answer: **do the filings Jev calls material actually move their stocks more the next day?** The evaluator measures that against two baselines (random, and a hand-written item-code rule).

## How it works

```
EDGAR feed -> clean text -> Jev (materiality, event, direction, surprise, boilerplate)
           -> router (now / digest / log) -> Agent37 agent writes the brief -> Telegram
```

See [architecture.md](architecture.md) for the full design and [deploy/agent37.md](deploy/agent37.md) to run it on Agent37.

## Quick start

```bash
pip install -e ".[dev,prices]"
export TYPESAFE_API_KEY=...                      # from the TypeSafe console
export TAPE_USER_AGENT="Tape Jane Doe jane@yourfirm.com"  # the SEC requires a real contact

tape init                # create the SQLite store
tape run                 # one pass: ingest new 8-Ks, score, route
tape pending             # filings from the last 24h waiting for a brief (the agent adds --claim)
tape brief ACC --text .. # save a brief the agent wrote (refused if one is saved; --replace corrects it)
tape digest [--send]     # material filings no digest has reported yet (optionally to Telegram)
tape digest --json       # the same filings as JSON, for the agent to send itself
tape digest --mark ACC.. # mark the filings the agent sent as reported
tape stats [--days 7]    # filings, scores, routes and Jev spend per day, when the last pass started, plus EDGAR blocks, feed gaps, missing daily indexes, filings cut off at the download deadline or the size cap and routed filings no digest has reported
tape retry               # filings Tape gave up scoring or fetching; --score/--fetch clear them for the next pass
tape retry --truncated   # fetch again filings cut off at the download deadline (last 7 days; --days N)
tape backfill --days 90  # score past filings for the evaluation (calendar days; weekends skipped)
tape evaluate            # prices (last 30 days; --days N), abnormal returns, metrics
tape reroute [--dry-run] # re-apply tuned thresholds without re-scoring; prints what moved
tape dashboard           # writes out/dashboard.html
```

Only `init`, `run` and `backfill` create the store. The other commands exit with status 2 if
`TAPE_DB_PATH` doesn't point at one, since an empty store would look just like a quiet day.

`run` and `backfill` hold a lock (`tape.db.lock`, next to the store, or next to its target if
`TAPE_DB_PATH` is a symlink) for the whole pass, so a scheduled `tape run` that starts while a long
backfill is going doesn't fetch and score the same filings a second time. It prints one line and exits 0 instead; a `tape backfill` that finds the
lock held exits 1. `tape reroute` takes the same lock, since it rewrites routes a pass is also writing,
and exits 1 without changing anything if a pass holds it; `reroute --dry-run` writes nothing and
doesn't need it. The other commands only read the store, or write a single brief, and never wait.

`tape digest --send`, and a bare `tape digest --mark` that marks what it prints, hold a separate lock
(`tape.db.digest.lock`) from reading the unreported filings until they are marked, so a manual send
during a scheduled one can't deliver the same filings twice. It never waits on a pass. A digest that
finds it held logs one line, prints and sends nothing, and exits 0; the other send covers those filings.

## Configuration

| Variable | Default | Purpose |
| --- | --- | --- |
| `TYPESAFE_API_KEY` | none | Jev API key |
| `TAPE_USER_AGENT` | placeholder | Contact string sent to the SEC, e.g. `Tape Jane Doe jane@yourfirm.com`; `run` and `backfill` refuse to start without an email in it, or with a placeholder address on a reserved domain such as `example.com` |
| `TAPE_DB_PATH` | `data/tape.db` | SQLite file; the cached SEC ticker map (refreshed daily) is kept in the same folder |
| `TAPE_JEV_MODEL` | `jev-latest` | Jev model name. Update `TAPE_JEV_PRICE_PER_M` when you change it if the new model is priced differently |
| `TAPE_JEV_PRICE_PER_M` | `0.042` | USD per million input tokens, used for each score's `cost_usd` (output tokens aren't billed). Must not be negative; `0` is accepted. The cost is stored when a filing is scored, so a change applies to filings scored afterwards and existing rows keep their figure; `tape stats` and the dashboard add up the stored costs |
| `TAPE_MAX_CHARS` | `12000` | Filing characters sent to Jev |
| `TAPE_JEV_MAX_RETRIES` | `4` | Retries per filing on Jev timeouts, rate limits and 5xx errors; `0` disables |
| `TAPE_JEV_RETRY_BUDGET_S` | `60` | Most seconds spent on one filing, retries included, before it waits for the next pass. A pass stops sending filings after 3 in a row fail this way, so an outage doesn't cost this much per filing |
| `TAPE_BRIEF_NOW`, `TAPE_DIGEST`, ... | see `tape/config.py` | Router thresholds. Materiality cutoffs must be 1 to 5, `TAPE_SURPRISE` and `TAPE_BOILERPLATE` 0 to 1. A `TAPE_DIGEST` or `TAPE_BRIEF_NOW_WITH_SURPRISE` at or above `TAPE_BRIEF_NOW`, or a `TAPE_SURPRISE` of 1, logs a warning, since that route or rule can never fire. So does a `TAPE_BOILERPLATE` of 0, which logs nearly every filing; 1 turns the boilerplate filter off |
| `TAPE_<THRESHOLD>__<EVENT>` | none | Per-event override, e.g. `TAPE_BRIEF_NOW__EARNINGS_GUIDANCE=4.5`; event labels are the keys of `EVENTS` in `tape/score.py` |
| `TELEGRAM_BOT_TOKEN` | none | Bot token from @BotFather. Only read by `tape digest --send`, which exits 1 without sending if it or `TELEGRAM_CHAT_ID` is missing; the token is masked in logged errors. See [deploy/agent37.md](deploy/agent37.md#3-telegram) for sending from a script versus letting the agent message you |
| `TELEGRAM_CHAT_ID` | none | Chat the digest is sent to (a negative id for a group). Only read by `tape digest --send`. If the group is upgraded to a supergroup, the send follows Telegram to the new id and logs a warning with the value to set here |

## Development

```bash
pytest -q
ruff check .
mypy
```
