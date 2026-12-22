"""Ask Jev five questions about each filing in a single request."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Iterable, Iterator
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
from itertools import islice
from typing import Any, Protocol

from typesafe_sdk import Choice, Noul, RetryPolicy, Score, TypeSafeAPIConnectionError, TypeSafeAPIError

from tape.config import ConfigError
from tape.db import ScoreRow

log = logging.getLogger(__name__)

MATERIALITY_LEVELS = [
    "Routine: administrative or procedural, no bearing on value (bylaw edits, vote tallies, auditor letters).",
    "Minor: small, expected business update unlikely to change any valuation.",
    "Moderate: real news investors would note, but within the range of expectations.",
    "Significant: likely to change some investors' view of value (a large deal, guidance change, "
    "senior executive exit).",
    "Market-moving: a major surprise likely to move the stock sharply (sudden CEO exit, guidance withdrawn, "
    "transformative M&A, going-concern or default).",
]

EVENTS = {
    "leadership_change": "Executive or director appointments, departures or compensation changes.",
    "earnings_guidance": "Quarterly results, preliminary results, or changes to guidance.",
    "mna": "Acquisitions, mergers, divestitures or other changes of control.",
    "financing_debt": "Debt or equity offerings, credit agreements, defaults, buybacks or dividends.",
    "legal_regulatory": "Litigation, investigations, regulatory actions or approvals.",
    "restructuring": "Layoffs, impairments, bankruptcy, restructuring or delisting.",
    "routine_governance": "Shareholder votes, bylaw or charter changes, auditor changes, other procedure.",
    "other": "Anything else.",
}

DIRECTIONS = {
    "good": "Good news for shareholders.",
    "bad": "Bad news for shareholders.",
    "mixed": "Both good and bad elements, or unclear.",
    "neutral": "No meaningful effect on shareholders.",
}

QUESTIONS = {
    "materiality": Score(
        instructions="How likely is this SEC 8-K filing to change how investors value the company?",
        criteria=MATERIALITY_LEVELS,
    ),
    "event": Choice(instructions="What kind of event does this filing report?", criteria=EVENTS),
    "direction": Choice(instructions="Is this news good, bad, mixed or neutral for shareholders?",
                        criteria=DIRECTIONS),
    "surprise": Noul(
        instructions="Does this filing reveal something investors likely did not expect?",
        criteria={
            "true": "Unscheduled or unexpected news, such as a sudden departure or a guidance cut.",
            "false": "Scheduled or expected news, such as a regular earnings release or routine vote.",
        },
    ),
    "boilerplate": Noul(instructions="Is this filing mostly procedural or legal boilerplate?"),
}


class SystemOneClient(Protocol):
    def system_one(self, state: Any, questions: Any, *, model: str | None = None) -> Any: ...


def state_for(row: Any) -> dict[str, Any]:
    return {
        "company": row["company"],
        "form": row["form"],
        "items": [i for i in (row["items"] or "").split(",") if i],
        "text": row["clean_text"],
    }


def _raw_json(resp: Any) -> str:
    dump = getattr(resp, "model_dump_json", None)
    return dump() if callable(dump) else json.dumps(resp, default=str)


def _probability(value: Any) -> float | None:
    """value as a float if it is a finite number in 0..1, else None. A bool is not a number here, though float()
    would take True as 1.0."""
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if 0.0 <= number <= 1.0 else None  # also false for NaN


def _confidence(answer: Any) -> float | None:
    """Jev's confidence in one answer, or None if it gave none or an impossible one.

    Side data, unlike the answer itself: a bad value is dropped with a warning rather than failing the filing.
    """
    value = getattr(answer, "confidence", None)
    if value is None:
        return None
    number = _probability(value)
    if number is None:
        log.warning("Ignoring confidence %r outside 0..1", value)
        return None
    return round(number, 4)


def _level_probs(answer: Any) -> str | None:
    """Materiality level probabilities as a JSON list ordered by level (index 0 is level 1).

    The typed SDK keys them by int, the wire format by string; accept either. The list always has one entry per
    level, so a sparse answer that leaves a level out can't shift the later levels down: missing levels are 0.0
    and keys outside Jev's 0..4 range are dropped. If any level's probability isn't a number in 0..1 the whole
    list is dropped: json.dumps would write NaN or Infinity as tokens most JSON readers reject.
    """
    probs = getattr(answer, "probabilities", None)
    if not probs:
        return None
    levels = [0.0] * len(MATERIALITY_LEVELS)
    unexpected = []
    for key, p in probs.items():
        try:
            index = int(key)
        except (TypeError, ValueError):
            index = -1
        if 0 <= index < len(levels):
            number = _probability(p)
            if number is None:
                log.warning("Ignoring materiality probabilities: level %s has %r, outside 0..1", key, p)
                return None
            levels[index] = round(number, 4)
        else:
            unexpected.append(key)
    if unexpected:
        log.warning("Ignoring materiality probabilities for unknown levels %s", sorted(map(str, unexpected)))
    return json.dumps(levels)


def _token_count(usage: Any) -> int | None:
    """Jev's input token count, or None if it reported none or an impossible one.

    A negative or fractional count would be priced into a negative or nonsense cost and summed into the spend
    totals, so it is treated like a missing usage block: unknown cost, with a warning. JSON may carry a whole
    number as 812.0, so integral floats are accepted.
    """
    value = getattr(usage, "input_tokens", None)
    if value is None:
        return None
    if isinstance(value, int) and not isinstance(value, bool) and value >= 0:
        return value
    if isinstance(value, float) and value.is_integer() and value >= 0:  # is_integer() is false for NaN and inf
        return int(value)
    log.warning("Ignoring input_tokens %r: not a non-negative whole number", value)
    return None


class InvalidAnswerError(ValueError):
    """Jev left a question unanswered, or answered it with a value outside its scale or choices.

    The SDK checks types, not ranges, so a materiality of 9 or an event label we never offered would
    otherwise be stored and routed like any other score. It isn't an outage: the filing counts an attempt.
    """


def _answer(answers: Any, name: str, attr: str) -> Any:
    """The answer to one question, or InvalidAnswerError naming it if Jev left it out or answered with null.

    Without this a partial response fails the filing with a bare KeyError or a float(None) TypeError, which
    is what `tape retry` would show and reads like a bug in Tape rather than an incomplete answer.
    """
    answer = answers.get(name) if answers is not None else None
    if answer is None or getattr(answer, attr, None) is None:
        raise InvalidAnswerError(f"Jev gave no answer for {name}")
    return answer


def _in_range(name: str, value: Any, low: float, high: float) -> float:
    # float(True) is 1.0, so a boolean would otherwise be stored as a real score.
    if isinstance(value, bool):
        raise InvalidAnswerError(f"Jev's {name} answer {value!r} is not a number")
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise InvalidAnswerError(f"Jev's {name} answer {value!r} is not a number") from None
    if not low <= number <= high:  # also false for NaN
        raise InvalidAnswerError(f"Jev's {name} answer {number!r} is outside {low:g}..{high:g}")
    return number


def _one_of(name: str, value: Any, choices: dict[str, str]) -> str:
    # Checked first: a list or dict can't be looked up in choices and would raise TypeError instead.
    if not isinstance(value, str) or value not in choices:
        raise InvalidAnswerError(f"Jev's {name} answer {value!r} is not one of {', '.join(choices)}")
    return value


def score_one(client: SystemOneClient, row: Any, model: str, price_per_m: float) -> ScoreRow:
    started = time.perf_counter()
    resp = client.system_one(state_for(row), QUESTIONS, model=model)
    latency_ms = (time.perf_counter() - started) * 1000
    a = {
        name: _answer(resp.answers, name, attr)
        for name, attr in (
            ("materiality", "score"),
            ("event", "choice"),
            ("direction", "choice"),
            ("surprise", "noul"),
            ("boilerplate", "noul"),
        )
    }
    input_tokens = _token_count(resp.usage)
    # Jev's expected score runs 0..4 for five levels; store it as 1..5.
    materiality = _in_range("materiality", a["materiality"].score, 0.0, len(MATERIALITY_LEVELS) - 1.0)
    return ScoreRow(
        accession_no=row["accession_no"],
        model=resp.model,
        materiality=round(materiality + 1.0, 4),
        event=_one_of("event", a["event"].choice, EVENTS),
        direction=_one_of("direction", a["direction"].choice, DIRECTIONS),
        surprise=_in_range("surprise", a["surprise"].noul, 0.0, 1.0),
        boilerplate=_in_range("boilerplate", a["boilerplate"].noul, 0.0, 1.0),
        raw_json=_raw_json(resp),
        input_tokens=input_tokens,
        # No usable count means we don't know what the call cost; NULL keeps it out of totals instead of reading
        # as free.
        cost_usd=None if input_tokens is None else input_tokens * price_per_m / 1_000_000,
        latency_ms=round(latency_ms, 1),
        materiality_confidence=_confidence(a["materiality"]),
        event_confidence=_confidence(a["event"]),
        direction_confidence=_confidence(a["direction"]),
        materiality_probs=_level_probs(a["materiality"]),
    )


# How many filings in a row can fail with an outage error before a batch stops sending more. Enough that one
# slow filing or a brief blip doesn't end the batch, since the unsent filings only wait for the next pass.
OUTAGE_STOP_AFTER = 3


def score_many(
    client: SystemOneClient, rows: Iterable[Any], model: str, price_per_m: float, workers: int = 8,
    on_failure: Callable[[Any, Exception], None] | None = None,
    on_stop: Callable[[int], None] | None = None,
) -> Iterator[ScoreRow]:
    """Score in parallel, yielding each result as soon as it finishes.

    Callers store results as they arrive, so an interrupted batch keeps what it already paid for. A filing
    is only handed to a worker once one is free, so what happens next can still decide whether it goes out.
    A failed filing is left unscored so the next pass retries it, and logged unless is_outage() says the
    failure isn't about the filing: an outage would otherwise print one traceback per filing, so reporting
    those is up to the caller. `on_failure(row, exc)`, if given, is called for each failure from the
    caller's thread (not a worker), so it can write to the caller's SQLite connection.

    After OUTAGE_STOP_AFTER outage failures in a row nothing more is sent: each further filing would spend its
    whole retry budget learning the same thing. Calls in flight finish as usual, and any other answer from Jev
    picks the batch back up. If filings are left unsent when those finish, `on_stop(count)` is called with
    how many, from the caller's thread.
    """

    def safe(row: Any) -> ScoreRow | Exception:
        try:
            return score_one(client, row, model, price_per_m)
        except Exception as e:
            if not is_outage(e):
                log.exception("scoring failed for %s", row["accession_no"])
            return e

    queue = iter(rows)
    pending: dict[Future[ScoreRow | Exception], Any] = {}
    pool = ThreadPoolExecutor(max_workers=workers)
    outages_in_a_row = 0

    def top_up() -> None:
        if outages_in_a_row >= OUTAGE_STOP_AFTER:
            return
        for row in islice(queue, workers - len(pending)):
            pending[pool.submit(safe, row)] = row

    try:
        top_up()
        while pending:
            done, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in done:
                row = pending.pop(future)
                result = future.result()
                outages_in_a_row = outages_in_a_row + 1 if isinstance(result, Exception) and is_outage(result) else 0
                top_up()  # first: the worker shouldn't sit idle while the caller stores this result
                if isinstance(result, Exception):
                    if on_failure is not None:
                        on_failure(row, result)
                    continue
                yield result
        unsent = sum(1 for _ in queue)
        if unsent and on_stop is not None:
            on_stop(unsent)
    finally:
        # If the caller stops early (Ctrl-C, job timeout, an exception while storing), the filings not
        # yet sent stay unsent rather than being waited for and paid for.
        # Calls already in flight finish in the background; their results are discarded.
        pool.shutdown(wait=False)


# Status codes worth another attempt: request timeout, rate limit, and server-side failures.
RETRY_STATUSES = frozenset({408, 429, 500, 502, 503, 504})

# Statuses that say nothing about the filing, beyond the 5xx range: a timeout, a rate limit, or a bad key.
OUTAGE_STATUSES = frozenset({401, 403, 408, 429})


def is_outage(exc: Exception) -> bool:
    """Whether a scoring failure is about Jev or our account rather than the filing that happened to hit it.

    These clear up on their own or once the key is fixed, so they must not count towards giving up on a
    filing. Anything else, including a response we can't read, may repeat for this filing forever.
    """
    if isinstance(exc, TypeSafeAPIConnectionError):
        return True
    return isinstance(exc, TypeSafeAPIError) and (exc.status in OUTAGE_STATUSES or exc.status >= 500)


def retry_policy(max_retries: int = 4, budget_s: float = 60.0) -> RetryPolicy:
    """How hard to retry one filing before leaving it for the next pass.

    The SDK default (2 retries, 5s max backoff, 30s budget) gives up quickly, and a pass scores
    many filings in parallel, so a rate-limit burst would otherwise drop a whole batch. Back off
    longer and honour Retry-After, but cap the total so one stuck filing can't stall the pass.
    Other 4xx errors (bad request, auth) are not transient and fail on the first attempt.
    """
    return RetryPolicy(
        max_retries=max_retries,
        backoff_initial=1.0,
        backoff_max=20.0,
        http_statuses=set(RETRY_STATUSES),
        timeout=budget_s,
    )


def default_client(retry: RetryPolicy | None = None) -> SystemOneClient:
    from typesafe_sdk import TypeSafeClient, TypeSafeError

    # Reads TYPESAFE_API_KEY from the environment.
    try:
        return TypeSafeClient(retry=retry or retry_policy())
    except TypeSafeError as e:
        raise ConfigError(str(e)) from e
