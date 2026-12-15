"""Settings, read from the environment so the same code runs locally and on Agent37."""

from __future__ import annotations

import logging
import math
import os
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, replace
from numbers import Real
from pathlib import Path

log = logging.getLogger(__name__)


class ConfigError(ValueError):
    """A setting is missing or invalid. The fix is in the environment, not the code."""


def _float(name: str, default: float, *, minimum: float | None = None, positive: bool = False) -> float:
    """A numeric setting. minimum is inclusive; positive rejects zero and below."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    value = _parse_float(name, raw)
    if positive and value <= 0:
        raise ConfigError(f"{name}: must be positive, got {value:g}")
    if minimum is not None and value < minimum:
        raise ConfigError(f"{name}: must be at least {minimum:g}, got {value:g}")
    return value


def _str(name: str, default: str) -> str:
    """A text setting, stripped. Set-but-blank counts as unset, as it does for the numeric ones.

    Env templates often declare a variable with an empty value; taken as-is, TAPE_DB_PATH= would point
    the store at the working directory and TAPE_JEV_MODEL= would fail every filing at Jev.
    """
    raw = os.environ.get(name, "").strip()
    return raw or default


def _int(name: str, default: int, minimum: int) -> int:
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        value = int(raw)
    except ValueError:
        raise ConfigError(f"{name}: expected a whole number, got {raw!r}") from None
    if value < minimum:
        raise ConfigError(f"{name}: must be at least {minimum}, got {value}")
    return value


def _parse_float(name: str, raw: str) -> float:
    """Parse a number from the environment, naming the variable if it isn't one.

    float() also accepts "nan" and "inf". Every comparison with NaN is false, so a NaN cutoff would
    quietly route every filing to the log; refuse both.
    """
    try:
        value = float(raw)
    except ValueError:
        raise ConfigError(f"{name}: expected a number, got {raw!r}") from None
    if not math.isfinite(value):
        raise ConfigError(f"{name}: expected a finite number, got {raw!r}")
    return value


# The cutoffs Jev's scores can actually reach: materiality runs 1 to 5, the others are probabilities. A value
# outside its scale is a typo, and it fails silently: it looks like a run of quiet days or briefs every filing.
_CUTOFF_RANGES = {
    "brief_now": (1.0, 5.0),
    "brief_now_with_surprise": (1.0, 5.0),
    "digest": (1.0, 5.0),
    "surprise": (0.0, 1.0),
    "boilerplate": (0.0, 1.0),
}


def _check_cutoff(setting: str, cutoff: str, value: float) -> None:
    # from_env() parses every cutoff to a float; one built in code can be anything, and comparing a string
    # with the range raises a TypeError that doesn't say which setting it was. A bool is an int to Python,
    # but True as a cutoff is a mistake, not 1.
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ConfigError(f"{setting}: expected a number, got {value!r}")
    low, high = _CUTOFF_RANGES[cutoff]
    if not low <= value <= high:
        raise ConfigError(f"{setting}: must be between {low:g} and {high:g}, got {value:g}")


@dataclass(frozen=True)
class Thresholds:
    """Router cutoffs on the 1 to 5 materiality scale."""

    brief_now: float = 4.0
    brief_now_with_surprise: float = 3.0
    surprise: float = 0.7
    digest: float = 2.75
    boilerplate: float = 0.8
    # Per-event overrides, e.g. {"earnings_guidance": {"brief_now": 4.5}}. Scheduled, frequent
    # events such as earnings releases can need a stricter bar than the global one.
    overrides: Mapping[str, Mapping[str, float]] = field(default_factory=dict)

    def __post_init__(self) -> None:
        names = _cutoff_names()
        if self.overrides:
            # from_env() only builds overrides for known events; this catches Thresholds built in code, where
            # a misspelled label would never match what for_event() is asked for and the override would
            # silently not apply.
            from tape.score import EVENTS

            for event in self.overrides:
                if event not in EVENTS:
                    raise ConfigError(f"unknown event {event!r} in threshold overrides; "
                                      f"expected one of {', '.join(EVENTS)}")
        for event, values in self.overrides.items():
            unknown = set(values) - names
            if unknown:
                raise ConfigError(f"unknown threshold(s) for {event}: {', '.join(sorted(unknown))}")
            for cutoff, value in values.items():
                _check_cutoff(f"TAPE_{cutoff.upper()}__{event.upper()}", cutoff, value)
        for cutoff in names:
            _check_cutoff(f"TAPE_{cutoff.upper()}", cutoff, getattr(self, cutoff))

    def for_event(self, event: str | None) -> Thresholds:
        """The cutoffs that apply to one event label, with its overrides folded in."""
        values = self.overrides.get(event or "")
        if not values:
            return self
        return replace(self, overrides={}, **values)

    @classmethod
    def from_env(cls) -> Thresholds:
        t = cls(
            brief_now=_float("TAPE_BRIEF_NOW", cls.brief_now),
            brief_now_with_surprise=_float("TAPE_BRIEF_NOW_WITH_SURPRISE", cls.brief_now_with_surprise),
            surprise=_float("TAPE_SURPRISE", cls.surprise),
            digest=_float("TAPE_DIGEST", cls.digest),
            boilerplate=_float("TAPE_BOILERPLATE", cls.boilerplate),
            overrides=_event_overrides(os.environ),
        )
        for problem in t.unreachable():
            log.warning("%s", problem)
        return t

    def unreachable(self) -> list[str]:
        """Describe each routing rule these cutoffs leave dead, globally and per event.

        route() checks brief_now first, so a digest bar at or above it empties the digest band, and a
        surprise bar at or above it means the surprise rule never decides anything, as does a surprise
        cutoff of 1, since route() needs a surprise strictly above it. A boilerplate cutoff of 0 logs nearly
        everything. All are legal (a digest bar at
        brief-now is how you turn the digest off), but done by accident they look like a run of quiet days,
        so the caller warns rather than refuses. An event is only reported when its own overrides cause
        the problem; one the global cutoffs already cause is reported once.
        """
        problems = _unreachable(self, "", set())
        for event, values in sorted(self.overrides.items()):
            problems += _unreachable(self.for_event(event), event, set(values))
        return problems


def _unreachable(t: Thresholds, event: str, overridden: set[str]) -> list[str]:
    def var(cutoff: str) -> str:
        name = f"TAPE_{cutoff.upper()}"
        return f"{name}__{event.upper()}" if cutoff in overridden else name

    where = f" for {event}" if event else ""
    out = []
    for cutoff, lost in (("digest", "no filing will be routed to the digest"),
                         ("brief_now_with_surprise", "the surprise rule can never brief a filing")):
        if event and not {cutoff, "brief_now"} & overridden:
            continue
        value = getattr(t, cutoff)
        if value >= t.brief_now:
            out.append(f"{var(cutoff)} ({value:g}) is at or above {var('brief_now')} ({t.brief_now:g}): "
                       f"{lost}{where}")
    # route() needs surprise strictly above the cutoff, and surprise is a probability, so a cutoff of 1
    # (the top of its accepted range) can never be beaten.
    if (not event or "surprise" in overridden) and t.surprise >= 1.0:
        out.append(f"{var('surprise')} ({t.surprise:g}) is at or above 1, the highest surprise Jev returns: "
                   f"the surprise rule can never brief a filing{where}")
    # route() logs anything with boilerplate strictly above the cutoff, so 0 logs nearly every filing. It reads
    # like "filter off", which is 1.
    if (not event or "boilerplate" in overridden) and t.boilerplate <= 0.0:
        out.append(f"{var('boilerplate')} ({t.boilerplate:g}) logs every filing with any boilerplate score, "
                   f"which is nearly all of them{where}; set it to 1 to turn the boilerplate filter off")
    return out


def _cutoff_names() -> set[str]:
    return {f.name for f in fields(Thresholds) if f.name != "overrides"}


def _event_overrides(env: Mapping[str, str]) -> dict[str, dict[str, float]]:
    """Read TAPE_<CUTOFF>__<EVENT> variables, e.g. TAPE_BRIEF_NOW__EARNINGS_GUIDANCE=4.5."""
    from tape.score import EVENTS

    names = _cutoff_names()
    out: dict[str, dict[str, float]] = {}
    for key, raw in env.items():
        if not key.startswith("TAPE_") or "__" not in key or not raw.strip():
            continue
        cutoff, _, event = key.removeprefix("TAPE_").lower().partition("__")
        if cutoff not in names:
            # Only a known event marks this as a misspelled override; anything else isn't ours to judge.
            if event in EVENTS:
                raise ConfigError(f"{key}: unknown threshold {cutoff!r}; expected one of {', '.join(sorted(names))}")
            continue
        if event not in EVENTS:
            raise ConfigError(f"{key}: unknown event {event!r}; expected one of {', '.join(EVENTS)}")
        out.setdefault(event, {})[cutoff] = _parse_float(key, raw.strip())
    return out


def require_contact(user_agent: str) -> str:
    """Return the EDGAR user agent, or fail if it doesn't declare a contact address.

    The SEC's fair-access policy wants automated clients to send a name and an email. EDGAR answers
    anything else with 403 "Undeclared Automated Tool", which otherwise surfaces as a generic HTTP
    error on every request and looks like an outage. Requiring one token shaped like
    local@host.tld is enough to catch the unset placeholder and obvious typos without trying to
    validate email syntax.
    """
    # Judge the address itself, not the whole string: with a plain rpartition the name before the
    # address satisfied the "something before the @" check, so "Tape @example.com" got through.
    address = next((token.strip("<>()[],;") for token in reversed(user_agent.split()) if "@" in token), "")
    local, _, domain = address.rpartition("@")
    host, _, tld = domain.rpartition(".")
    if not local or not host or not tld:
        raise ConfigError(
            f"TAPE_USER_AGENT must include a contact email for the SEC, e.g. "
            f"'Tape Jane Doe <your email>'; got {user_agent!r}"
        )
    if _is_reserved_domain(domain):
        # A pasted doc example passes the shape check, but then the SEC has no one to warn before
        # throttling or blocking the tool, which is the reason the header is required at all.
        raise ConfigError(
            f"TAPE_USER_AGENT uses the placeholder address {address!r}; replace it with a real email "
            f"the SEC can reach you at"
        )
    return user_agent.strip()


# RFC 2606 / RFC 6761: names reserved for documentation and testing, which never route mail.
_RESERVED_DOMAINS = ("example.com", "example.net", "example.org")
_RESERVED_TLDS = ("example", "test", "invalid", "localhost")


def _is_reserved_domain(domain: str) -> bool:
    domain = domain.lower()
    if domain.rpartition(".")[2] in _RESERVED_TLDS:
        return True
    return any(domain == d or domain.endswith("." + d) for d in _RESERVED_DOMAINS)


@dataclass(frozen=True)
class Settings:
    db_path: Path = Path("data/tape.db")
    # The SEC asks automated clients to identify themselves with a contact address.
    user_agent: str = "Tape research bot (set TAPE_USER_AGENT)"
    jev_model: str = "jev-latest"
    # Characters of filing text sent to Jev. About 4 characters per token.
    max_chars: int = 12_000
    # USD per million input tokens. Output tokens are free.
    jev_input_price_per_m: float = 0.042
    # Retries per filing for transient Jev errors, and the total seconds spent on one filing.
    jev_max_retries: int = 4
    jev_retry_budget_s: float = 60.0
    thresholds: Thresholds = field(default_factory=Thresholds)

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            # Workspace secrets don't go through a shell, so a "~" would otherwise reach us literally
            # and the first pass would create a fresh store in a folder named "~".
            db_path=Path(_str("TAPE_DB_PATH", str(cls.db_path))).expanduser(),
            user_agent=_str("TAPE_USER_AGENT", cls.user_agent),
            jev_model=_str("TAPE_JEV_MODEL", cls.jev_model),
            max_chars=_int("TAPE_MAX_CHARS", cls.max_chars, minimum=1),
            jev_input_price_per_m=_float("TAPE_JEV_PRICE_PER_M", cls.jev_input_price_per_m, minimum=0),
            jev_max_retries=_int("TAPE_JEV_MAX_RETRIES", cls.jev_max_retries, minimum=0),
            jev_retry_budget_s=_float("TAPE_JEV_RETRY_BUDGET_S", cls.jev_retry_budget_s, positive=True),
            thresholds=Thresholds.from_env(),
        )

    def __post_init__(self) -> None:
        # from_env() already checks these against the variable; this catches Settings built in code.
        # max_chars below 1 scores every filing on no text (a negative one slices off the end instead of
        # capping), and a negative retry count would go straight into the SDK's retry policy.
        if self.max_chars < 1:
            raise ConfigError(f"max_chars (TAPE_MAX_CHARS) must be at least 1, got {self.max_chars}")
        if self.jev_max_retries < 0:
            raise ConfigError(
                f"jev_max_retries (TAPE_JEV_MAX_RETRIES) must be at least 0, got {self.jev_max_retries}"
            )
        # Every comparison with NaN is false, so the range checks below would let NaN through. A NaN price
        # stores every cost as NULL (unknown), and a NaN or infinite budget never cuts off a stuck filing.
        for name, variable in (("jev_retry_budget_s", "TAPE_JEV_RETRY_BUDGET_S"),
                               ("jev_input_price_per_m", "TAPE_JEV_PRICE_PER_M")):
            value = getattr(self, name)
            if not math.isfinite(value):
                raise ConfigError(f"{name} ({variable}) must be a finite number, got {value!r}")
        if self.jev_retry_budget_s <= 0:
            raise ConfigError(
                f"jev_retry_budget_s (TAPE_JEV_RETRY_BUDGET_S) must be positive, got {self.jev_retry_budget_s:g}"
            )
        if self.jev_input_price_per_m < 0:
            raise ConfigError(
                f"jev_input_price_per_m (TAPE_JEV_PRICE_PER_M) must not be negative, "
                f"got {self.jev_input_price_per_m:g}"
            )
