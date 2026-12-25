"""Telegram delivery for the digest when it is sent from a script instead of the Agent37 agent."""

from __future__ import annotations

import logging
import math
import os
import time

import httpx

from tape.config import ConfigError

log = logging.getLogger(__name__)
API = "https://api.telegram.org/bot{token}/sendMessage"
LIMIT = 4096  # Telegram's max message length, in UTF-16 code units
MAX_ATTEMPTS = 4  # per chunk, so one rate limit doesn't cut a digest off halfway
# The longest 429 wait worth sleeping through. Telegram asks for more after a burst to a flood-limited chat;
# a retry inside that window only earns another 429, so the send gives up at once instead.
MAX_RETRY_AFTER = 30.0
# Server-side failures worth another try. Telegram returns these during incidents and they usually clear
# within seconds; other 4xx (bad token, unknown chat) will fail the same way every time.
RETRY_STATUSES = frozenset({500, 502, 503, 504})
# Pause between the messages of one digest. Telegram allows about one message per second to a chat, and
# back-to-back chunks are what set off its 429s in the first place.
CHUNK_GAP = 1.0


class PartialSend(httpx.HTTPError):
    """A later message of a multi-message digest failed after earlier ones were delivered.

    `sent` of `total` messages went out, and `delivered` holds their text, so a caller can tell which
    lines of the digest reached the chat; the original error is the `__cause__`.
    """

    def __init__(self, message: str, sent: int, total: int, delivered: tuple[str, ...] = ()) -> None:
        super().__init__(message)
        self.sent = sent
        self.total = total
        self.delivered = delivered


def _units(s: str) -> int:
    """Length as Telegram counts it: UTF-16 code units, so a character outside the BMP (most emoji) is 2."""
    return len(s) + sum(1 for ch in s if ord(ch) > 0xFFFF)


def _fit(s: str, limit: int) -> int:
    """How many leading characters of `s` fit in `limit` UTF-16 units, never splitting a surrogate pair.
    At least 1, so a lone wide character can't stall a caller with a limit of 1.
    """
    n = 0
    for i, ch in enumerate(s):
        n += 2 if ord(ch) > 0xFFFF else 1
        if n > limit:
            return max(i, 1)
    return len(s)


def _pieces(line: str, limit: int) -> list[str]:
    """Break one line into pieces of at most `limit` UTF-16 units, at the last space before the limit where
    there is one. The space a piece ends on is dropped; nothing else is lost.
    """
    out = []
    while _units(line) > limit:
        k = _fit(line, limit)
        cut = line.rfind(" ", 0, k + 1)
        if cut <= 0:
            out.append(line[:k])
            line = line[k:]
        else:
            out.append(line[:cut])
            line = line[cut + 1:]
    out.append(line)
    return out


def chunks(text: str, limit: int = LIMIT) -> list[str]:
    """Split on line breaks so no message exceeds Telegram's limit, measured in UTF-16 units as Telegram
    does. A line longer than the limit is spread over consecutive messages rather than cut short.
    """
    out, cur, used = [], "", 0
    for line in (p for raw in text.splitlines() for p in _pieces(raw, limit)):
        n = _units(line)
        if cur and used + 1 + n > limit:
            out.append(cur)
            cur, used = line, n
        elif cur:
            cur, used = f"{cur}\n{line}", used + 1 + n
        else:
            cur, used = line, n
    if cur:
        out.append(cur)
    return out


def send_telegram(text: str, token: str | None = None, chat_id: str | None = None,
                  client: httpx.Client | None = None) -> int:
    token = _credential(token, "TELEGRAM_BOT_TOKEN")
    chat_id = _credential(chat_id, "TELEGRAM_CHAT_ID")
    owned = client is None
    http = httpx.Client(timeout=15.0) if client is None else client
    try:
        parts = chunks(text)
        sent = 0
        for part in parts:
            if sent:
                time.sleep(CHUNK_GAP)
            try:
                # A migration found on one chunk holds for the rest: the old id is dead for good.
                chat_id = _deliver(http, API.format(token=token), chat_id, part)
            except httpx.HTTPError as e:
                # httpx puts the request URL in the message, and the token is part of that URL. Callers log
                # this, and the job log is kept on the workspace.
                e.args = tuple(a.replace(token, "***") if isinstance(a, str) else a for a in e.args)
                if sent:
                    # The chat already has the first messages; a plain error would read as nothing sent.
                    raise PartialSend(f"{sent} of {len(parts)} messages sent: {e}", sent, len(parts),
                                      tuple(parts[:sent])) from e
                raise
            sent += 1
        return sent
    finally:
        if owned:
            http.close()


def _deliver(client: httpx.Client, url: str, chat_id: str, text: str) -> str:
    """Send one message and return the chat id it went to.

    When a group is upgraded to a supergroup its old id stops working, and Telegram answers with a 400
    that names the new one. The message is sent again, once, to that id; if that fails too, the error
    from the retry is raised. Without this the digest fails every run until TELEGRAM_CHAT_ID is edited.
    """
    payload = {"chat_id": chat_id, "text": text, "disable_web_page_preview": True}
    try:
        _post(client, url, payload)
        return chat_id
    except httpx.HTTPStatusError as e:
        new_id = _migrated_to(e.response)
        if new_id is None or new_id == chat_id:
            raise
    log.warning("Telegram chat %s was upgraded to a supergroup; sending to %s instead. "
                "Set TELEGRAM_CHAT_ID=%s.", chat_id, new_id, new_id)
    _post(client, url, {**payload, "chat_id": new_id})
    return new_id


def _migrated_to(resp: httpx.Response) -> str | None:
    """The supergroup id from a "group chat was upgraded" 400 (parameters.migrate_to_chat_id), if any."""
    if resp.status_code != 400:
        return None
    try:
        new_id = resp.json()["parameters"]["migrate_to_chat_id"]
    except (ValueError, KeyError, TypeError):
        return None
    # bool is an int subclass; a true/false here is a malformed body, not chat id 1 or 0.
    if not isinstance(new_id, int) or isinstance(new_id, bool):
        return None
    return str(new_id)


def _credential(value: str | None, name: str) -> str:
    """The passed value, else the environment variable, stripped; ConfigError if nothing is left.

    Surrounding whitespace would end up in the URL path and the chat id, and Telegram answers that with
    a 404 or "chat not found" that looks like a revoked token or a wrong chat. A blank token is worse:
    the redaction of the request URL would replace "" and put "***" between every character of the error.
    """
    value = (value or os.environ.get(name, "")).strip()
    if not value:
        raise ConfigError(f"{name} is not set")
    return value


def _post(client: httpx.Client, url: str, payload: dict[str, object]) -> httpx.Response:
    """POST one message, waiting out Telegram's 429s, 5xx and transport errors before giving up.

    A retry after a timeout can, rarely, deliver a chunk twice. A repeated line in the digest is a
    better failure than a digest that stops halfway.
    """
    last = MAX_ATTEMPTS - 1
    for attempt in range(MAX_ATTEMPTS):
        try:
            resp = client.post(url, json=payload)
        except httpx.TransportError:
            if attempt == last:
                raise
            time.sleep(float(2**attempt))
            continue
        note = None
        if resp.status_code == 429:
            delay = _retry_after(resp, attempt)
            if delay > MAX_RETRY_AFTER:
                note = f"rate limited for {delay:g}s"
            elif attempt < last:
                time.sleep(delay)
                continue
        if resp.status_code in RETRY_STATUSES and attempt < last:
            time.sleep(float(2**attempt))
            continue
        try:
            resp.raise_for_status()
        except httpx.HTTPStatusError as e:
            # The status line alone makes a wrong chat id, a blocked bot and a revoked token look
            # the same; Telegram says which one in the body.
            details = [d for d in (_description(resp), note) if d]
            if details:
                e.args = (f"{e.args[0]}: {'; '.join(details)}", *e.args[1:])
            raise
        return resp
    raise AssertionError("unreachable")


def _description(resp: httpx.Response) -> str | None:
    """Telegram's explanation of a failed call ("Bad Request: chat not found"), if the body has one."""
    try:
        description = resp.json().get("description")
    except (ValueError, AttributeError):
        return None
    return description.strip() or None if isinstance(description, str) else None


def _retry_after(resp: httpx.Response, attempt: int) -> float:
    """Seconds Telegram asked us to wait, from the JSON body (parameters.retry_after); backoff without one.
    Not capped: the caller decides whether the wait is worth sleeping through.
    """
    try:
        delay = float(resp.json()["parameters"]["retry_after"])
    except (ValueError, KeyError, TypeError):
        delay = float(2**attempt)
    if not math.isfinite(delay):  # json() accepts NaN/Infinity, and time.sleep(nan) raises
        delay = float(2**attempt)
    return max(delay, 0.0)
