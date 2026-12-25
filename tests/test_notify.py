import json

import httpx
import pytest
import respx

from tape import notify
from tape.config import ConfigError
from tape.notify import API, MAX_ATTEMPTS, RETRY_STATUSES, PartialSend, chunks, send_telegram


def test_chunks_respects_limit():
    text = "\n".join(["x" * 30] * 10)
    parts = chunks(text, limit=100)
    assert all(len(p) <= 100 for p in parts)
    assert "\n".join(parts) == text


def test_chunks_splits_overlong_line_without_losing_text():
    assert chunks("y" * 250, limit=100) == ["y" * 100, "y" * 100, "y" * 50]


def test_chunks_breaks_overlong_line_at_a_space():
    words = " ".join(f"word{i:04d}" for i in range(1100))  # ~9,900 characters on one line
    text = f"header\n{words}\nfooter"
    parts = chunks(text)
    assert len(parts) == 4  # header alone (the next piece fills a message), three pieces, footer on the last
    assert all(len(p) <= 4096 for p in parts)
    # Every word arrives intact and in order; only the spaces the line was broken on are gone.
    assert " ".join(parts).replace("\n", " ").split() == text.split()
    assert parts[0] == "header" and parts[-1].endswith("\nfooter")


def _utf16(s):
    return len(s.encode("utf-16-le")) // 2


def test_chunks_measures_utf16_units():
    # Each line is 30 code points but 60 UTF-16 units; Telegram counts the latter.
    line = "\U0001F4C8" * 30
    text = "\n".join([line] * 10)
    parts = chunks(text, limit=100)
    assert all(_utf16(p) <= 100 for p in parts)
    assert "\n".join(parts) == text
    assert len(parts) == 10  # two 60-unit lines plus a newline is 121, over the limit


def test_chunks_hard_cut_keeps_wide_characters_whole():
    # Odd limit with only wide characters: a cut by units would land inside a surrogate pair.
    line = "\U0001F680" * 12
    parts = chunks(line, limit=5)
    assert parts == ["\U0001F680" * 2] * 6
    assert all(_utf16(p) <= 5 for p in parts)


def test_chunks_emoji_heavy_digest_fits_telegram_limit():
    lines = [f"ACME {i:03d} \U0001F4C8 guidance raised \U0001F680\U0001F680 {'x' * 40}" for i in range(200)]
    lines.append("\U0001F4C9" * 3000)  # one overlong line with no spaces, 6,000 units
    text = "\n".join(lines)
    parts = chunks(text)
    assert all(_utf16(p) <= 4096 for p in parts)
    assert "".join(parts).replace("\n", "") == text.replace("\n", "")


def test_chunks_ascii_unchanged_at_exact_limit():
    assert chunks("a" * 4096) == ["a" * 4096]
    assert chunks("a" * 4097) == ["a" * 4096, "a"]


@respx.mock
def test_send_telegram():
    route = respx.post(API.format(token="T")).respond(200, json={"ok": True})
    n = send_telegram("hello\nworld", token="T", chat_id="42", client=httpx.Client())
    assert n == 1
    body = json.loads(route.calls[0].request.content)
    assert body == {"chat_id": "42", "text": "hello\nworld", "disable_web_page_preview": True}


@respx.mock
def test_send_telegram_strips_whitespace_from_env_credentials(monkeypatch):
    # A token read with $(cat token.txt) keeps its trailing newline.
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "123:ABC\n")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", " -10042 ")
    route = respx.post(API.format(token="123:ABC")).respond(200, json={"ok": True})
    send_telegram("hi", client=httpx.Client())
    assert json.loads(route.calls[0].request.content)["chat_id"] == "-10042"


def _recording_client(requests: list[httpx.Request]) -> httpx.Client:
    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request)
        return httpx.Response(404, json={"ok": False, "description": "Not Found"})

    return httpx.Client(transport=httpx.MockTransport(handle))


@pytest.mark.parametrize("missing", ["TELEGRAM_BOT_TOKEN", "TELEGRAM_CHAT_ID"])
@pytest.mark.parametrize("blank", [None, "", " \n"])
def test_send_telegram_refuses_a_missing_credential_before_any_request(monkeypatch, missing, blank):
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "T")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "42")
    if blank is None:
        monkeypatch.delenv(missing)
    else:
        monkeypatch.setenv(missing, blank)
    requests = []
    client = _recording_client(requests)
    with pytest.raises(ConfigError, match=f"^{missing} is not set$"):
        send_telegram("hi", client=client)
    assert requests == []


@pytest.mark.parametrize("arg", ["token", "chat_id"])
def test_send_telegram_refuses_a_blank_credential_passed_in(monkeypatch, arg):
    # A whitespace-only argument isn't replaced by the environment: it's truthy, so it is what was asked for.
    monkeypatch.setenv("TELEGRAM_BOT_TOKEN", "T")
    monkeypatch.setenv("TELEGRAM_CHAT_ID", "42")
    requests = []
    with pytest.raises(ConfigError, match="is not set"):
        send_telegram("hi", client=_recording_client(requests), **{arg: "  "})
    assert requests == []


@pytest.fixture
def sleeps(monkeypatch):
    waited: list[float] = []
    monkeypatch.setattr(notify.time, "sleep", waited.append)
    return waited


def _rate_limited(retry_after=3):
    return httpx.Response(429, json={"ok": False, "parameters": {"retry_after": retry_after}})


@respx.mock
def test_send_telegram_retries_429_and_sends_every_chunk(sleeps):
    ok = httpx.Response(200, json={"ok": True})
    route = respx.post(API.format(token="T")).mock(side_effect=[ok, _rate_limited(3), ok])
    text = "\n".join(["a" * 3000, "b" * 3000])
    n = send_telegram(text, token="T", chat_id="42", client=httpx.Client())
    assert n == 2
    assert route.call_count == 3
    assert sleeps == [notify.CHUNK_GAP, 3.0]
    texts = [json.loads(c.request.content)["text"] for c in route.calls]
    assert texts == ["a" * 3000, "b" * 3000, "b" * 3000]


@respx.mock
def test_send_telegram_waits_out_retry_after_at_the_cap(sleeps):
    ok = httpx.Response(200, json={"ok": True})
    respx.post(API.format(token="T")).mock(side_effect=[_rate_limited(notify.MAX_RETRY_AFTER), ok])
    send_telegram("hi", token="T", chat_id="42", client=httpx.Client())
    assert sleeps == [notify.MAX_RETRY_AFTER]


@respx.mock
def test_send_telegram_gives_up_at_once_when_retry_after_exceeds_the_cap(sleeps):
    # A retry inside Telegram's penalty window only gets another 429, so don't sleep into it.
    route = respx.post(API.format(token="T")).mock(return_value=_rate_limited(55))
    with pytest.raises(httpx.HTTPStatusError) as e:
        send_telegram("hi", token="T", chat_id="42", client=httpx.Client())
    assert route.call_count == 1
    assert sleeps == []
    assert "rate limited for 55s" in str(e.value)


@respx.mock
def test_send_telegram_long_rate_limit_mid_digest_is_a_partial_send(sleeps):
    token = "123456:SECRET"
    ok = httpx.Response(200, json={"ok": True})
    long_wait = httpx.Response(429, json={"ok": False, "description": "Too Many Requests: retry after 42",
                                          "parameters": {"retry_after": 42}})
    respx.post(API.format(token=token)).mock(side_effect=[ok, long_wait])
    with pytest.raises(PartialSend) as e:
        send_telegram("\n".join(["a" * 3000, "b" * 3000]), token=token, chat_id="42", client=httpx.Client())
    assert (e.value.sent, e.value.total) == (1, 2)
    assert str(e.value).endswith("Too Many Requests: retry after 42; rate limited for 42s")
    assert 42.0 not in sleeps


@respx.mock
def test_send_telegram_spaces_out_the_chunks_of_a_digest(sleeps):
    route = respx.post(API.format(token="T")).respond(200, json={"ok": True})
    text = "\n".join(["a" * 3000, "b" * 3000, "c" * 3000])
    assert send_telegram(text, token="T", chat_id="42", client=httpx.Client()) == 3
    assert route.call_count == 3
    assert sleeps == [notify.CHUNK_GAP, notify.CHUNK_GAP]


@respx.mock
def test_send_telegram_single_message_does_not_wait(sleeps):
    respx.post(API.format(token="T")).respond(200, json={"ok": True})
    send_telegram("hi", token="T", chat_id="42", client=httpx.Client())
    assert sleeps == []


@respx.mock
def test_send_telegram_backs_off_without_retry_after(sleeps):
    ok = httpx.Response(200, json={"ok": True})
    respx.post(API.format(token="T")).mock(side_effect=[httpx.Response(429, text="slow down"), ok])
    send_telegram("hi", token="T", chat_id="42", client=httpx.Client())
    assert sleeps == [1.0]


@pytest.mark.parametrize("value", [b"NaN", b"Infinity", b"-Infinity"])
@respx.mock
def test_send_telegram_backs_off_on_non_finite_retry_after(sleeps, value):
    # httpx's json() accepts these literals; time.sleep(nan) would raise ValueError.
    ok = httpx.Response(200, json={"ok": True})
    body = b'{"ok": false, "parameters": {"retry_after": ' + value + b"}}"
    respx.post(API.format(token="T")).mock(side_effect=[httpx.Response(429, content=body), ok])
    send_telegram("hi", token="T", chat_id="42", client=httpx.Client())
    assert sleeps == [1.0]


@respx.mock
def test_send_telegram_raises_after_retry_limit(sleeps):
    route = respx.post(API.format(token="T")).mock(return_value=_rate_limited(1))
    with pytest.raises(httpx.HTTPStatusError):
        send_telegram("hi", token="T", chat_id="42", client=httpx.Client())
    assert route.call_count == MAX_ATTEMPTS
    assert len(sleeps) == MAX_ATTEMPTS - 1


@respx.mock
def test_send_telegram_does_not_retry_other_errors(sleeps):
    route = respx.post(API.format(token="T")).respond(400, json={"ok": False})
    with pytest.raises(httpx.HTTPStatusError):
        send_telegram("hi", token="T", chat_id="42", client=httpx.Client())
    assert route.call_count == 1
    assert sleeps == []


@pytest.mark.parametrize("status", sorted(RETRY_STATUSES))
@respx.mock
def test_send_telegram_retries_server_errors(sleeps, status):
    ok = httpx.Response(200, json={"ok": True})
    route = respx.post(API.format(token="T")).mock(side_effect=[httpx.Response(status), ok])
    assert send_telegram("hi", token="T", chat_id="42", client=httpx.Client()) == 1
    assert route.call_count == 2
    assert sleeps == [1.0]


@respx.mock
def test_send_telegram_retries_transport_errors_mid_digest(sleeps):
    ok = httpx.Response(200, json={"ok": True})
    route = respx.post(API.format(token="T")).mock(
        side_effect=[ok, httpx.ReadTimeout("slow"), httpx.ConnectError("reset"), ok]
    )
    text = "\n".join(["a" * 3000, "b" * 3000])
    assert send_telegram(text, token="T", chat_id="42", client=httpx.Client()) == 2
    assert route.call_count == 4
    assert sleeps == [notify.CHUNK_GAP, 1.0, 2.0]


@respx.mock
def test_send_telegram_raises_server_error_after_retry_limit(sleeps):
    route = respx.post(API.format(token="T")).respond(502)
    with pytest.raises(httpx.HTTPStatusError):
        send_telegram("hi", token="T", chat_id="42", client=httpx.Client())
    assert route.call_count == MAX_ATTEMPTS
    assert sleeps == [1.0, 2.0, 4.0]


@respx.mock
def test_send_telegram_raises_transport_error_after_retry_limit(sleeps):
    route = respx.post(API.format(token="T")).mock(side_effect=httpx.ConnectError("down"))
    with pytest.raises(httpx.ConnectError):
        send_telegram("hi", token="T", chat_id="42", client=httpx.Client())
    assert route.call_count == MAX_ATTEMPTS
    assert len(sleeps) == MAX_ATTEMPTS - 1


class _TrackingClient(httpx.Client):
    instances: list["_TrackingClient"] = []

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        _TrackingClient.instances.append(self)


@respx.mock
def test_send_telegram_closes_the_client_it_creates(monkeypatch):
    _TrackingClient.instances.clear()
    monkeypatch.setattr(notify.httpx, "Client", _TrackingClient)
    respx.post(API.format(token="T")).respond(401)
    with pytest.raises(httpx.HTTPStatusError):
        send_telegram("hi", token="T", chat_id="42")
    assert len(_TrackingClient.instances) == 1
    assert _TrackingClient.instances[0].is_closed


@respx.mock
def test_send_telegram_leaves_a_passed_client_open():
    respx.post(API.format(token="T")).respond(200, json={"ok": True})
    client = httpx.Client()
    send_telegram("hi", token="T", chat_id="42", client=client)
    assert not client.is_closed
    client.close()


@respx.mock
def test_send_telegram_keeps_the_token_out_of_status_errors():
    token = "123456:SECRET"
    respx.post(API.format(token=token)).respond(401, json={"ok": False})
    with pytest.raises(httpx.HTTPStatusError) as e:
        send_telegram("hello", token=token, chat_id="42", client=httpx.Client())
    assert token not in str(e.value)
    assert "401" in str(e.value)
    assert "bot***/sendMessage" in str(e.value)


@respx.mock
def test_send_telegram_keeps_the_token_out_of_transport_errors(monkeypatch):
    monkeypatch.setattr(notify.time, "sleep", lambda s: None)
    token = "123456:SECRET"
    respx.post(API.format(token=token)).mock(side_effect=httpx.ConnectError(f"failed for {API.format(token=token)}"))
    with pytest.raises(httpx.ConnectError) as e:
        send_telegram("hello", token=token, chat_id="42", client=httpx.Client())
    assert token not in str(e.value)


@respx.mock
def test_send_telegram_error_includes_telegram_description(sleeps):
    token = "123456:SECRET"
    respx.post(API.format(token=token)).respond(
        400, json={"ok": False, "error_code": 400, "description": "Bad Request: chat not found"})
    with pytest.raises(httpx.HTTPStatusError) as e:
        send_telegram("hello", token=token, chat_id="42", client=httpx.Client())
    assert "400" in str(e.value)
    assert str(e.value).endswith(": Bad Request: chat not found")
    assert token not in str(e.value)
    assert e.value.response.status_code == 400


@respx.mock
def test_send_telegram_includes_description_after_last_rate_limit(sleeps):
    token = "123456:SECRET"
    respx.post(API.format(token=token)).respond(
        429, json={"ok": False, "description": "Too Many Requests: retry after 5",
                   "parameters": {"retry_after": 5}})
    with pytest.raises(httpx.HTTPStatusError) as e:
        send_telegram("hi", token=token, chat_id="42", client=httpx.Client())
    assert "Too Many Requests: retry after 5" in str(e.value)


@respx.mock
@pytest.mark.parametrize("body", [
    {"content": b"<html>Forbidden</html>", "headers": {"content-type": "text/html"}},
    {"json": ["not", "an", "object"]},
    {"json": {"ok": False, "description": 403}},
    {"json": {"ok": False, "description": "  "}},
])
def test_send_telegram_error_without_usable_description(sleeps, body):
    token = "123456:SECRET"
    respx.post(API.format(token=token)).respond(403, **body)
    with pytest.raises(httpx.HTTPStatusError) as e:
        send_telegram("hello", token=token, chat_id="42", client=httpx.Client())
    message = str(e.value)
    # httpx's own message, unchanged: it ends with the MDN link for the status.
    assert message.endswith("/Status/403")
    assert token not in message


@respx.mock
def test_send_telegram_reports_a_partial_send(sleeps):
    token = "123456:SECRET"
    ok = httpx.Response(200, json={"ok": True})
    refused = httpx.Response(400, json={"ok": False, "description": "Bad Request: message is too long"})
    respx.post(API.format(token=token)).mock(side_effect=[ok, refused])
    with pytest.raises(PartialSend) as e:
        send_telegram("\n".join(["a" * 3000, "b" * 3000]), token=token, chat_id="42", client=httpx.Client())
    assert (e.value.sent, e.value.total) == (1, 2)
    assert e.value.delivered == ("a" * 3000,)
    assert isinstance(e.value.__cause__, httpx.HTTPStatusError)
    assert str(e.value).startswith("1 of 2 messages sent: ")
    assert "message is too long" in str(e.value)
    assert token not in str(e.value)


@respx.mock
def test_send_telegram_partial_send_carries_every_delivered_message(sleeps):
    ok = httpx.Response(200, json={"ok": True})
    respx.post(API.format(token="T")).mock(side_effect=[ok, ok, httpx.Response(500, json={"ok": False})] +
                                           [httpx.Response(500, json={"ok": False})] * (MAX_ATTEMPTS - 1))
    text = "\n".join(["a" * 3000, "b" * 3000, "c" * 3000])
    with pytest.raises(PartialSend) as e:
        send_telegram(text, token="T", chat_id="42", client=httpx.Client())
    assert (e.value.sent, e.value.total) == (2, 3)
    assert e.value.delivered == ("a" * 3000, "b" * 3000)


@respx.mock
def test_send_telegram_first_message_failure_is_not_partial(sleeps):
    respx.post(API.format(token="T")).respond(400, json={"ok": False})
    with pytest.raises(httpx.HTTPStatusError) as e:
        send_telegram("\n".join(["a" * 3000, "b" * 3000]), token="T", chat_id="42", client=httpx.Client())
    assert not isinstance(e.value, PartialSend)


def _migrated(new_id=-1001234567890):
    return httpx.Response(400, json={
        "ok": False, "error_code": 400,
        "description": "Bad Request: group chat was upgraded to a supergroup chat",
        "parameters": {"migrate_to_chat_id": new_id},
    })


def _chat_ids(route):
    return [json.loads(call.request.content)["chat_id"] for call in route.calls]


@respx.mock
def test_send_telegram_follows_a_supergroup_migration_for_the_whole_digest(sleeps, caplog):
    ok = httpx.Response(200, json={"ok": True})
    route = respx.post(API.format(token="T")).mock(side_effect=[_migrated(), ok, ok])
    text = "\n".join(["a" * 3000, "b" * 3000])
    with caplog.at_level("WARNING", logger="tape.notify"):
        assert send_telegram(text, token="T", chat_id="-42", client=httpx.Client()) == 2
    assert _chat_ids(route) == ["-42", "-1001234567890", "-1001234567890"]
    assert "TELEGRAM_CHAT_ID=-1001234567890" in caplog.text
    assert sleeps == [notify.CHUNK_GAP]  # the retry to the new id goes out at once


@respx.mock
def test_send_telegram_migration_retry_failing_raises_its_own_error_without_looping(sleeps):
    gone = httpx.Response(400, json={"ok": False, "description": "Bad Request: chat not found"})
    route = respx.post(API.format(token="T")).mock(side_effect=[_migrated(), gone, _migrated(-1009)])
    with pytest.raises(httpx.HTTPStatusError, match="chat not found"):
        send_telegram("hi", token="T", chat_id="-42", client=httpx.Client())
    assert route.call_count == 2


@respx.mock
def test_send_telegram_migration_mid_digest_counts_earlier_chunks_as_sent(sleeps):
    ok = httpx.Response(200, json={"ok": True})
    route = respx.post(API.format(token="T")).mock(side_effect=[ok, _migrated(), ok])
    text = "\n".join(["a" * 3000, "b" * 3000])
    assert send_telegram(text, token="T", chat_id="-42", client=httpx.Client()) == 2
    assert _chat_ids(route) == ["-42", "-42", "-1001234567890"]


@pytest.mark.parametrize("new_id", [True, "-100123", None, -42])
@respx.mock
def test_send_telegram_ignores_a_malformed_or_same_migrate_id(sleeps, new_id):
    route = respx.post(API.format(token="T")).mock(return_value=_migrated(new_id))
    with pytest.raises(httpx.HTTPStatusError, match="upgraded to a supergroup"):
        send_telegram("hi", token="T", chat_id="-42", client=httpx.Client())
    assert route.call_count == 1
