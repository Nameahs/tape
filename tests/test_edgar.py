import json
import os
import threading
import time
from datetime import date
from pathlib import Path

import feedparser
import httpx
import pytest
import respx

from tape.clean import html_to_text
from tape.config import Settings
from tape.edgar import (
    DEADLINE_ATTEMPTS,
    FEED_SIZE,
    FEED_URL,
    MAX_ATTEMPTS,
    TICKERS_STALE_RETRY_AFTER,
    TICKERS_URL,
    Edgar,
    EdgarBlockedError,
    EmptyFilingError,
    FilingRef,
    IndexPageError,
    NotAnIndexPageError,
    Throttle,
    decode_document,
    is_block_page,
    is_cut_off,
    is_outage,
    is_partial,
    parse_feed,
    parse_form_index,
    parse_index_page,
    parse_tickers,
)

FIX = Path(__file__).parent / "fixtures"
FOLDER = "https://www.sec.gov/Archives/edgar/data/1/000000000126000101"
INDEX = f"{FOLDER}/0000000001-26-000101-index.htm"


def test_parse_feed_skips_amendments():
    refs = parse_feed((FIX / "feed.atom").read_text())
    assert refs == [FilingRef("0000000001-26-000101", "0000000001", "Example Corp", "8-K", INDEX)]


_LINKLESS_ENTRY = (
    "<entry><title>8-K - Example Corp (0000000001) (Filer)</title>{link}"
    "<id>urn:tag:sec.gov,2008:accession-number=0000000001-26-000101</id></entry>"
)


@pytest.mark.parametrize(
    "link",
    [
        "",  # no link at all: feedparser falls back to the URN in <id>
        '<link rel="alternate" href="https://example.com/0000000001-26-000101-index.htm"/>',
        '<link rel="alternate" href="http://www.sec.gov/Archives/edgar/data/1/x-index.htm"/>',
        '<link rel="alternate" href="https://www.sec.gov.example.com/x-index.htm"/>',
    ],
)
def test_parse_feed_builds_the_index_url_when_the_link_is_unusable(link, caplog):
    xml = f'<feed xmlns="http://www.w3.org/2005/Atom">{_LINKLESS_ENTRY.format(link=link)}</feed>'
    [ref] = parse_feed(xml)
    assert ref.index_url == INDEX
    assert "no usable link" in caplog.text


def test_parse_feed_keeps_a_link_on_sec_gov(caplog):
    link = f'<link rel="alternate" href="{FOLDER}/other-index.htm"/>'
    xml = f'<feed xmlns="http://www.w3.org/2005/Atom">{_LINKLESS_ENTRY.format(link=link)}</feed>'
    [ref] = parse_feed(xml)
    assert ref.index_url == f"{FOLDER}/other-index.htm"
    assert "no usable link" not in caplog.text


def test_parse_form_index():
    refs = parse_form_index((FIX / "form.idx").read_text())
    assert [r.accession_no for r in refs] == ["0000000001-26-000101"]
    assert refs[0].index_url == INDEX
    assert refs[0].cik == "0000000001"


def test_parse_index_page():
    page = parse_index_page((FIX / "index.htm").read_text(), INDEX)
    assert page.accepted_at == "2026-10-13T16:31:02-04:00"
    assert page.items == ["5.02", "9.01"]
    assert page.main_url == f"{FOLDER}/exmp-20261013.htm"
    assert page.exhibit_url == f"{FOLDER}/ex991.htm"
    assert page.exhibit_type == "EX-99.1"


EX991_ROW = ('<tr><td>2</td><td>PRESS RELEASE</td><td><a href="/Archives/edgar/data/1/000000000126000101/ex991.htm">'
             "ex991.htm</a></td><td>EX-99.1</td><td>12000</td></tr>")


def _doc_row(name, doc_type):
    return (f'<tr><td>3</td><td>EXHIBIT</td><td><a href="/Archives/edgar/data/1/000000000126000101/{name}">'
            f"{name}</a></td><td>{doc_type}</td><td>9000</td></tr>")


def _index_with_exhibits(*rows):
    html = (FIX / "index.htm").read_text()
    assert EX991_ROW in html
    return html.replace(EX991_ROW, "".join(rows))


def test_parse_index_page_prefers_the_press_release_wherever_it_is_listed():
    html = _index_with_exhibits(_doc_row("ex992.htm", "EX-99.2"), EX991_ROW)
    page = parse_index_page(html, INDEX)
    assert (page.exhibit_type, page.exhibit_url) == ("EX-99.1", f"{FOLDER}/ex991.htm")


@pytest.mark.parametrize("doc_type", ["EX-99.2", "EX-99", "ex-99.3"])
def test_parse_index_page_falls_back_to_the_first_other_ex99(doc_type):
    html = _index_with_exhibits(_doc_row("deck.htm", doc_type), _doc_row("later.htm", "EX-99.4"))
    page = parse_index_page(html, INDEX)
    assert (page.exhibit_type, page.exhibit_url) == (doc_type.upper(), f"{FOLDER}/deck.htm")


def test_parse_index_page_accepts_a_padded_press_release_type():
    html = _index_with_exhibits(_doc_row("deck.htm", "EX-99.2"), _doc_row("pr.htm", "EX-99.01"))
    assert parse_index_page(html, INDEX).exhibit_type == "EX-99.01"


@pytest.mark.parametrize("link_cell", [
    "<td>ex991.htm</td>",
    '<td><a href="">ex991.htm</a></td>',
    "<td><a>ex991.htm</a></td>",
], ids=["no-link", "empty-href", "no-href"])
def test_parse_index_page_skips_a_document_row_without_a_link(link_cell):
    linkless = f"<tr><td>2</td><td>PRESS RELEASE</td>{link_cell}<td>EX-99.1</td><td>12000</td></tr>"
    page = parse_index_page(_index_with_exhibits(linkless, _doc_row("deck.htm", "EX-99.2")), INDEX)
    assert (page.exhibit_type, page.exhibit_url) == ("EX-99.2", f"{FOLDER}/deck.htm")
    assert page.main_url == f"{FOLDER}/exmp-20261013.htm"


def test_parse_index_page_without_an_exhibit():
    page = parse_index_page(_index_with_exhibits(), INDEX)
    assert (page.exhibit_type, page.exhibit_url) == (None, None)


MAINTENANCE_PAGE = "<html><body><h1>EDGAR is undergoing maintenance</h1><p>Please try again later.</p></body></html>"
ACCEPTED_LINE = '<div class="infoHead">Accepted</div><div class="info">2026-10-13 16:31:02</div>'


def _index_with_accepted(line):
    html = (FIX / "index.htm").read_text()
    assert ACCEPTED_LINE in html
    return html.replace(ACCEPTED_LINE, line)


@pytest.mark.parametrize("html", [MAINTENANCE_PAGE, "", (FIX / "index.htm").read_text()[:40]],
                         ids=["maintenance", "empty", "truncated"])
def test_parse_index_page_rejects_a_page_that_is_not_a_filing_index(html):
    with pytest.raises(NotAnIndexPageError, match="not a filing index page"):
        parse_index_page(html, INDEX)


@pytest.mark.parametrize(("line", "message"), [
    ("", "has no Accepted time"),
    ('<div class="infoHead">Accepted</div><div class="info">soon</div>', "unreadable Accepted time: 'soon'"),
], ids=["missing", "garbled"])
def test_parse_index_page_names_a_missing_or_unreadable_accepted_time(line, message):
    with pytest.raises(IndexPageError, match=message) as info:
        parse_index_page(_index_with_accepted(line), INDEX)
    assert not isinstance(info.value, NotAnIndexPageError)
    assert INDEX in str(info.value)


@pytest.mark.parametrize(("exc", "outage"), [
    (NotAnIndexPageError("x"), True),
    (IndexPageError("x"), False),
    (EmptyFilingError("x"), False),
    (httpx.ReadTimeout("slow"), True),
])
def test_is_outage_for_index_page_errors(exc, outage):
    assert is_outage(exc) is outage


def _mock_filing(router):
    router.get(INDEX).respond(200, text=(FIX / "index.htm").read_text())
    router.get(f"{FOLDER}/exmp-20261013.htm").respond(200, text=(FIX / "main_8k.htm").read_text())
    router.get(f"{FOLDER}/ex991.htm").respond(200, text=(FIX / "ex991.htm").read_text())
    router.get(TICKERS_URL).respond(200, text=(FIX / "company_tickers.json").read_text())


@respx.mock
def test_end_to_end_fetch_sends_user_agent():
    respx.get(FEED_URL).respond(200, text=(FIX / "feed.atom").read_text())
    _mock_filing(respx)
    edgar = Edgar("Tape test test@example.com", per_second=1000)
    [ref] = edgar.latest_8k().refs
    filing = edgar.fetch(ref, max_chars=5000)
    assert filing.ticker == "EXMP"  # first listing wins over the preferred share
    assert filing.items == ("5.02", "9.01")
    assert "interim Chief Executive Officer" in filing.clean_text
    assert not filing.truncated and not filing.cut_at_deadline
    assert all(c.request.headers["User-Agent"] == "Tape test test@example.com" for c in respx.calls)


@respx.mock
def test_fetch_labels_the_exhibit_it_used():
    respx.get(INDEX).respond(200, text=_index_with_exhibits(_doc_row("deck.htm", "EX-99.2")))
    respx.get(f"{FOLDER}/exmp-20261013.htm").respond(200, text=(FIX / "main_8k.htm").read_text())
    respx.get(f"{FOLDER}/deck.htm").respond(200, text="<html><body><p>Investor day slides.</p></body></html>")
    respx.get(TICKERS_URL).respond(200, text=(FIX / "company_tickers.json").read_text())
    ref = FilingRef("0000000001-26-000101", "0000000001", "Example Corp", "8-K", INDEX)
    text = Edgar("Tape test test@example.com", per_second=1000).fetch(ref, max_chars=100_000).clean_text
    assert "EXHIBIT 99.2\nInvestor day slides." in text
    assert "press release" not in text


def _index_without_items(items_block: str = ""):
    """The fixture index page with its Items block replaced by `items_block`."""
    html = (FIX / "index.htm").read_text()
    start = html.index('<div class="infoHead">Items</div>')
    end = html.index("</div>", html.index('<div class="info">', start)) + len("</div>")
    return html[:start] + items_block + html[end:]


@respx.mock
@pytest.mark.parametrize("items_block", ["", '<div class="infoHead">Items</div><div class="info"></div>'])
def test_fetch_reads_items_from_the_body_when_the_index_lists_none(items_block):
    _mock_filing(respx)
    respx.get(INDEX).respond(200, text=_index_without_items(items_block))
    ref = FilingRef("0000000001-26-000101", "0000000001", "Example Corp", "8-K", INDEX)
    filing = Edgar("ua", per_second=1000).fetch(ref, max_chars=5000)
    assert filing.items == ("5.02", "9.01")



@respx.mock
def test_fetch_reads_every_item_of_a_combined_body_heading():
    _mock_filing(respx)
    respx.get(INDEX).respond(200, text=_index_without_items())
    body = ("<html><body><p>Items 2.02 and 7.01 Results of Operations and Financial Condition; "
            "Regulation FD Disclosure</p><p>Revenue rose.</p><p>Item 9.01 Financial Statements and "
            "Exhibits</p></body></html>")
    respx.get(f"{FOLDER}/exmp-20261013.htm").respond(200, text=body)
    ref = FilingRef("0000000001-26-000101", "0000000001", "Example Corp", "8-K", INDEX)
    assert Edgar("ua", per_second=1000).fetch(ref, max_chars=5000).items == ("2.02", "7.01", "9.01")


@respx.mock
def test_fetch_converts_the_body_once_when_reading_its_items(monkeypatch):
    import tape.clean as clean_module
    import tape.edgar as edgar_module

    _mock_filing(respx)
    respx.get(INDEX).respond(200, text=_index_without_items())
    main_html = (FIX / "main_8k.htm").read_text()
    converted: list[str] = []

    def counting(html):
        converted.append(html)
        return html_to_text(html)

    for module in (clean_module, edgar_module):
        monkeypatch.setattr(module, "html_to_text", counting)
    ref = FilingRef("0000000001-26-000101", "0000000001", "Example Corp", "8-K", INDEX)
    filing = Edgar("ua", per_second=1000).fetch(ref, max_chars=5000)
    assert filing.items == ("5.02", "9.01")
    assert converted.count(main_html) == 1

@respx.mock
def test_fetch_ignores_items_the_exhibit_mentions():
    _mock_filing(respx)
    respx.get(INDEX).respond(200, text=_index_without_items())
    respx.get(f"{FOLDER}/exmp-20261013.htm").respond(200, text="<html><body><p>Board update.</p></body></html>")
    exhibit = "<html><body><p>Item 2.02 Results of Operations</p></body></html>"
    respx.get(f"{FOLDER}/ex991.htm").respond(200, text=exhibit)
    ref = FilingRef("0000000001-26-000101", "0000000001", "Example Corp", "8-K", INDEX)
    assert Edgar("ua", per_second=1000).fetch(ref, max_chars=5000).items == ()


def _index_without_documents():
    """The fixture index page with its document table emptied."""
    html = (FIX / "index.htm").read_text()
    start = html.index('<table class="tableFile"')
    end = html.index("</table>", start) + len("</table>")
    return html[:start] + html[end:]


@respx.mock
def test_fetch_rejects_a_filing_with_no_documents():
    respx.get(INDEX).respond(200, text=_index_without_documents())
    edgar = Edgar("ua", per_second=1000)
    ref = FilingRef("0000000001-26-000101", "0000000001", "Example Corp", "8-K", INDEX)
    with pytest.raises(EmptyFilingError, match="0000000001-26-000101"):
        edgar.fetch(ref, max_chars=5000)


@respx.mock
def test_fetch_rejects_a_main_document_with_no_text():
    _mock_filing(respx)
    respx.get(f"{FOLDER}/exmp-20261013.htm").respond(200, text="<html><body><img src='p1.jpg'></body></html>")
    respx.get(f"{FOLDER}/ex991.htm").respond(200, text="<html><body></body></html>")
    edgar = Edgar("ua", per_second=1000)
    ref = FilingRef("0000000001-26-000101", "0000000001", "Example Corp", "8-K", INDEX)
    with pytest.raises(EmptyFilingError):
        edgar.fetch(ref, max_chars=5000)


@respx.mock
def test_retries_on_429(monkeypatch):
    monkeypatch.setattr("tape.edgar.time.sleep", lambda s: None)
    route = respx.get(FEED_URL)
    route.side_effect = [httpx.Response(429), httpx.Response(200, text=(FIX / "feed.atom").read_text())]
    assert len(Edgar("ua", per_second=1000).latest_8k().refs) == 1


@respx.mock
def test_retries_transport_errors(monkeypatch):
    monkeypatch.setattr("tape.edgar.time.sleep", lambda s: None)
    route = respx.get(FEED_URL)
    route.side_effect = [
        httpx.ReadTimeout("slow"),
        httpx.ConnectError("reset"),
        httpx.Response(200, text=(FIX / "feed.atom").read_text()),
    ]
    assert len(Edgar("ua", per_second=1000).latest_8k().refs) == 1
    assert route.call_count == 3


@respx.mock
def test_transport_error_raised_after_last_attempt(monkeypatch):
    monkeypatch.setattr("tape.edgar.time.sleep", lambda s: None)
    route = respx.get(FEED_URL)
    route.side_effect = httpx.ConnectError("down")
    with pytest.raises(httpx.ConnectError):
        Edgar("ua", per_second=1000).latest_8k()
    assert route.call_count == 4

@respx.mock
def test_honours_retry_after(monkeypatch):
    sleeps = []
    monkeypatch.setattr("tape.edgar.Throttle.wait", lambda self: None)
    monkeypatch.setattr("tape.edgar.time.sleep", sleeps.append)
    route = respx.get(FEED_URL)
    route.side_effect = [
        httpx.Response(503, headers={"Retry-After": "7"}),
        httpx.Response(429, headers={"Retry-After": "3600"}),
        httpx.Response(429, headers={"Retry-After": "Wed, 21 Oct 2026 07:28:00 GMT"}),
        httpx.Response(200, text=(FIX / "feed.atom").read_text()),
    ]
    assert len(Edgar("ua", per_second=1000).latest_8k().refs) == 1
    assert sleeps == [7.0, 60.0, 4.0]  # as asked, capped, then backoff for a date we don't parse


@respx.mock
def test_gives_up_on_429_without_a_final_sleep(monkeypatch):
    sleeps = []
    monkeypatch.setattr("tape.edgar.Throttle.wait", lambda self: None)
    monkeypatch.setattr("tape.edgar.time.sleep", sleeps.append)
    route = respx.get(FEED_URL).respond(429)
    with pytest.raises(httpx.HTTPStatusError):
        Edgar("ua", per_second=1000).latest_8k()
    assert route.call_count == 4
    assert sleeps == [1.0, 2.0, 4.0]

@respx.mock
@pytest.mark.parametrize("status", [500, 502, 504])
def test_retries_server_errors(monkeypatch, status):
    monkeypatch.setattr("tape.edgar.time.sleep", lambda s: None)
    route = respx.get(FEED_URL)
    route.side_effect = [httpx.Response(status), httpx.Response(200, text=(FIX / "feed.atom").read_text())]
    assert len(Edgar("ua", per_second=1000).latest_8k().refs) == 1
    assert route.call_count == 2


@respx.mock
def test_gives_up_on_repeated_504(monkeypatch):
    sleeps = []
    monkeypatch.setattr("tape.edgar.Throttle.wait", lambda self: None)
    monkeypatch.setattr("tape.edgar.time.sleep", sleeps.append)
    route = respx.get(FEED_URL).respond(504)
    with pytest.raises(httpx.HTTPStatusError):
        Edgar("ua", per_second=1000).latest_8k()
    assert route.call_count == 4
    assert sleeps == [1.0, 2.0, 4.0]


@respx.mock
@pytest.mark.parametrize("status", [400, 404, 501])
def test_does_not_retry_permanent_errors(monkeypatch, status):
    sleeps = []
    monkeypatch.setattr("tape.edgar.time.sleep", sleeps.append)
    route = respx.get(FEED_URL).respond(status)
    with pytest.raises(httpx.HTTPStatusError):
        Edgar("ua", per_second=1000).latest_8k()
    assert route.call_count == 1
    assert sleeps == []


RATE_LIMIT_PAGE = (
    "<html><head><title>SEC.gov | Request Rate Threshold Exceeded</title></head>"
    "<body><h1>Your Request Originates from an Undeclared Automated Tool</h1></body></html>"
)


@respx.mock
@pytest.mark.parametrize("marker", ["Request Rate Threshold Exceeded", "Undeclared Automated Tool"])
def test_block_page_raises_blocked_error(marker):
    route = respx.get(FEED_URL).respond(403, text=f"<html><body><h1>{marker}</h1></body></html>")
    with pytest.raises(EdgarBlockedError) as exc:
        Edgar("ua", per_second=1000).latest_8k()
    assert isinstance(exc.value, httpx.HTTPStatusError)
    assert exc.value.response.status_code == 403
    assert route.call_count == 1  # a block lasts minutes; retrying within the request only extends it


@respx.mock
def test_plain_403_is_an_ordinary_status_error():
    respx.get(FEED_URL).respond(403, text="<html><body>Forbidden</body></html>")
    with pytest.raises(httpx.HTTPStatusError) as exc:
        Edgar("ua", per_second=1000).latest_8k()
    assert not isinstance(exc.value, EdgarBlockedError)


def _undecodable(_content: bytes) -> str:
    raise UnicodeDecodeError("utf-8", b"\xff", 0, 1, "invalid start byte")


def test_block_page_needs_a_readable_body():
    """A 403 whose body can't be read as text is an ordinary 403, not a crash in the error path."""
    assert is_block_page(httpx.Response(403, text=RATE_LIMIT_PAGE))
    unread = httpx.Response(403, stream=httpx.ByteStream(RATE_LIMIT_PAGE.encode()))
    assert not is_block_page(unread)
    undecodable = httpx.Response(403, content=b"\xff" + RATE_LIMIT_PAGE.encode(), default_encoding=_undecodable)
    assert not is_block_page(undecodable)
    # Only a 403 is ever a block page, whatever it says.
    assert not is_block_page(httpx.Response(429, text=RATE_LIMIT_PAGE))


@respx.mock
def test_daily_index_missing_is_none():
    respx.get("https://www.sec.gov/Archives/edgar/daily-index/2026/QTR4/form.20261011.idx").respond(404)
    assert Edgar("ua", per_second=1000).daily_8k(date(2026, 10, 11)) is None


@respx.mock
def test_daily_index_plain_403_is_none(caplog):
    respx.get("https://www.sec.gov/Archives/edgar/daily-index/2026/QTR4/form.20261012.idx").respond(
        403, text="<html><body>Forbidden</body></html>")
    with caplog.at_level("INFO", logger="tape.edgar"):
        assert Edgar("ua", per_second=1000).daily_8k(date(2026, 10, 12)) is None
    assert "no daily index for 2026-10-12 (HTTP 403)" in caplog.text


@respx.mock
@pytest.mark.parametrize("status", [500, 503])
def test_daily_index_server_error_raises(monkeypatch, status):
    # A 5xx left after Edgar.get's retries is a failed read, not a day without an index: returning None
    # would count the day as missing when EDGAR may well have published it.
    monkeypatch.setattr("tape.edgar.time.sleep", lambda _s: None)
    route = respx.get("https://www.sec.gov/Archives/edgar/daily-index/2026/QTR4/form.20261014.idx").respond(status)
    with pytest.raises(httpx.HTTPStatusError) as raised:
        Edgar("ua", per_second=1000).daily_8k(date(2026, 10, 14))
    assert raised.value.response.status_code == status
    assert route.call_count > 1  # retried before giving up


@respx.mock
def test_daily_index_block_page_raises():
    respx.get("https://www.sec.gov/Archives/edgar/daily-index/2026/QTR4/form.20261013.idx").respond(
        403, text=RATE_LIMIT_PAGE)
    with pytest.raises(EdgarBlockedError):
        Edgar("ua", per_second=1000).daily_8k(date(2026, 10, 13))


def _tickers_text():
    return (FIX / "company_tickers.json").read_text()


@respx.mock
def test_ticker_map_is_cached_on_disk(tmp_path):
    route = respx.get(TICKERS_URL).respond(200, text=_tickers_text())
    assert Edgar("ua", per_second=1000, cache_dir=tmp_path).ticker_for("0000000001") == "EXMP"
    assert (tmp_path / "company_tickers.json").exists()
    # A new process (new Edgar) reads the cache instead of downloading again.
    assert Edgar("ua", per_second=1000, cache_dir=tmp_path).ticker_for("0000000001") == "EXMP"
    assert route.call_count == 1


@respx.mock
def test_stale_ticker_cache_is_refreshed(tmp_path):
    cache = tmp_path / "company_tickers.json"
    cache.write_text('{"0": {"cik_str": 1, "ticker": "OLD", "title": "Example Corp"}}')
    day_old = time.time() - 25 * 3600
    os.utime(cache, (day_old, day_old))
    route = respx.get(TICKERS_URL).respond(200, text=_tickers_text())
    assert Edgar("ua", per_second=1000, cache_dir=tmp_path).ticker_for("0000000001") == "EXMP"
    assert route.call_count == 1
    assert "EXMP" in cache.read_text()


@respx.mock
def test_ticker_cache_from_the_future_is_refreshed(tmp_path):
    cache = tmp_path / "company_tickers.json"
    cache.write_text('{"0": {"cik_str": 1, "ticker": "OLD", "title": "Example Corp"}}')
    hour_ahead = time.time() + 3600
    os.utime(cache, (hour_ahead, hour_ahead))
    route = respx.get(TICKERS_URL).respond(200, text=_tickers_text())
    assert Edgar("ua", per_second=1000, cache_dir=tmp_path).ticker_for("0000000001") == "EXMP"
    assert route.call_count == 1
    assert "EXMP" in cache.read_text()


@respx.mock
def test_stale_ticker_cache_used_when_refresh_fails(tmp_path, monkeypatch):
    monkeypatch.setattr("tape.edgar.time.sleep", lambda s: None)
    cache = tmp_path / "company_tickers.json"
    cache.write_text('{"0": {"cik_str": 1, "ticker": "OLD", "title": "Example Corp"}}')
    day_old = time.time() - 25 * 3600
    os.utime(cache, (day_old, day_old))
    respx.get(TICKERS_URL).respond(500)
    assert Edgar("ua", per_second=1000, cache_dir=tmp_path).ticker_for("0000000001") == "OLD"


@respx.mock
def test_ticker_cache_from_the_future_is_used_when_refresh_fails(tmp_path, monkeypatch):
    monkeypatch.setattr("tape.edgar.time.sleep", lambda s: None)
    cache = tmp_path / "company_tickers.json"
    cache.write_text('{"0": {"cik_str": 1, "ticker": "OLD", "title": "Example Corp"}}')
    hour_ahead = time.time() + 3600
    os.utime(cache, (hour_ahead, hour_ahead))
    route = respx.get(TICKERS_URL).respond(500)
    assert Edgar("ua", per_second=1000, cache_dir=tmp_path).ticker_for("0000000001") == "OLD"
    calls = route.call_count
    # The failure is stamped, so the next process keeps the cached map without asking again.
    assert Edgar("ua", per_second=1000, cache_dir=tmp_path).ticker_for("0000000001") == "OLD"
    assert route.call_count == calls


@respx.mock
def test_ticker_download_failure_on_cold_cache_does_not_fail_fetch(tmp_path, monkeypatch):
    monkeypatch.setattr("tape.edgar.time.sleep", lambda s: None)
    _mock_filing(respx)
    respx.get(TICKERS_URL).respond(500)
    edgar = Edgar("ua", per_second=1000, cache_dir=tmp_path)
    filing = edgar.fetch(FilingRef("0000000001-26-000101", "0000000001", "Example Corp", "8-K", INDEX), 5000)
    assert filing.ticker is None
    assert filing.clean_text


@respx.mock
def test_ticker_map_is_retried_after_a_failed_download(tmp_path, monkeypatch):
    monkeypatch.setattr("tape.edgar.time.sleep", lambda s: None)
    clock = [1000.0]
    monkeypatch.setattr("tape.edgar.time.monotonic", lambda: clock[0])
    route = respx.get(TICKERS_URL)
    route.side_effect = [httpx.Response(503)] * 4 + [httpx.Response(200, text=_tickers_text())]
    edgar = Edgar("ua", per_second=1000, cache_dir=tmp_path)
    assert edgar.ticker_for("0000000001") is None
    assert edgar.ticker_for("0000000001") is None  # within the retry window: no new download
    assert route.call_count == 4
    clock[0] += 301
    assert edgar.ticker_for("0000000001") == "EXMP"
    assert route.call_count == 5


def _stale_cache(tmp_path, now):
    cache = tmp_path / "company_tickers.json"
    cache.write_text('{"0": {"cik_str": 1, "ticker": "OLD", "title": "Example Corp"}}')
    os.utime(cache, (now - 25 * 3600, now - 25 * 3600))
    return cache


@respx.mock
def test_failed_refresh_with_stale_cache_backs_off_across_processes(tmp_path, monkeypatch):
    monkeypatch.setattr("tape.edgar.time.sleep", lambda s: None)
    now = time.time()
    clock = [now]
    monkeypatch.setattr("tape.edgar.time.time", lambda: clock[0])
    _stale_cache(tmp_path, now)
    route = respx.get(TICKERS_URL)
    route.side_effect = [httpx.Response(503)] * MAX_ATTEMPTS + [httpx.Response(200, text=_tickers_text())]

    assert Edgar("ua", per_second=1000, cache_dir=tmp_path).ticker_for("0000000001") == "OLD"
    assert route.call_count == MAX_ATTEMPTS
    # The next pass is a new process: it uses the stale map without asking the SEC again.
    clock[0] += TICKERS_STALE_RETRY_AFTER - 1
    assert Edgar("ua", per_second=1000, cache_dir=tmp_path).ticker_for("0000000001") == "OLD"
    assert route.call_count == MAX_ATTEMPTS
    # Once the back-off has passed, a pass tries again, and a success clears the stamp.
    clock[0] += 2
    assert Edgar("ua", per_second=1000, cache_dir=tmp_path).ticker_for("0000000001") == "EXMP"
    assert route.call_count == MAX_ATTEMPTS + 1
    assert not (tmp_path / "company_tickers.json.failed").exists()


@respx.mock
def test_failure_stamp_from_the_future_does_not_block_refresh(tmp_path):
    _stale_cache(tmp_path, time.time())
    (tmp_path / "company_tickers.json.failed").write_text(repr(time.time() + 3600))
    route = respx.get(TICKERS_URL).respond(200, text=_tickers_text())
    assert Edgar("ua", per_second=1000, cache_dir=tmp_path).ticker_for("0000000001") == "EXMP"
    assert route.call_count == 1


@respx.mock
def test_unreadable_failure_stamp_is_ignored(tmp_path):
    _stale_cache(tmp_path, time.time())
    (tmp_path / "company_tickers.json.failed").write_text("not a time")
    route = respx.get(TICKERS_URL).respond(200, text=_tickers_text())
    assert Edgar("ua", per_second=1000, cache_dir=tmp_path).ticker_for("0000000001") == "EXMP"
    assert route.call_count == 1


@respx.mock
def test_failure_stamp_that_cannot_be_removed_does_not_fail_the_refresh(tmp_path, monkeypatch, caplog):
    # A read-only cache folder: the fresh map is kept for this pass and the leftover stamp only logs.
    now = time.time()
    _stale_cache(tmp_path, now)
    stamp = tmp_path / "company_tickers.json.failed"
    stamp.write_text(repr(now - TICKERS_STALE_RETRY_AFTER - 1))
    real_unlink = Path.unlink

    def unlink(self, *args, **kwargs):
        if self == stamp:
            raise PermissionError(13, "Permission denied", str(self))
        return real_unlink(self, *args, **kwargs)

    monkeypatch.setattr(Path, "unlink", unlink)
    route = respx.get(TICKERS_URL).respond(200, text=_tickers_text())
    assert Edgar("ua", per_second=1000, cache_dir=tmp_path).ticker_for("0000000001") == "EXMP"
    assert route.call_count == 1
    assert stamp.exists()
    assert "could not clear the ticker refresh failure stamp" in caplog.text


@respx.mock
def test_unwritable_ticker_cache_keeps_the_map_for_the_pass(tmp_path, monkeypatch, caplog):
    # A read-only or full cache folder: the downloaded map is still used from memory, and the same
    # Edgar doesn't download it again for every filing in the pass.
    def fail(path, text):
        raise PermissionError(13, "Permission denied", str(path))

    monkeypatch.setattr("tape.edgar.write_atomic", fail)
    route = respx.get(TICKERS_URL).respond(200, text=_tickers_text())
    edgar = Edgar("ua", per_second=1000, cache_dir=tmp_path)
    assert edgar.ticker_for("0000000001") == "EXMP"
    assert edgar.ticker_for("0000000001") == "EXMP"
    assert route.call_count == 1
    assert not (tmp_path / "company_tickers.json").exists()
    assert "could not write ticker cache" in caplog.text


@respx.mock
def test_unwritable_failure_stamp_still_falls_back_to_the_stale_cache(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr("tape.edgar.time.sleep", lambda s: None)
    _stale_cache(tmp_path, time.time())

    def fail(path, text):
        raise OSError(28, "No space left on device", str(path))

    monkeypatch.setattr("tape.edgar.write_atomic", fail)
    respx.get(TICKERS_URL).respond(503)
    assert Edgar("ua", per_second=1000, cache_dir=tmp_path).ticker_for("0000000001") == "OLD"
    assert not (tmp_path / "company_tickers.json.failed").exists()
    assert "could not write ticker cache" in caplog.text


@respx.mock
def test_failure_stamp_does_not_block_a_cold_cache(tmp_path, monkeypatch):
    # With no cached map there is nothing to fall back on, so the stamp must not stop a download.
    (tmp_path / "company_tickers.json.failed").write_text(repr(time.time()))
    route = respx.get(TICKERS_URL).respond(200, text=_tickers_text())
    assert Edgar("ua", per_second=1000, cache_dir=tmp_path).ticker_for("0000000001") == "EXMP"
    assert route.call_count == 1


@respx.mock
def test_corrupt_ticker_cache_is_replaced(tmp_path):
    (tmp_path / "company_tickers.json").write_text('{"0": {"cik_str"')
    respx.get(TICKERS_URL).respond(200, text=_tickers_text())
    assert Edgar("ua", per_second=1000, cache_dir=tmp_path).ticker_for("0000000001") == "EXMP"
    assert "EXMP" in (tmp_path / "company_tickers.json").read_text()


_CO_REG_ENTRY = """<entry>
<title>8-K - {company} ({cik}) (Filer)</title>
<link rel="alternate" type="text/html" href="https://www.sec.gov/Archives/edgar/data/{n}/000000000426000011/0000000004-26-000011-index.htm"/>
<summary type="html"> &lt;b&gt;AccNo:&lt;/b&gt; 0000000004-26-000011</summary>
<id>urn:tag:sec.gov,2008:accession-number=0000000004-26-000011</id>
</entry>"""


@respx.mock
@pytest.mark.parametrize(("entries", "full"), [(FEED_SIZE - 1, False), (FEED_SIZE, True)])
def test_latest_8k_reports_a_full_feed_counting_every_entry(entries, full):
    # Amendments are dropped from refs but still take up room on the page.
    body = "".join(
        f"<entry><title>8-K/A - Example Corp (0000000001) (Filer)</title><id>0000000001-26-{n:06d}</id></entry>"
        for n in range(entries)
    )
    respx.get(FEED_URL).respond(200, text=f'<feed xmlns="http://www.w3.org/2005/Atom">{body}</feed>')
    page = Edgar("ua", per_second=1000).latest_8k()
    assert page.refs == [] and page.full is full


@respx.mock
def test_latest_8k_parses_the_feed_once(monkeypatch):
    calls = []
    real_parse = feedparser.parse

    def counting_parse(*args, **kwargs):
        calls.append(args)
        return real_parse(*args, **kwargs)

    monkeypatch.setattr("tape.edgar.feedparser.parse", counting_parse)
    respx.get(FEED_URL).respond(200, text=(FIX / "feed.atom").read_text())
    page = Edgar("ua", per_second=1000).latest_8k()
    assert [r.accession_no for r in page.refs] == ["0000000001-26-000101"] and page.full is False
    assert len(calls) == 1


def test_parse_feed_dedupes_co_registrants():
    entries = _CO_REG_ENTRY.format(company="Parent Utility Inc", cik="0000000004", n=4) + _CO_REG_ENTRY.format(
        company="Parent Utility Operating Co", cik="0000000005", n=5
    )
    xml = f'<?xml version="1.0"?><feed xmlns="http://www.w3.org/2005/Atom">{entries}</feed>'
    refs = parse_feed(xml)
    assert len(refs) == 1
    assert refs[0].accession_no == "0000000004-26-000011"
    assert refs[0].company == "Parent Utility Inc"  # first listing wins
    assert refs[0].co_registrants == (("0000000005", "Parent Utility Operating Co"),)


def _form_index(*lines: str) -> str:
    return "Form Type   Company Name\n" + "-" * 80 + "\n" + "\n".join(lines) + "\n"


def _index_line(company: str, cik: str = "7") -> str:
    # The column widths of EDGAR's form.idx: a name of 62 characters leaves no space before the CIK.
    return f"{'8-K':<12}{company:<62}{cik:<12}{'20261013':<12}edgar/data/{cik}/0000000007-26-000001.txt"


@pytest.mark.parametrize(
    ("listed", "company"),
    [
        ("ACME CORP", "ACME CORP"),
        ("ACME  CORP", "ACME CORP"),  # a double space inside the name
        ("A" * 61, "A" * 61),  # one space left before the CIK
        ("A" * 62, "A" * 62),  # runs straight into the CIK
        ("A" * 57 + " 2026", "A" * 57 + " 2026"),  # digits at the end of a name that runs into the CIK
    ],
)
def test_parse_form_index_reads_any_company_name(listed, company, caplog):
    [ref] = parse_form_index(_form_index(_index_line(listed)))
    assert ref.company == company
    assert ref.cik == "0000000007"
    assert ref.accession_no == "0000000007-26-000001"
    assert ref.index_url.endswith("/data/7/000000000726000001/0000000007-26-000001-index.htm")
    assert "can't read" not in caplog.text


@pytest.mark.parametrize(
    "line",
    [
        "8-K         ACME CORP",
        "8-K         ACME CORP      7           20261013    edgar/data/7/no-accession.txt",
        "8-K         ACME CORP      8           20261013    edgar/data/7/0000000007-26-000001.txt",
        "8-K         7              20261013    edgar/data/7/0000000007-26-000001.txt",
    ],
)
def test_parse_form_index_warns_about_an_unreadable_8k(line, caplog):
    good = _index_line("ACME CORP", cik="9").replace("0000000007", "0000000009")
    refs = parse_form_index(_form_index(line, good))
    assert [r.cik for r in refs] == ["0000000009"]
    assert "can't read" in caplog.text
    assert line in caplog.text


def test_parse_form_index_ignores_other_forms_quietly(caplog):
    assert parse_form_index(_form_index("10-Q        Other Co", "8-K/A       Sample Holdings")) == []
    assert caplog.text == ""


def test_parse_form_index_dedupes_co_registrants():
    rule = "-" * 80
    lines = [
        "8-K         Parent Utility Inc                                            4           20261013    "
        "edgar/data/4/0000000004-26-000011.txt",
        "8-K         Parent Utility Operating Co                                   5           20261013    "
        "edgar/data/5/0000000004-26-000011.txt",
    ]
    refs = parse_form_index("Form Type   Company Name\n" + rule + "\n" + "\n".join(lines) + "\n")
    assert [(r.accession_no, r.cik) for r in refs] == [("0000000004-26-000011", "0000000004")]
    assert refs[0].co_registrants == (("0000000005", "Parent Utility Operating Co"),)


def test_parse_form_index_keeps_every_co_registrant_once_in_listing_order():
    def line(company, cik, acc="0000092122-26-000001"):
        return f"{'8-K':<12}{company:<62}{cik:<12}{'20261013':<12}edgar/data/{cik}/{acc}.txt"

    refs = parse_form_index(_form_index(
        line("ALABAMA POWER CO", "3153"),
        line("GEORGIA POWER CO", "41091"),
        line("ALABAMA POWER CO", "3153"),  # a filer listed twice adds nothing
        line("OTHER CO", "77", acc="0000000077-26-000002"),
        line("SOUTHERN CO", "92122"),
    ))
    assert [(r.accession_no, r.cik) for r in refs] == [
        ("0000092122-26-000001", "0000003153"), ("0000000077-26-000002", "0000000077"),
    ]
    assert refs[0].co_registrants == (("0000041091", "GEORGIA POWER CO"), ("0000092122", "SOUTHERN CO"))
    assert refs[1].co_registrants == ()


@respx.mock
@pytest.mark.parametrize("body", [
    '{"message": "Service temporarily unavailable"}',
    '[{"cik_str": 1, "ticker": "EXMP"}]',
    '{"0": {"ticker": "EXMP"}}',
    '{"0": {"cik_str": 1, "ticker": null}}',
])
def test_error_shaped_ticker_file_on_cold_cache_gives_no_ticker_and_is_not_cached(tmp_path, body):
    respx.get(TICKERS_URL).respond(200, text=body)
    assert Edgar("ua", per_second=1000, cache_dir=tmp_path).ticker_for("0000000001") is None
    assert not (tmp_path / "company_tickers.json").exists()


@respx.mock
def test_error_shaped_ticker_file_does_not_fail_fetch(tmp_path):
    _mock_filing(respx)
    respx.get(TICKERS_URL).respond(200, text='{"message": "Service temporarily unavailable"}')
    edgar = Edgar("ua", per_second=1000, cache_dir=tmp_path)
    filing = edgar.fetch(FilingRef("0000000001-26-000101", "0000000001", "Example Corp", "8-K", INDEX), 5000)
    assert filing.ticker is None


def _joint_ref(*filers: tuple[str, str]) -> FilingRef:
    (cik, company), *others = filers
    return FilingRef("0000000001-26-000101", cik, company, "8-K", INDEX, co_registrants=tuple(others))


@respx.mock
def test_fetch_stores_a_joint_filing_under_the_registrant_with_a_ticker(tmp_path):
    # The daily index sorts by name, so the parent with the stock can come after its subsidiaries.
    _mock_filing(respx)
    edgar = Edgar("ua", per_second=1000, cache_dir=tmp_path)
    filing = edgar.fetch(_joint_ref(("0000000008", "Example Operating Co"), ("0000000009", "Example Funding LLC"),
                                    ("0000000001", "Example Corp")), 5000)
    assert (filing.cik, filing.company, filing.ticker) == ("0000000001", "Example Corp", "EXMP")


@respx.mock
def test_fetch_keeps_the_first_listed_registrant_of_a_joint_filing_when_several_have_tickers(tmp_path):
    _mock_filing(respx)
    respx.get(TICKERS_URL).respond(200, text=json.dumps({
        "0": {"cik_str": 8, "ticker": "OPCO", "title": "Example Operating Co"},
        "1": {"cik_str": 1, "ticker": "EXMP", "title": "Example Corp"},
    }))
    edgar = Edgar("ua", per_second=1000, cache_dir=tmp_path)
    filing = edgar.fetch(_joint_ref(("0000000001", "Example Corp"), ("0000000008", "Example Operating Co")), 5000)
    assert (filing.cik, filing.company, filing.ticker) == ("0000000001", "Example Corp", "EXMP")


@respx.mock
def test_fetch_stores_a_joint_filing_under_its_first_listing_when_no_registrant_has_a_ticker(tmp_path):
    _mock_filing(respx)
    edgar = Edgar("ua", per_second=1000, cache_dir=tmp_path)
    filing = edgar.fetch(_joint_ref(("0000000008", "Example Operating Co"), ("0000000009", "Example Funding LLC")),
                         5000)
    assert (filing.cik, filing.company, filing.ticker) == ("0000000008", "Example Operating Co", None)


@respx.mock
def test_error_shaped_ticker_file_falls_back_to_stale_cache(tmp_path):
    cache = tmp_path / "company_tickers.json"
    cache.write_text('{"0": {"cik_str": 1, "ticker": "OLD", "title": "Example Corp"}}')
    day_old = time.time() - 25 * 3600
    os.utime(cache, (day_old, day_old))
    respx.get(TICKERS_URL).respond(200, text='{"message": "Service temporarily unavailable"}')
    assert Edgar("ua", per_second=1000, cache_dir=tmp_path).ticker_for("0000000001") == "OLD"
    assert "OLD" in cache.read_text()


@respx.mock
def test_fresh_but_error_shaped_ticker_cache_is_replaced(tmp_path):
    (tmp_path / "company_tickers.json").write_text('{"message": "Service temporarily unavailable"}')
    route = respx.get(TICKERS_URL).respond(200, text=_tickers_text())
    assert Edgar("ua", per_second=1000, cache_dir=tmp_path).ticker_for("0000000001") == "EXMP"
    assert route.call_count == 1
    assert "EXMP" in (tmp_path / "company_tickers.json").read_text()


def test_parse_tickers_skips_malformed_rows():
    data = {
        "0": {"cik_str": 1, "ticker": "EXMP"},
        "1": {"cik_str": "2", "ticker": "STR"},  # CIK as a string of digits is fine
        "2": {"cik_str": "abc", "ticker": "BAD"},
        "3": {"cik_str": 4},
        "4": "not a row",
        "5": {"cik_str": True, "ticker": "BOOL"},
        "6": {"cik_str": 1, "ticker": "EXMP-PA"},  # first listing for a CIK wins
    }
    assert parse_tickers(data) == {"0000000001": "EXMP", "0000000002": "STR"}


def test_parse_tickers_rejects_a_file_with_no_usable_rows():
    with pytest.raises(ValueError):
        parse_tickers({})
    with pytest.raises(ValueError):
        parse_tickers({"0": {"cik_str": "x", "ticker": 5}})


_real_sleep = time.sleep


class FakeClock:
    """Stands in for time.monotonic and time.sleep: sleeping advances the clock by the requested amount
    but only really sleeps for a moment, long enough to let other threads run in between."""

    def __init__(self, start: float = 100.0) -> None:
        self.now = start
        self.sleeps: list[float] = []
        self.wakes: list[float] = []  # the time each sleeper asked to be woken at

    def monotonic(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.wakes.append(self.now + seconds)
        _real_sleep(0.001)
        self.now += seconds


@pytest.fixture
def clock(monkeypatch):
    fake = FakeClock()
    monkeypatch.setattr("tape.edgar.time.monotonic", fake.monotonic)
    monkeypatch.setattr("tape.edgar.time.sleep", fake.sleep)
    return fake


def test_throttle_spaces_consecutive_waits(clock):
    throttle = Throttle(per_second=5)
    granted = []
    for _ in range(4):
        throttle.wait()
        granted.append(clock.now)
    assert granted == pytest.approx([100.0, 100.2, 100.4, 100.6])
    assert clock.sleeps == pytest.approx([0.2, 0.2, 0.2])


def test_throttle_does_not_sleep_once_the_interval_has_passed(clock):
    throttle = Throttle(per_second=5)
    throttle.wait()
    clock.now += 0.5  # the caller did other work for longer than one interval
    throttle.wait()
    assert clock.sleeps == []
    clock.now += 0.1  # but the next slot is still counted from the late call
    throttle.wait()
    assert clock.sleeps == pytest.approx([0.1])


def test_throttle_gives_concurrent_callers_evenly_spaced_slots(clock):
    throttle = Throttle(per_second=10)
    start = threading.Barrier(8)

    def worker():
        start.wait()
        throttle.wait()

    threads = [threading.Thread(target=worker) for _ in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    # The first caller goes straight through and each of the other seven is woken one interval after
    # the one before it, so the eight requests are spread over 0.7s rather than sharing a slot.
    assert sorted(clock.wakes) == pytest.approx([100.1, 100.2, 100.3, 100.4, 100.5, 100.6, 100.7])


def _html(content: bytes, content_type: str = "text/html") -> httpx.Response:
    return httpx.Response(200, content=content, headers={"content-type": content_type})


def test_decode_document_reads_undeclared_windows_1252():
    # As UTF-8, \xe9\xa0\x93 is one valid (and wrong) CJK character, and the rest are replacement chars.
    resp = _html(b"<p>Caf\xe9\xa0\x93quoted\x94 \x97 Jos\xe9\x92s</p>")
    assert decode_document(resp) == "<p>Caf\u00e9\u00a0\u201cquoted\u201d \u2014 Jos\u00e9\u2019s</p>"


def test_decode_document_keeps_utf8():
    text = "<p>Soci\u00e9t\u00e9 G\u00e9n\u00e9rale \u2014 \u201cquoted\u201d</p>"
    assert decode_document(_html(text.encode("utf-8"))) == text


def test_decode_document_honours_a_declared_charset():
    assert decode_document(_html("<p>\u00c5re</p>".encode("utf-16"), "text/html; charset=utf-16")) == "<p>\u00c5re</p>"


def test_decode_document_reads_declared_latin1_as_windows_1252():
    # Browsers do the same: a page labelled Latin-1 with a 0x92 means a curly apostrophe, not a C1 control.
    assert decode_document(_html(b"<p>CEO\x92s</p>", "text/html; charset=ISO-8859-1")) == "<p>CEO\u2019s</p>"


def test_decode_document_falls_back_on_an_unknown_charset():
    assert decode_document(_html(b"<p>caf\xe9</p>", "text/html; charset=x-made-up")) == "<p>caf\u00e9</p>"


@respx.mock
def test_fetch_decodes_a_windows_1252_filing():
    _mock_filing(respx)
    respx.get(f"{FOLDER}/exmp-20261013.htm").respond(
        200, content=b"<html><body><p>Ren\xe9e Dupr\xe9\x92s appointment \x97 effective today.</p></body></html>",
        headers={"content-type": "text/html"},
    )
    ref = FilingRef("0000000001-26-000101", "0000000001", "Example Corp", "8-K", INDEX)
    text = Edgar("ua", per_second=1000).fetch(ref, max_chars=100_000).clean_text
    assert "Ren\u00e9e Dupr\u00e9\u2019s appointment \u2014 effective today." in text
    assert "\ufffd" not in text


DOC = f"{FOLDER}/ex991.htm"


@respx.mock
def test_get_with_max_bytes_stops_reading_past_the_cap(caplog):
    served = []

    def chunks():
        for i in range(1000):  # 1 MB if read in full
            served.append(i)
            yield b"<p>" + b"x" * 1017 + b"</p>\n"

    respx.get(DOC).mock(return_value=httpx.Response(200, content=chunks(), headers={"content-type": "text/html"}))
    resp = Edgar("ua", per_second=1000).get(DOC, max_bytes=10_000)
    assert len(resp.content) == 10_000
    assert resp.content.startswith(b"<p>xxx")
    assert is_cut_off(resp) and not is_partial(resp)
    assert len(served) < 20  # stopped soon after the cap rather than draining the body
    assert DOC in caplog.text and "10000" in caplog.text


@respx.mock
def test_get_with_max_bytes_leaves_a_smaller_body_alone(caplog):
    body = "<p>Café — results</p>".encode()
    respx.get(DOC).respond(200, content=body, headers={"content-type": "text/html; charset=utf-8"})
    resp = Edgar("ua", per_second=1000).get(DOC, max_bytes=len(body))
    assert resp.content == body
    assert not is_cut_off(resp)
    assert resp.charset_encoding == "utf-8"
    assert "larger than" not in caplog.text


@respx.mock
def test_get_with_max_bytes_decodes_a_gzipped_body_once():
    import gzip

    body = b"<p>" + b"quarterly results " * 500 + b"</p>"
    respx.get(DOC).respond(200, content=gzip.compress(body),
                           headers={"content-type": "text/html", "content-encoding": "gzip"})
    resp = Edgar("ua", per_second=1000).get(DOC, max_bytes=1_000_000)
    assert resp.content == body
    assert decode_document(resp) == body.decode()


@respx.mock
def test_get_with_max_bytes_still_retries_and_raises(monkeypatch):
    monkeypatch.setattr("tape.edgar.time.sleep", lambda s: None)
    route = respx.get(DOC)
    route.side_effect = [httpx.ReadTimeout("slow"), httpx.Response(503), httpx.Response(200, text="<p>ok</p>")]
    assert Edgar("ua", per_second=1000).get(DOC, max_bytes=100).text == "<p>ok</p>"
    route.side_effect = [httpx.Response(404, text="gone")]
    with pytest.raises(httpx.HTTPStatusError):
        Edgar("ua", per_second=1000).get(DOC, max_bytes=100)
    route.side_effect = [httpx.Response(403, text="Request Rate Threshold Exceeded")]
    with pytest.raises(EdgarBlockedError):
        Edgar("ua", per_second=1000).get(DOC, max_bytes=100)


@respx.mock
def test_fetch_scores_the_start_of_an_oversized_exhibit(monkeypatch, caplog):
    monkeypatch.setattr("tape.edgar.MAX_DOCUMENT_BYTES", 2_000)
    _mock_filing(respx)
    exhibit = "<html><body><p>Record quarterly revenue.</p>" + "<p>Appendix table row.</p>" * 5000 + "</body></html>"
    respx.get(DOC).respond(200, text=exhibit)
    ref = FilingRef("0000000001-26-000101", "0000000001", "Example Corp", "8-K", INDEX)
    filing = Edgar("ua", per_second=1000).fetch(ref, max_chars=100_000)
    assert "Record quarterly revenue." in filing.clean_text
    assert filing.clean_text.count("Appendix table row.") < 100
    assert filing.truncated
    assert not filing.cut_at_deadline  # a size cut comes out the same on every fetch
    assert f"{DOC} is larger than 2000 bytes" in caplog.text


@respx.mock
def test_fetch_flags_a_filing_whose_body_was_over_the_size_cap(monkeypatch):
    monkeypatch.setattr("tape.edgar.MAX_DOCUMENT_BYTES", 2_000)
    _mock_filing(respx)
    respx.get(DOC).respond(200, text="<html><body><p>Record quarterly revenue.</p></body></html>")
    body = "<html><body><p>Item 2.02 Results of Operations</p>" + "<p>Cover page text.</p>" * 500 + "</body></html>"
    respx.get(f"{FOLDER}/exmp-20261013.htm").respond(200, text=body)
    ref = FilingRef("0000000001-26-000101", "0000000001", "Example Corp", "8-K", INDEX)
    filing = Edgar("ua", per_second=1000).fetch(ref, max_chars=100_000)
    assert filing.truncated and not filing.cut_at_deadline


@respx.mock
@pytest.mark.parametrize("cut", [1, 2, 3])
def test_a_cap_inside_a_utf8_character_keeps_the_document_utf8(cut):
    # Cutting mid-character must not leave invalid UTF-8 behind, or decode_document would read the whole
    # document as Windows-1252 and garble every accented name and curly quote in it.
    head = "<p>Société Générale — “quoted”</p>".encode()
    tail = "\U0001f4c8".encode()  # four bytes
    respx.get(DOC).respond(200, content=head + tail + b"<p>more</p>", headers={"content-type": "text/html"})
    resp = Edgar("ua", per_second=1000).get(DOC, max_bytes=len(head) + cut)
    assert decode_document(resp) == head.decode()


@pytest.mark.parametrize("data, kept", [
    (b"", b""),
    (b"abc", b"abc"),
    ("café".encode(), "café".encode()),
    ("café".encode()[:-1], b"caf"),
    ("—".encode()[:2], b""),
    ("x\U0001f4c8".encode(), "x\U0001f4c8".encode()),
    (b"CEO\x92s", b"CEO\x92s"),  # Windows-1252 ending in ASCII is untouched
])
def test_trim_partial_utf8(data, kept):
    from tape.edgar import _trim_partial_utf8

    assert _trim_partial_utf8(data) == kept


class _FakeClock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


def _trickle(clock: _FakeClock, served: list, seconds_per_chunk: float = 10.0, n: int = 1000):
    for i in range(n):
        clock.now += seconds_per_chunk
        served.append(i)
        yield b"<p>slow</p>"


@respx.mock
def test_a_document_that_trickles_in_is_abandoned_at_the_deadline_and_retried(monkeypatch, caplog):
    from tape.edgar import REQUEST_DEADLINE

    clock = _FakeClock()
    monkeypatch.setattr("tape.edgar._monotonic", clock)
    monkeypatch.setattr("tape.edgar.time.sleep", lambda s: None)
    served: list = []
    respx.get(DOC).side_effect = [
        httpx.Response(200, content=_trickle(clock, served), headers={"content-type": "text/html"}),
        httpx.Response(200, text="<p>ok</p>"),
    ]
    resp = Edgar("ua", per_second=1000).get(DOC, max_bytes=MAX_BYTES_FOR_TESTS)
    assert resp.text == "<p>ok</p>"
    assert len(served) <= REQUEST_DEADLINE / 10 + 1  # gave up at the deadline, not after the whole body
    assert "retrying" in caplog.text and DOC in caplog.text


@respx.mock
def test_a_document_that_always_trickles_fails_as_an_outage(monkeypatch):
    clock = _FakeClock()
    monkeypatch.setattr("tape.edgar._monotonic", clock)
    monkeypatch.setattr("tape.edgar.time.sleep", lambda s: None)
    served: list = []
    route = respx.get(DOC)
    route.side_effect = lambda request: httpx.Response(200, content=_trickle(clock, served))
    with pytest.raises(httpx.ReadTimeout, match="longer than 60s") as exc:
        Edgar("ua", per_second=1000).get(DOC, max_bytes=MAX_BYTES_FOR_TESTS)
    assert is_outage(exc.value)
    assert route.call_count == DEADLINE_ATTEMPTS


@respx.mock
def test_a_url_that_always_trickles_gives_up_within_two_deadlines(monkeypatch):
    from tape.edgar import REQUEST_DEADLINE

    clock = _FakeClock()
    monkeypatch.setattr("tape.edgar._monotonic", clock)
    slept: list[float] = []
    monkeypatch.setattr("tape.edgar.time.sleep", slept.append)
    start = clock.now
    respx.get(DOC).side_effect = lambda request: httpx.Response(200, content=_trickle(clock, []))
    with pytest.raises(httpx.ReadTimeout):
        Edgar("ua", per_second=1000).get(DOC, max_bytes=MAX_BYTES_FOR_TESTS)
    # Each attempt overruns the deadline by at most one chunk (10 s here), plus one 1 s backoff between them.
    assert clock.now - start <= DEADLINE_ATTEMPTS * (REQUEST_DEADLINE + 10)
    assert sum(slept) < 2


@respx.mock
def test_a_deadline_after_a_connection_reset_still_gets_its_retry(monkeypatch):
    clock = _FakeClock()
    monkeypatch.setattr("tape.edgar._monotonic", clock)
    monkeypatch.setattr("tape.edgar.time.sleep", lambda s: None)
    route = respx.get(DOC)
    route.side_effect = [
        httpx.ConnectError("reset"),
        httpx.Response(200, content=_trickle(clock, [])),
        httpx.Response(200, text="<p>ok</p>"),
    ]
    resp = Edgar("ua", per_second=1000).get(DOC, max_bytes=MAX_BYTES_FOR_TESTS)
    assert resp.text == "<p>ok</p>"
    assert route.call_count == 3


@respx.mock
def test_ordinary_read_timeouts_keep_the_full_retry_budget(monkeypatch):
    monkeypatch.setattr("tape.edgar.time.sleep", lambda s: None)
    route = respx.get(DOC)
    route.side_effect = httpx.ReadTimeout("slow")
    with pytest.raises(httpx.ReadTimeout):
        Edgar("ua", per_second=1000).get(DOC)
    assert route.call_count == MAX_ATTEMPTS


@respx.mock
def test_a_slow_but_steady_document_within_the_deadline_is_read_in_full(monkeypatch):
    clock = _FakeClock()
    monkeypatch.setattr("tape.edgar._monotonic", clock)
    served: list = []
    respx.get(DOC).mock(return_value=httpx.Response(200, content=_trickle(clock, served, 1.0, n=50)))
    resp = Edgar("ua", per_second=1000).get(DOC, max_bytes=MAX_BYTES_FOR_TESTS)
    assert resp.content == b"<p>slow</p>" * 50


MAX_BYTES_FOR_TESTS = 1_000_000


@respx.mock
def test_keep_partial_returns_what_arrived_before_the_deadline(monkeypatch, caplog):
    from tape.edgar import REQUEST_DEADLINE

    clock = _FakeClock()
    monkeypatch.setattr("tape.edgar._monotonic", clock)
    served: list = []
    route = respx.get(DOC)
    route.mock(return_value=httpx.Response(200, content=_trickle(clock, served),
                                           headers={"content-type": "text/html"}))
    resp = Edgar("ua", per_second=1000).get(DOC, max_bytes=MAX_BYTES_FOR_TESTS, keep_partial=True)
    assert is_partial(resp)
    assert resp.content == b"<p>slow</p>" * int(REQUEST_DEADLINE / 10)  # the chunk past the deadline is dropped
    assert route.call_count == 1  # no second deadline-length attempt
    assert f"{DOC} was still downloading" in caplog.text


@respx.mock
def test_keep_partial_trims_a_character_cut_at_the_deadline(monkeypatch):
    clock = _FakeClock()
    monkeypatch.setattr("tape.edgar._monotonic", clock)

    def chunks():
        clock.now += 10
        yield "<p>Société</p>".encode() + "—".encode()[:2]
        clock.now += 100
        yield "—".encode()[2:] + b"<p>late</p>"

    respx.get(DOC).mock(return_value=httpx.Response(200, content=chunks()))
    resp = Edgar("ua", per_second=1000).get(DOC, keep_partial=True)
    assert decode_document(resp) == "<p>Société</p>"


@respx.mock
def test_a_complete_body_is_not_partial():
    respx.get(DOC).respond(200, text="<p>ok</p>")
    assert not is_partial(Edgar("ua", per_second=1000).get(DOC, keep_partial=True))


@respx.mock
def test_keep_partial_still_fails_a_body_with_nothing_before_the_deadline(monkeypatch):
    clock = _FakeClock()
    monkeypatch.setattr("tape.edgar._monotonic", clock)
    monkeypatch.setattr("tape.edgar.time.sleep", lambda s: None)
    route = respx.get(DOC)
    route.side_effect = lambda request: httpx.Response(200, content=_trickle(clock, [], seconds_per_chunk=100))
    with pytest.raises(httpx.ReadTimeout):
        Edgar("ua", per_second=1000).get(DOC, keep_partial=True)
    assert route.call_count == DEADLINE_ATTEMPTS


@respx.mock
def test_keep_partial_does_not_keep_an_error_page_cut_at_the_deadline(monkeypatch):
    clock = _FakeClock()
    monkeypatch.setattr("tape.edgar._monotonic", clock)
    monkeypatch.setattr("tape.edgar.time.sleep", lambda s: None)
    route = respx.get(DOC)
    route.side_effect = lambda request: httpx.Response(503, content=_trickle(clock, []))
    with pytest.raises(httpx.ReadTimeout):
        Edgar("ua", per_second=1000).get(DOC, keep_partial=True)
    assert route.call_count == DEADLINE_ATTEMPTS


def _slow_exhibit(clock: _FakeClock, head: str):
    """An exhibit that sends `head` at once, then trickles table rows until well past the deadline."""
    clock.now += 1
    yield f"<html><body><p>{head}</p>".encode()
    for _ in range(100):
        clock.now += 10
        yield b"<p>Appendix table row.</p>"


@respx.mock
def test_fetch_scores_what_arrived_of_an_exhibit_that_trickles_past_the_deadline(monkeypatch, caplog):
    from tape.edgar import MIN_PARTIAL_EXHIBIT_CHARS

    clock = _FakeClock()
    monkeypatch.setattr("tape.edgar._monotonic", clock)
    _mock_filing(respx)
    release = "Record quarterly revenue. " * (MIN_PARTIAL_EXHIBIT_CHARS // 20)
    route = respx.get(DOC)
    route.side_effect = lambda request: httpx.Response(200, content=_slow_exhibit(clock, release))
    ref = FilingRef("0000000001-26-000101", "0000000001", "Example Corp", "8-K", INDEX)
    filing = Edgar("ua", per_second=1000).fetch(ref, max_chars=100_000)
    assert "interim Chief Executive Officer" in filing.clean_text  # the body is kept
    assert "Record quarterly revenue." in filing.clean_text
    assert 0 < filing.clean_text.count("Appendix table row.") <= 6
    assert filing.truncated and filing.cut_at_deadline
    assert route.call_count == 1
    assert f"{DOC} was still downloading" in caplog.text


@respx.mock
def test_fetch_does_not_flag_an_exhibit_cut_after_the_scored_text_ended(monkeypatch):
    # With the default budget the exhibit gets about 4,000 characters; this one sent far more than
    # that before the deadline, so a full download would score exactly the same text.
    clock = _FakeClock()
    monkeypatch.setattr("tape.edgar._monotonic", clock)
    _mock_filing(respx)
    release = "Record quarterly revenue. " * 4000
    respx.get(DOC).side_effect = lambda request: httpx.Response(200, content=_slow_exhibit(clock, release))
    ref = FilingRef("0000000001-26-000101", "0000000001", "Example Corp", "8-K", INDEX)
    filing = Edgar("ua", per_second=1000).fetch(ref, max_chars=Settings().max_chars)
    assert "Record quarterly revenue." in filing.clean_text
    assert "Appendix table row." not in filing.clean_text
    assert not filing.truncated and not filing.cut_at_deadline


@respx.mock
def test_fetch_does_not_flag_a_body_cut_after_the_scored_text_ended(monkeypatch):
    clock = _FakeClock()
    monkeypatch.setattr("tape.edgar._monotonic", clock)
    monkeypatch.setattr("tape.edgar.time.sleep", lambda s: None)
    _mock_filing(respx)
    head = "Item 5.02 Departure of Directors or Certain Officers. " * 400
    respx.get(f"{FOLDER}/exmp-20261013.htm").side_effect = lambda request: httpx.Response(
        200, content=_slow_exhibit(clock, head))
    ref = FilingRef("0000000001-26-000101", "0000000001", "Example Corp", "8-K", INDEX)
    filing = Edgar("ua", per_second=1000).fetch(ref, max_chars=Settings().max_chars)
    assert "withdrew its full-year guidance" in filing.clean_text
    assert not filing.truncated and not filing.cut_at_deadline


@respx.mock
def test_fetch_does_not_flag_an_oversized_exhibit_the_budget_clipped_first(monkeypatch):
    monkeypatch.setattr("tape.edgar.MAX_DOCUMENT_BYTES", 2_000)
    _mock_filing(respx)
    exhibit = "<html><body><p>Record quarterly revenue.</p>" + "<p>Appendix table row.</p>" * 5000 + "</body></html>"
    respx.get(DOC).respond(200, text=exhibit)
    ref = FilingRef("0000000001-26-000101", "0000000001", "Example Corp", "8-K", INDEX)
    filing = Edgar("ua", per_second=1000).fetch(ref, max_chars=1_000)
    assert "Record quarterly revenue." in filing.clean_text
    assert not filing.truncated


@respx.mock
def test_fetch_still_fails_an_exhibit_that_sent_almost_nothing_before_the_deadline(monkeypatch):
    clock = _FakeClock()
    monkeypatch.setattr("tape.edgar._monotonic", clock)
    monkeypatch.setattr("tape.edgar.time.sleep", lambda s: None)
    _mock_filing(respx)

    def letterhead():
        clock.now += 1
        yield b"<html><body><p>EXHIBIT 99.1</p>"
        clock.now += 100
        yield b"<p>Record quarterly revenue.</p>"

    respx.get(DOC).side_effect = lambda request: httpx.Response(200, content=letterhead())
    ref = FilingRef("0000000001-26-000101", "0000000001", "Example Corp", "8-K", INDEX)
    with pytest.raises(httpx.ReadTimeout, match="under 500 characters") as exc:
        Edgar("ua", per_second=1000).fetch(ref, max_chars=100_000)
    assert is_outage(exc.value)


BODY = f"{FOLDER}/exmp-20261013.htm"


@respx.mock
def test_fetch_keeps_a_body_cut_off_at_the_deadline_when_the_exhibit_arrived(monkeypatch, caplog):
    clock = _FakeClock()
    monkeypatch.setattr("tape.edgar._monotonic", clock)
    monkeypatch.setattr("tape.edgar.time.sleep", lambda s: None)
    _mock_filing(respx)
    route = respx.get(BODY)
    route.side_effect = lambda request: httpx.Response(
        200, content=_slow_exhibit(clock, "Item 5.02 Departure of Directors or Certain Officers"))
    ref = FilingRef("0000000001-26-000101", "0000000001", "Example Corp", "8-K", INDEX)
    filing = Edgar("ua", per_second=1000).fetch(ref, max_chars=100_000)
    assert "Item 5.02 Departure of Directors" in filing.clean_text  # what arrived of the body
    assert 0 < filing.clean_text.count("Appendix table row.") <= 6
    assert "withdrew its full-year guidance" in filing.clean_text  # the exhibit, in full
    assert filing.truncated and filing.cut_at_deadline
    assert route.call_count == 1  # one deadline, not DEADLINE_ATTEMPTS of them
    assert f"{BODY} was still downloading" in caplog.text


@respx.mock
def test_fetch_does_not_keep_a_body_cut_off_at_the_deadline_without_an_exhibit(monkeypatch):
    clock = _FakeClock()
    monkeypatch.setattr("tape.edgar._monotonic", clock)
    monkeypatch.setattr("tape.edgar.time.sleep", lambda s: None)
    _mock_filing(respx)
    respx.get(INDEX).respond(200, text=_index_with_exhibits())
    route = respx.get(BODY)
    route.side_effect = lambda request: httpx.Response(200, content=_slow_exhibit(clock, "Item 5.02 " * 100))
    ref = FilingRef("0000000001-26-000101", "0000000001", "Example Corp", "8-K", INDEX)
    with pytest.raises(httpx.ReadTimeout) as exc:
        Edgar("ua", per_second=1000).fetch(ref, max_chars=100_000)
    assert is_outage(exc.value)
    assert route.call_count == DEADLINE_ATTEMPTS


@respx.mock
@pytest.mark.parametrize("exhibit", ["<html><body><img src='p1.jpg'></body></html>", ""])
def test_fetch_does_not_keep_a_cut_off_body_when_the_exhibit_has_no_text(monkeypatch, exhibit):
    clock = _FakeClock()
    monkeypatch.setattr("tape.edgar._monotonic", clock)
    _mock_filing(respx)
    respx.get(DOC).respond(200, text=exhibit)
    respx.get(BODY).side_effect = lambda request: httpx.Response(200, content=_slow_exhibit(clock, "Item 5.02 " * 100))
    ref = FilingRef("0000000001-26-000101", "0000000001", "Example Corp", "8-K", INDEX)
    with pytest.raises(httpx.ReadTimeout, match=f"{BODY} took longer than 60s") as exc:
        Edgar("ua", per_second=1000).fetch(ref, max_chars=100_000)
    assert is_outage(exc.value)


@respx.mock
@pytest.mark.parametrize("status", [200, 503])
def test_an_index_page_or_error_body_that_trickles_in_hits_the_deadline_too(monkeypatch, status):
    clock = _FakeClock()
    monkeypatch.setattr("tape.edgar._monotonic", clock)
    monkeypatch.setattr("tape.edgar.time.sleep", lambda s: None)
    served: list = []
    route = respx.get(INDEX)
    route.side_effect = lambda request: httpx.Response(status, content=_trickle(clock, served))
    with pytest.raises(httpx.ReadTimeout):
        Edgar("ua", per_second=1000).get(INDEX)
    assert route.call_count == DEADLINE_ATTEMPTS
    assert len(served) <= DEADLINE_ATTEMPTS * 7


@respx.mock
def test_the_feed_is_retried_after_a_trickling_response(monkeypatch):
    clock = _FakeClock()
    monkeypatch.setattr("tape.edgar._monotonic", clock)
    monkeypatch.setattr("tape.edgar.time.sleep", lambda s: None)
    served: list = []
    route = respx.get(FEED_URL)
    route.side_effect = [
        httpx.Response(200, content=_trickle(clock, served)),
        httpx.Response(200, text="<feed xmlns='http://www.w3.org/2005/Atom'></feed>"),
    ]
    page = Edgar("ua", per_second=1000).latest_8k()
    assert page.refs == [] and not page.full
    assert route.call_count == 2
    assert len(served) <= 7
