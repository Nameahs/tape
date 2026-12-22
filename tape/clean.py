"""Turn filing HTML into compact text that fits Jev's input budget."""

from __future__ import annotations

import re
from collections.abc import Iterable

from bs4 import BeautifulSoup, NavigableString, PageElement, Tag

# Spaces, tabs and the Unicode space separators (NBSP, en/em/thin/hair spaces, narrow NBSP,
# ideographic space) all collapse to one ASCII space.
_WS = re.compile(r"[ \t\u00a0\u2000-\u200a\u202f\u205f\u3000]+")
# Invisible format characters carry no text: zero-width spaces and joiners, the word joiner and BOM,
# the soft hyphen, and the bidi marks, embeddings and isolates (ALM, LRM, RLM, LRE..RLO, LRI..PDI).
# Spacer paragraphs in Workiva filings hold nothing but one, and Word exports scatter soft hyphens
# and LRMs through headings. str.strip() doesn't treat them as blank, and the line-anchored item and
# boilerplate patterns don't see past them, so they go before anything else reads the text.
_ZERO_WIDTH = re.compile(r"[\u00ad\u061c\u200b-\u200f\u202a-\u202e\u2060\u2066-\u2069\ufeff]")
_BLANKS = re.compile(r"\n{3,}")
# 8-K item headings, e.g. "Item 5.02 Departure of Directors or Certain Officers".
# An item heading at the start of a line: "Item 5.02", or a combined one such as "Items 2.02 and
# 7.01", "Item 2.02, 7.01 & 9.01", "Item 2.02/7.01" or "Items 2.02; 7.01". The run of numbers
# stops at the first word that isn't a number or a joiner, so the heading's title text is never
# scanned. "Item", the number and the title are often separate inline elements spaced with CSS, so
# they can arrive with nothing between them ("Item5.02Departure of Directors"): only another digit
# after the number rules it out.
_NUM = r"\d\.\d{2}(?!\d)"
# Some filers write "Item No. 5.02" or "Items Nos. 2.02 and 7.01".
_ITEM_WORD = r"items?(?:\s*nos?\.?)?\s*"
_ITEM_RUN = re.compile(
    rf"^\s*{_ITEM_WORD}({_NUM}(?:\s*(?:[,;]\s*(?:and|&)?|and|&|/)\s*(?:{_ITEM_WORD})?{_NUM})*)",
    re.IGNORECASE | re.MULTILINE,
)
_ITEM_NUM = re.compile(_NUM)
# Section headings that start boilerplate which adds tokens without adding signal. A heading
# must stand alone on its line or end in a colon or dash ("Forward-Looking Statements: This
# release..."), so a sentence that merely opens with "Signature Aviation" or "Safe Harbor
# Financial" is kept.
#
# A heading that names forward-looking statements or the Act in full may also end in a period
# ("Forward-Looking Statements. This release..."), if it is capitalised: in a hard-wrapped plain-text
# filing a line can start with the end of a sentence ("...contains\n forward-looking statements.").
# The shorter headings may not.
_HYPHEN = r"[- \u2010\u2011]"  # Word writes "forward-looking" with a non-breaking hyphen
_FORWARD_LOOKING = (
    rf"forward{_HYPHEN}looking (?:and cautionary )?(?:statements?|information)(?: and (?:statements?|information))?"
)
_SAFE_HARBOR = r"[\"'\u201c\u2018]?safe harbor[\"'\u201d\u2019]?(?: statements?)?"
_NOTICE = (
    r"(?:(?:(?:cautionary |special )?(?:note|statement|language|disclosure|caution)s? "
    rf"(?:regarding|concerning|about|on) )?{_FORWARD_LOOKING}"
    rf"|{_SAFE_HARBOR} (?:under the (?:u\.?s\.? )?private securities litigation reform act(?: of 1995)?"
    rf"|for {_FORWARD_LOOKING}))"
)
_BOILERPLATE_START = re.compile(
    r"^[ \t]*(?:"
    rf"(?:{_NOTICE}|signatures?|cautionary (?:note|statement)s?|{_SAFE_HARBOR})[ \t]*(?:[:\-–—]|$)"
    rf"|(?-i:(?![a-z])){_NOTICE}[ \t]*\."
    r")",
    re.IGNORECASE | re.MULTILINE,
)
# Elements that start a new line. Everything else (a, b, i, span, font, ix:* ...) is inline and
# its text runs on with its neighbours, so a linked or bolded word stays inside its sentence.
_BLOCK_TAGS = frozenset({
    "address", "article", "aside", "blockquote", "body", "caption", "center", "dd", "div", "dl",
    "dt", "figcaption", "figure", "footer", "form", "h1", "h2", "h3", "h4", "h5", "h6", "header",
    "hr", "html", "li", "main", "nav", "ol", "p", "pre", "section", "table", "tbody", "td",
    "tfoot", "th", "thead", "tr", "ul",
})
_DISPLAY_NONE = re.compile(r"(?:^|[;\s])display\s*:\s*none\b", re.IGNORECASE)
_CELLS = ("td", "th")
# Cells that are only a currency sign or an opening paren belong to the value after them; cells
# that are only a closing paren or a percent sign belong to the value before them. Financial
# tables (Workiva, inline XBRL) put these in cells of their own.
_LEADS = frozenset("$€£¥(")
_TRAILS = frozenset(")%")
_CELL_SEP = " | "
# A superscript that is only a footnote marker: up to three digits or one letter, either bare or in
# parens, or a run of reference symbols. Ordinals ("10<sup>th</sup>") don't match and stay as they are.
_FOOTNOTE = re.compile(r"\(?([0-9]{1,3}|[A-Za-z])\)?|([*\u2020\u2021\u00a7]{1,3})")
# How far back from the budget a cut may move to end on a whole word. Further than this and the text
# is one long run (a URL, a table rule), where a hard cut loses less than giving the room away.
_CLIP_REACH = 40


def html_to_text(html: str) -> str:
    soup = BeautifulSoup(html, "html.parser")
    # The inline XBRL header (contexts, units, hidden facts) is never part of the rendered document.
    # Filing agents hide it in different ways (an inline style, a class from a <style> block, or not
    # at all), so drop it by name rather than by how it is hidden. html.parser lowercases tag names.
    # <head> itself is left alone: html.parser nests everything after an unclosed <head> inside it,
    # body included. The parts of a head that hold text (title, style, script) go by name.
    for title in soup("title"):
        _unnest(title)
    for tag in soup(["script", "style", "title", "meta", "ix:header"]):
        tag.decompose()
    # Other hidden content: an inline display:none (CSS allows space around the colon) or the hidden
    # attribute. Only these are seen here, since CSS rules from <style> blocks aren't applied.
    for tag in soup.find_all(style=_DISPLAY_NONE):
        tag.decompose()
    for tag in soup.find_all(hidden=True):
        tag.decompose()
    # Real HTML: a newline in the source is just whitespace, like a space. (A plain-text filing
    # has no block tags, and there the newlines are the only structure we get.)
    is_html = soup.find(_BLOCK_TAGS) is not None
    text = _ZERO_WIDTH.sub("", "".join(_text_pieces(soup, is_html)))
    lines = [_WS.sub(" ", line).strip() for line in text.splitlines()]
    text = "\n".join(line for line in lines if line)
    return _BLANKS.sub("\n\n", text).strip()


# Where markup starts inside a title's text: a tag, a closing tag or a comment.
_MARKUP = re.compile(r"<[A-Za-z/!]")


def _unnest(title: Tag) -> None:
    """Move the rest of the document back out of an unclosed <title>, to follow it.

    html.parser swallows everything after an unclosed <title>, body included. Depending on the
    Python version it either nests the following elements inside the title or, reading the title
    as raw text the way browsers do, keeps the rest of the document as one string. The title keeps
    only its own words, up to the first element or the first markup in its text.
    """
    contents = title.contents
    first = next((i for i, node in enumerate(contents) if isinstance(node, Tag)), None)
    if first is not None:
        tail = contents[first:]
        for node in tail:
            node.extract()
    else:
        text = title.get_text()
        m = _MARKUP.search(text)
        if m is None:
            return
        # Entities in the raw text were already decoded, so a literal "&lt;" in the swallowed
        # document comes back as "<"; the alternative is losing the document.
        title.string = text[: m.start()]
        tail = list(BeautifulSoup(text[m.start():], "html.parser").contents)
    anchor: PageElement = title
    for node in tail:
        anchor.insert_after(node)
        anchor = node


def _text_pieces(soup: Tag, is_html: bool, br: str = "\n") -> list[str]:
    """The text of `soup` (a document or one element) in one walk of the tree, with a newline
    around each block element and `br` for each <br>. A table row of plain cells comes out as one line
    (see `_flat_row`).

    The tree is read, never edited: bs4's insert/replace find a node by a linear scan of its
    parent's children, so editing a parent with thousands of block children is quadratic.
    """
    # The string types get_text() reads: text and CDATA, not comments, doctypes and the like.
    strings = soup.interesting_string_types or {NavigableString}
    pieces: list[str] = []
    # Each entry is (children still to visit, closing piece, inside <pre>). An explicit stack, so
    # deeply nested markup can't hit the recursion limit.
    stack = [(iter(soup.contents), "", False)]
    while stack:
        children, closing, in_pre = stack[-1]
        node = next(children, None)
        if node is None:
            stack.pop()
            pieces.append(closing)
            continue
        if isinstance(node, Tag):
            if node.name == "br":
                pieces.append(br)
            elif node.name == "sup" and (marker := _footnote_marker(node, pieces)) is not None:
                pieces.append(marker)
            elif is_html and node.name in _BLOCK_TAGS:
                row = _flat_row(node) if node.name == "tr" else None
                if row is not None:
                    pieces += ("\n", row, "\n")
                else:
                    pieces.append("\n")
                    stack.append((iter(node.contents), "\n", in_pre or node.name == "pre"))
            else:
                stack.append((iter(node.contents), "", in_pre))
        elif type(node) in strings:
            text = str(node)
            if is_html and not in_pre and type(node) is NavigableString and "\n" in text:
                text = text.replace("\r", " ").replace("\n", " ")
            pieces.append(text)
    return pieces


def _footnote_marker(sup: Tag, before: list[str]) -> str | None:
    """A superscript footnote marker that runs straight on from text, bracketed: "[2]", "[a]".

    <sup> is inline, so "$0.45<sup>2</sup>" would read "$0.452", the marker becoming another digit
    of the figure. None when the superscript isn't a bare marker or doesn't follow text directly,
    so it is read like any other inline element.
    """
    prev = next((p for p in reversed(before) if p), "")
    if not prev or prev[-1].isspace():
        return None
    m = _FOOTNOTE.fullmatch(_ZERO_WIDTH.sub("", sup.get_text()).strip())
    if m is None:
        return None
    return f"[{m.group(1) or m.group(2)}]"


def _flat_row(row: Tag) -> str | None:
    """A data row of a table as one line, its non-empty cells joined by " | ".

    Many filing agents wrap every cell's value in its own <p> or <div>, so a cell holding one paragraph
    counts as a plain cell. None for a row with no cells, or that lays out content rather than data: a cell
    with several paragraphs or a nested table, or block content in the row's only filled cell. That row
    is walked like any other element, so its paragraphs still come out one per line.
    """
    cells = row.find_all(_CELLS, recursive=False)
    if not cells:
        return None
    has_blocks = any(cell.find(_BLOCK_TAGS) is not None for cell in cells)
    # The one-cell test comes before any text is read: some filings wrap the whole document in such a table.
    if has_blocks and (len(cells) == 1 or any(cell.find("table") is not None for cell in cells)):
        return None
    texts = []
    for cell in cells:
        text = _cell_text(cell)
        if text is None:
            return None
        texts.append(text)
    if has_blocks and sum(1 for text in texts if text) < 2:
        return None
    return _join_cells(texts)


def _cell_text(cell: Tag) -> str | None:
    """The text of a cell on one line, or None if it holds more than one paragraph."""
    # Read with the same walk as the rest of the document rather than get_text(), which joins the
    # cell's strings with nothing between them: a <br> in a header ("Three Months Ended<br>March 31")
    # would glue the words on either side together. Reading <br> as a space leaves newlines only
    # around block elements (and inside <pre>), so each non-blank line is a paragraph.
    # A cell holding only a zero-width space is a spacer, like an empty one.
    text = _ZERO_WIDTH.sub("", "".join(_text_pieces(cell, is_html=True, br=" ")))
    lines = [line for line in (" ".join(raw.split()) for raw in text.split("\n")) if line]
    if len(lines) > 1:
        return None
    return lines[0] if lines else ""


def _join_cells(texts: Iterable[str]) -> str:
    parts: list[str] = []
    glue_next = False
    for text in texts:
        compact = "".join(text.split())
        if not compact:  # spacer cell
            continue
        # A cell can hold two signs split by a space ("$&nbsp;(" or ")&nbsp;%"). Test it with the
        # space removed and glue it without the space, so the value reads $(1,234), not $ ( | 1,234.
        if set(compact) <= _LEADS | _TRAILS:
            text = compact
        if parts and (glue_next or set(text) <= _TRAILS):
            parts[-1] += text
        else:
            parts.append(text)
        glue_next = set(text) <= _LEADS
    return _CELL_SEP.join(parts)


def drop_boilerplate(text: str) -> str:
    """Drop the signature block and safe-harbor sections.

    A signature block ends the document. A safe-harbor notice only ends its own Item: a body can carry one
    under Item 7.01 and go on to announce a resignation under Item 5.02, so the text resumes at the next
    item heading. With no later heading (every press release), the notice runs to the end.
    """
    kept: list[str] = []
    pos = 0
    for m in _BOILERPLATE_START.finditer(text):
        # Only cut where the boilerplate starts after some real content. A notice at the very top
        # (press releases often open with one) is skipped, not treated as the end of the search.
        # A heading before `pos` is inside a section already dropped.
        if m.start() <= 80 or m.start() < pos:
            continue
        kept.append(text[pos : m.start()].strip())
        following = None if _is_signature(m) else _next_item(text, m.end())
        if following is None:
            return "\n".join(kept)
        pos = following
    if not kept:
        return text
    kept.append(text[pos:].strip())
    return "\n".join(kept)


def _is_signature(heading: re.Match[str]) -> bool:
    return heading.group().strip().lower().startswith("signature")


def _next_item(text: str, start: int) -> int | None:
    """Where the first item heading after `start` begins, or None if the signature block comes first."""
    item = _ITEM_RUN.search(text, start)
    if item is None:
        return None
    if any(_is_signature(m) for m in _BOILERPLATE_START.finditer(text, start, item.start())):
        return None
    return item.start()


def items_in(text: str) -> list[str]:
    seen: list[str] = []
    for run in _ITEM_RUN.finditer(text):
        for number in _ITEM_NUM.findall(run.group(1)):
            if number not in seen:
                seen.append(number)
    return seen


def exhibit_label(exhibit_type: str | None) -> str:
    """The heading for the exhibit in the state text, named after its document type (EX-99.2 ->
    EXHIBIT 99.2). Only EX-99.1 is called a press release: Jev reads the label, and calling an
    investor deck or a shareholder letter a press release suggests a results announcement.
    """
    kind = (exhibit_type or "EX-99.1").strip().upper()
    number = kind.removeprefix("EX-")
    if number in ("99.1", "99.01"):
        return "EXHIBIT 99.1 (press release)"
    return f"EXHIBIT {number}"


def build_state_text(main_html: str, exhibit_html: str | None, max_chars: int,
                     exhibit_type: str | None = None) -> str:
    """The 8-K body first (it says what happened), then the exhibit, usually the press release (it
    says how much). `exhibit_type` is the exhibit's document type from the index; None means EX-99.1.
    """
    exhibit_text = html_to_text(exhibit_html) if exhibit_html else None
    return state_text(html_to_text(main_html), exhibit_text, max_chars, exhibit_type)


def state_text(main_text: str, exhibit_text: str | None, max_chars: int,
               exhibit_type: str | None = None) -> str:
    """`build_state_text` for documents already converted with `html_to_text`.

    For callers that need the body's text for something else too (its item headings), so a
    multi-MB body isn't parsed twice.
    """
    main = drop_boilerplate(main_text)
    exhibit = drop_boilerplate(exhibit_text) if exhibit_text else ""
    if exhibit:  # a label with nothing under it would make an empty filing look non-empty
        exhibit = exhibit_label(exhibit_type) + "\n" + exhibit
    # An empty body is left out rather than joined, or an exhibit-only filing would open with a blank line.
    text = "\n\n".join(p for p in (main, exhibit) if p)
    if len(text) <= max_chars:
        return text
    # The 8-K body gets at least two thirds of the budget, plus whatever a short (or missing)
    # exhibit leaves unused; the exhibit fills the rest.
    exhibit_room = len(exhibit) + 2 if exhibit else 0
    main_budget = min(len(main), max((max_chars * 2) // 3, max_chars - exhibit_room))
    head = _clip(main, main_budget)
    rest = max_chars - len(head) - (2 if head else 0)  # no separator when there is no body before it
    tail = _clip(exhibit, rest) if exhibit and rest > 0 else ""
    return (head + "\n\n" + tail).strip()[:max_chars]


# Stands in for "more of the document" when testing whether a cut reached the scored text. It has no
# spaces or newlines, so a part that ended exactly at its budget doesn't look like a clean word break.
_MORE = "x" * 64
# The same for a body, whose missing part may open another Item. drop_boilerplate resumes at one, so a body
# cut off inside a safe-harbor notice can have lost text that would be scored.
_MORE_ITEMS = f"\nItem 8.01 {_MORE}"


def cut_reaches_state_text(main_text: str, exhibit_text: str | None, max_chars: int,
                           exhibit_type: str | None = None, *, part: str) -> bool:
    """Whether more text at the end of `part` ("main" or "exhibit") would change `state_text`.

    A document cut off at the size cap or the download deadline only matters if the scored text
    reached its end. When the budget clipped it first (a multi-MB exhibit cut after a few hundred
    KB) or a signature block ended it, the full download would score exactly the same text.
    Checked by extending the part and comparing, so the clipping, the boilerplate cut and the way
    the body and exhibit share the budget stay in `state_text` alone.
    """
    if part not in ("main", "exhibit"):
        raise ValueError(f"part must be 'main' or 'exhibit', got {part!r}")
    text = state_text(main_text, exhibit_text, max_chars, exhibit_type)
    if part == "main":
        return any(state_text(main_text + more, exhibit_text, max_chars, exhibit_type) != text
                   for more in (_MORE, _MORE_ITEMS))
    return state_text(main_text, (exhibit_text or "") + _MORE, max_chars, exhibit_type) != text


def _clip(text: str, limit: int) -> str:
    """`text` cut to at most `limit` characters, ending on a whole word where one ends close enough.

    A slice ends wherever the budget runs out, often inside a figure: "$1,284,6" reads to Jev as a
    smaller number, not as missing text.
    """
    if len(text) <= limit:
        return text
    if limit <= 0:
        return ""
    if text[limit].isspace():  # the cut already falls between words
        return text[:limit].rstrip()
    cut = max(text.rfind(" ", 0, limit), text.rfind("\n", 0, limit))
    if cut > 0 and limit - cut <= _CLIP_REACH:
        return text[:cut].rstrip()
    return text[:limit]
