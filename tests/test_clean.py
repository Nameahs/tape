from pathlib import Path

import bs4.element
import pytest
from bs4 import BeautifulSoup

from tape.clean import (
    _unnest,
    build_state_text,
    cut_reaches_state_text,
    drop_boilerplate,
    exhibit_label,
    html_to_text,
    items_in,
    state_text,
)

FIX = Path(__file__).parent / "fixtures"


def test_html_to_text_drops_hidden_and_styles():
    text = html_to_text((FIX / "main_8k.htm").read_text())
    assert "hidden xbrl" not in text
    assert "p{}" not in text
    assert "Jane Doe notified the Board" in text


@pytest.mark.parametrize("html", [
    '<html><head><title>8-K</title><body><p>Item 5.02 Departure</p></body></html>',
    '<head><style>p{}</style><p>Item 5.02 Departure</p>',
    '<html><head><meta charset="utf-8"><link rel="x"><script>var a=1;</script>'
    '<p>Item 5.02 Departure</p></html>',
], ids=["unclosed-with-body", "unclosed-no-body", "unclosed-meta-link-script"])
def test_html_to_text_keeps_the_body_after_an_unclosed_head(html):
    assert html_to_text(html) == "Item 5.02 Departure"


@pytest.mark.parametrize("hidden", [
    '<div style="display:none">SECRET</div>',
    '<div style="display : none">SECRET</div>',
    '<div style="DISPLAY:\tNONE">SECRET</div>',
    '<div style="color:red; display : none !important">SECRET</div>',
    '<div style="color:red;display:none">SECRET</div>',
    "<div hidden>SECRET</div>",
    '<div hidden="hidden"><p>SECRET</p></div>',
    '<span hidden="">SECRET</span>',
], ids=["plain", "space-around-colon", "upper-tab", "in-longer-style", "no-space-after-semicolon",
        "hidden-bare", "hidden-valued", "hidden-empty"])
def test_html_to_text_drops_hidden_elements(hidden):
    assert html_to_text(hidden + "<p>Item 5.02 Departure</p>") == "Item 5.02 Departure"


@pytest.mark.parametrize("style", ["display:block", "display:inline-block", "mso-display:nonexistent"])
def test_html_to_text_keeps_elements_that_are_not_display_none(style):
    html = f'<div style="{style}">Item 5.02 Departure</div>'
    assert html_to_text(html) == "Item 5.02 Departure"


@pytest.mark.parametrize("html", [
    "<html><title>8-K<body><p>Item 5.02 Departure</p></body></html>",
    "<title>8-K<p>Item 5.02 Departure</p>",
    "<html><head><title>8-K</head><body><p>Item 5.02 Departure</p></body></html>",
], ids=["unclosed-with-body", "unclosed-no-body", "unclosed-in-closed-head"])
def test_html_to_text_keeps_the_body_after_an_unclosed_title(html):
    assert html_to_text(html) == "Item 5.02 Departure"


def test_html_to_text_keeps_document_order_after_an_unclosed_title():
    html = "<title>8-K<p>Item 5.02 Departure</p><p>Jane Doe resigned.</p><p>Item 9.01 Exhibits</p>"
    assert html_to_text(html) == "Item 5.02 Departure\nJane Doe resigned.\nItem 9.01 Exhibits"


def test_unnest_moves_elements_nested_in_a_title_back_out():
    # Python versions whose html.parser doesn't read <title> as raw text nest the rest of the
    # document inside it as elements instead.
    soup = BeautifulSoup("<html><title>8-K</title></html>", "html.parser")
    body = soup.new_tag("body")
    body.append(BeautifulSoup("<p>Item 5.02 Departure</p><p>Jane Doe resigned.</p>",
                              "html.parser"))
    soup.title.append(body)
    _unnest(soup.title)
    assert soup.title.get_text() == "8-K"
    assert soup.title.next_sibling is body
    assert body.get_text("\n") == "Item 5.02 Departure\nJane Doe resigned."


def test_html_to_text_keeps_nothing_from_a_well_formed_head():
    html = ('<html><head><title>8-K</title><meta charset="utf-8"><base href="/"><link rel="x">'
            '<style>p{}</style><script>var a=1;</script></head>'
            '<body><p>Item 5.02 Departure</p></body></html>')
    assert html_to_text(html) == "Item 5.02 Departure"


_IX_HEADER = (
    '<ix:header><ix:hidden>'
    '<ix:nonNumeric name="dei:EntityCentralIndexKey">0001234567</ix:nonNumeric></ix:hidden>'
    '<ix:resources><xbrli:context id="c1"><xbrli:entity><xbrli:identifier>0001234567</xbrli:identifier>'
    '</xbrli:entity><xbrli:period><xbrli:startDate>2026-12-01</xbrli:startDate></xbrli:period>'
    '</xbrli:context></ix:resources></ix:header>'
)


@pytest.mark.parametrize("wrapped", [
    f'<style>.h{{display:none}}</style><div class="h">{_IX_HEADER}</div>',  # hidden by a class
    _IX_HEADER,  # not hidden at all
    f'<DIV><IX:HEADER>{_IX_HEADER[len("<ix:header>"):-len("</ix:header>")]}</IX:HEADER></DIV>',  # upper case
], ids=["class-hidden", "unhidden", "upper-case"])
def test_html_to_text_drops_the_inline_xbrl_header_however_it_is_hidden(wrapped):
    text = html_to_text(f"<html><body>{wrapped}<p>Item 5.02 Departure of Directors</p></body></html>")
    assert text == "Item 5.02 Departure of Directors"


def test_html_to_text_keeps_inline_xbrl_facts_in_the_body():
    html = ('<html><body>' + _IX_HEADER + '<p>Revenue was '
            '<ix:nonFraction name="us-gaap:Revenues" contextRef="c1">12.5</ix:nonFraction> million.</p>'
            '</body></html>')
    assert html_to_text(html) == "Revenue was 12.5 million."


def test_items_in():
    text = html_to_text((FIX / "main_8k.htm").read_text())
    assert items_in(text) == ["5.02", "9.01"]


@pytest.mark.parametrize("heading, expected", [
    ("Items 2.02 and 7.01 Results of Operations and Financial Condition; Regulation FD Disclosure",
     ["2.02", "7.01"]),
    ("Items 2.02, 7.01 and 9.01 Results of Operations", ["2.02", "7.01", "9.01"]),
    ("ITEMS 2.02, 7.01, AND 9.01 RESULTS OF OPERATIONS", ["2.02", "7.01", "9.01"]),
    ("Item 2.02 and 9.01 Results of Operations and Financial Condition", ["2.02", "9.01"]),
    ("Item 5.02 & 5.07 Departure of Directors; Submission of Matters to a Vote", ["5.02", "5.07"]),
    ("Item 2.02 and Item 7.01 Results of Operations", ["2.02", "7.01"]),
    ("Item 2.02/7.01 Results of Operations", ["2.02", "7.01"]),
    ("Items 2.02 / 7.01 / 9.01 Results of Operations", ["2.02", "7.01", "9.01"]),
    ("Item 2.02/Item 7.01 Results of Operations", ["2.02", "7.01"]),
    ("Items 2.02; 7.01 Results of Operations", ["2.02", "7.01"]),
    ("Items 2.02; and 7.01 Results of Operations", ["2.02", "7.01"]),
    ("Item No. 5.02 Departure of Directors", ["5.02"]),
    ("ITEM NO. 5.02 DEPARTURE OF DIRECTORS", ["5.02"]),
    ("Item No 5.02 Departure of Directors", ["5.02"]),
    ("Items Nos. 2.02 and 7.01 Results of Operations", ["2.02", "7.01"]),
    ("Item No. 2.02 and Item No. 7.01 Results of Operations", ["2.02", "7.01"]),
])
def test_items_in_reads_every_number_in_a_combined_heading(heading, expected):
    assert items_in(heading) == expected


def test_items_in_stops_at_the_heading_title():
    # A number in the title text after the run of items is not an item.
    assert items_in("Items 7.01 and Regulation FD 2.02 Disclosure") == ["7.01"]
    assert items_in("Item 7.01 Regulation FD; 2.02 Results") == ["7.01"]
    assert items_in("Item 7.01 Regulation FD/2.02 Results") == ["7.01"]


@pytest.mark.parametrize("html, expected", [
    ("<p><b>Item 5.02</b><b>Departure of Directors</b></p>", ["5.02"]),
    ("<p><b>Item</b><b>5.02</b><b>Departure of Directors</b></p>", ["5.02"]),
    ("<p>Items 2.02 and 7.01<b>Regulation FD Disclosure</b></p>", ["2.02", "7.01"]),
    ("<p>Item 2.02 and Item<b>7.01</b><b>Regulation FD Disclosure</b></p>", ["2.02", "7.01"]),
])
def test_items_in_reads_headings_whose_parts_run_together(html, expected):
    assert items_in(html_to_text(html)) == expected


@pytest.mark.parametrize("line", [
    "Item 5.021 of the lease", "Item 15.02 of the lease", "Itemized 5.02 fees", "Item note 5.02 of the plan",
])
def test_items_in_ignores_numbers_that_are_not_item_codes(line):
    assert items_in(line) == []


def test_items_in_keeps_first_appearance_order_without_duplicates():
    text = "Items 7.01 and 2.02 Regulation FD\nbody\nItem 2.02 Results\nItem 9.01 Exhibits"
    assert items_in(text) == ["7.01", "2.02", "9.01"]


def test_items_in_ignores_an_item_mentioned_mid_sentence():
    text = "Item 8.01 Other Events\nAs disclosed under item 1.01 and 2.03 of our prior report, the loan closed."
    assert items_in(text) == ["8.01"]


def test_drop_boilerplate_cuts_signatures():
    text = drop_boilerplate(html_to_text((FIX / "main_8k.htm").read_text()))
    assert "SIGNATURES" not in text
    assert "interim Chief Executive Officer" in text


def test_drop_boilerplate_looks_past_a_heading_at_the_top():
    body = "Revenue grew 12 percent on strong demand in every segment. " * 3
    text = (
        "Forward-Looking Statements\nThis release contains forward-looking statements.\n"
        "Item 2.02 Results of Operations and Financial Condition\n" + body
        + "\nSIGNATURES\nPursuant to the requirements of the Securities Exchange Act of 1934"
    )
    out = drop_boilerplate(text)
    assert "SIGNATURES" not in out and "Pursuant" not in out
    assert out.startswith("Forward-Looking Statements") and out.endswith("every segment.")


def test_drop_boilerplate_leaves_short_text_alone():
    assert drop_boilerplate("Signatures\nshort") == "Signatures\nshort"


LEAD = "Item 1.01 Entry into a Material Definitive Agreement with a counterparty described below.\n"


@pytest.mark.parametrize("line", [
    "Signature Aviation agreed to buy the company for $4.6 billion in cash.",
    "Signatures from 40% of holders were received, above the 25% needed to call a meeting.",
    "Safe Harbor Financial will serve 400 new clients under the agreement.",
    "Safe harbor provisions of the agreement cap the buyer's indemnity at $50 million.",
    "Cautionary notes issued by the lender were withdrawn on October 1.",
    "Forward-looking statements were not updated after the merger closed.",
    "Forward-looking information and statements of the target were reviewed by the board.",
    "forward-looking statements. The buyer will pay $4.6 billion in cash.",  # a hard-wrapped sentence's end
    "Disclosure regarding forward-looking statements was removed from the agreement.",
    "\u201cSafe Harbor\u201d provisions of the agreement cap the buyer's indemnity at $50 million.",
    "Safe Harbor. The parties agreed to that name for the combined company.",
])
def test_drop_boilerplate_keeps_sentences_that_open_with_a_heading_word(line):
    text = LEAD + line + "\nThe deal is expected to close in the first quarter."
    assert drop_boilerplate(text) == text


@pytest.mark.parametrize("heading", [
    "SIGNATURES",
    "Signature:",
    "Forward-Looking Statements",
    "Forward-Looking Statements: This release contains statements about future results.",
    "FORWARD LOOKING INFORMATION",
    "Cautionary Note Regarding Forward-Looking Statements",
    "Special Note About Forward-Looking Statements",
    "Cautionary Statement — this release contains projections.",
    "Safe Harbor Statement",
    "Safe Harbor Statement under the Private Securities Litigation Reform Act of 1995",
    "Safe Harbor for Forward-Looking Statements",
    "Forward-Looking Statements. This release contains statements about future results.",
    "Forward\u2011Looking Statements",
    "Forward-Looking and Cautionary Statements",
    "Cautionary Statement Regarding Forward-Looking Information and Statements",
    "Caution Concerning Forward-Looking Statements",
    "Disclosure Regarding Forward-Looking Statements",
    "Cautionary Language Regarding Forward-Looking Statements.",
    "\u201cSafe Harbor\u201d Statement",
    '"Safe Harbor" Statement under the Private Securities Litigation Reform Act of 1995: This release...',
    "Safe Harbor Statement under the U.S. Private Securities Litigation Reform Act of 1995. This release...",
])
def test_drop_boilerplate_cuts_at_section_headings(heading):
    text = LEAD + "The buyer will pay $4.6 billion in cash.\n" + heading + "\nRisks include..."
    assert drop_boilerplate(text) == LEAD + "The buyer will pay $4.6 billion in cash."


RESIGNATION = "Item 5.02 Departure of Directors or Certain Officers.\nThe CEO resigned effective immediately."


@pytest.mark.parametrize("heading", [
    "Forward-Looking Statements",
    "Cautionary Note Regarding Forward-Looking Statements",
    "Safe Harbor Statement: this report contains projections.",
])
def test_drop_boilerplate_resumes_at_the_item_after_a_safe_harbor_notice(heading):
    text = LEAD + heading + "\nActual results may differ.\n" + RESIGNATION + "\nSIGNATURES\nPursuant to..."
    assert drop_boilerplate(text) == LEAD + RESIGNATION


def test_drop_boilerplate_resumes_at_an_item_heading_that_runs_into_its_title():
    resignation = "Item 5.02Departure of Directors or Certain Officers.\nThe CEO resigned effective immediately."
    text = LEAD + "Forward-Looking Statements\nActual results may differ.\n" + resignation
    assert drop_boilerplate(text) == LEAD + resignation


def test_drop_boilerplate_resumes_at_an_item_no_heading():
    resignation = "Item No. 5.02 Departure of Directors or Certain Officers.\nThe CEO resigned effective immediately."
    text = LEAD + "Forward-Looking Statements\nActual results may differ.\n" + resignation
    assert drop_boilerplate(text) == LEAD + resignation


def test_drop_boilerplate_drops_a_notice_under_each_item():
    notice = "\nForward-Looking Statements\nActual results may differ.\n"
    text = LEAD + notice + RESIGNATION + notice + "Item 9.01 Exhibits." + notice
    assert drop_boilerplate(text) == LEAD + RESIGNATION + "\nItem 9.01 Exhibits."


def test_drop_boilerplate_drops_two_headings_in_a_row_as_one_section():
    text = (LEAD + "Safe Harbor Statement\nActual results may differ.\nForward-Looking Statements\n"
            "Words such as may and will.\n" + RESIGNATION)
    assert drop_boilerplate(text) == LEAD + RESIGNATION


def test_drop_boilerplate_never_resumes_past_the_signature_block():
    # An exhibit index after the signatures can name items; none of it is the filing's own text.
    tail = "\nSIGNATURES\nPursuant to...\nItem 9.01 Exhibit index"
    assert drop_boilerplate(LEAD + tail) == LEAD.strip()
    assert drop_boilerplate(LEAD + "Forward-Looking Statements\nRisks include..." + tail) == LEAD.strip()


def test_state_text_includes_exhibit_and_respects_budget():
    main = (FIX / "main_8k.htm").read_text()
    ex = (FIX / "ex991.htm").read_text()
    full = build_state_text(main, ex, max_chars=100_000)
    assert "EXHIBIT 99.1" in full and "withdrew its full-year guidance" in full
    assert "risks" not in full  # forward-looking boilerplate trimmed
    short = build_state_text(main, ex, max_chars=300)
    assert len(short) <= 300
    assert short.startswith("UNITED STATES")



@pytest.mark.parametrize("max_chars", [100_000, 2000, 300])
@pytest.mark.parametrize("exhibit_type", [None, "EX-99.2"])
def test_state_text_from_converted_text_matches_build_state_text(max_chars, exhibit_type):
    main = (FIX / "main_8k.htm").read_text()
    ex = (FIX / "ex991.htm").read_text()
    expected = build_state_text(main, ex, max_chars, exhibit_type)
    assert state_text(html_to_text(main), html_to_text(ex), max_chars, exhibit_type) == expected
    assert state_text(html_to_text(main), None, max_chars) == build_state_text(main, None, max_chars)

@pytest.mark.parametrize(("exhibit_type", "label"), [
    (None, "EXHIBIT 99.1 (press release)"),
    ("EX-99.1", "EXHIBIT 99.1 (press release)"),
    ("EX-99.01", "EXHIBIT 99.1 (press release)"),
    ("EX-99.2", "EXHIBIT 99.2"),
    ("EX-99", "EXHIBIT 99"),
    (" ex-99.3 ", "EXHIBIT 99.3"),
])
def test_exhibit_label_names_the_document_type(exhibit_type, label):
    assert exhibit_label(exhibit_type) == label


def test_state_text_labels_a_non_press_release_exhibit_by_its_type():
    text = build_state_text(_page("Item 7.01 Regulation FD."), _page("Investor presentation."), 1000, "EX-99.2")
    assert text == "Item 7.01 Regulation FD.\n\nEXHIBIT 99.2\nInvestor presentation."
    assert "press release" not in text


def test_empty_exhibit_adds_no_label():
    assert build_state_text("<p>Item 8.01 Other Events.</p>", "<html><body></body></html>", 1000) == (
        "Item 8.01 Other Events."
    )
    assert build_state_text("", "<html><img src='scan.jpg'></html>", 1000) == ""


def _page(body: str) -> str:
    return f"<html><body><p>{body}</p></body></html>"


def test_state_text_uses_whole_budget_without_exhibit():
    main = _page("Item 5.02 " + "word " * 400)
    text = build_state_text(main, None, max_chars=600)
    assert len(text) >= 590


def test_state_text_gives_body_the_room_a_short_exhibit_leaves():
    main = _page("Item 1.01 " + "word " * 400)
    ex = _page("Short press release.")
    text = build_state_text(main, ex, max_chars=600)
    assert len(text) <= 600
    assert text.endswith("Short press release.")
    assert len(text) >= 590


def test_inline_tags_stay_inside_their_sentence():
    html = (
        "<p>The merger closed after the company obtained all required shareholder "
        '<a href="#">signatures</a> and regulatory approvals.</p>'
        "<p>Revenue rose 40% to $5 billion, and guidance was raised.</p>"
    )
    text = drop_boilerplate(html_to_text(html))
    assert "shareholder signatures and regulatory approvals." in text
    assert "Revenue rose 40% to $5 billion" in text


@pytest.mark.parametrize("wrap", ["<p>{}</p>", "<div>{}</div>", "<p><b>{}</b></p>", "<br>{}<br>"])
def test_a_signatures_heading_on_its_own_still_cuts(wrap):
    html = (
        "<p>Item 5.02 Departure of Directors. Jane Doe notified the Board of her resignation "
        "effective immediately.</p>" + wrap.format("SIGNATURES") +
        "<p>Pursuant to the requirements of the Securities Exchange Act of 1934...</p>"
    )
    text = drop_boilerplate(html_to_text(html))
    assert text.endswith("effective immediately.")


def test_inline_xbrl_spans_join_into_one_line():
    html = (
        '<div><span style="font-family:Times">Net sales were </span>'
        '<ix:nonFraction name="us-gaap:Revenues" scale="6">412.5</ix:nonFraction>'
        '<span> million, up </span><span>12%</span><span>.</span></div>'
        "<div><span>Second paragraph.</span></div>"
    )
    assert html_to_text(html) == "Net sales were 412.5 million, up 12%.\nSecond paragraph."


def test_source_newlines_inside_a_paragraph_are_spaces():
    html = "<p>The Board approved\nthe plan on\r\nMarch 3.</p><p>Next.</p>"
    assert html_to_text(html) == "The Board approved the plan on March 3.\nNext."


def test_table_rows_and_list_items_stay_on_separate_lines():
    html = (
        "<table><tr><td>Revenue</td><td>$5.0</td></tr><tr><td>Costs</td><td>$3.0</td></tr></table>"
        "<ul><li>First</li><li>Second</li></ul>"
    )
    assert html_to_text(html).splitlines() == ["Revenue | $5.0", "Costs | $3.0", "First", "Second"]


def test_income_statement_row_keeps_labels_and_periods_in_order():
    html = (
        "<p>Results:</p><table>"
        "<tr><th></th><th>Q3 2026</th><th></th><th>Q3 2025</th></tr>"
        "<tr><td>Revenue</td><td>$</td><td>412.5</td><td>&#160;</td><td>$</td><td>368.1</td></tr>"
        "<tr><td>Net income (loss)</td><td>$</td><td><b>51.2</b></td><td></td><td>$</td><td>(4.7</td><td>)</td></tr>"
        "<tr><td>Gross margin</td><td>41.0</td><td>%</td><td></td><td>38.2</td><td>%</td></tr>"
        "</table>"
    )
    assert html_to_text(html).splitlines() == [
        "Results:",
        "Q3 2026 | Q3 2025",
        "Revenue | $412.5 | $368.1",
        "Net income (loss) | $51.2 | $(4.7)",
        "Gross margin | 41.0% | 38.2%",
    ]


def test_a_cell_of_two_lead_signs_split_by_a_space_is_glued_to_the_value():
    html = (
        "<table><tr><td>Net loss</td><td>$&nbsp;(</td><td>1,234</td><td>)</td></tr>"
        "<tr><td>Other</td><td>\u20ac (</td><td>56</td><td>)</td></tr></table>"
    )
    assert html_to_text(html).splitlines() == ["Net loss | $(1,234)", "Other | \u20ac(56)"]


def test_a_cell_of_two_trail_signs_split_by_a_space_is_glued_to_the_value():
    html = "<table><tr><td>Margin</td><td>(2.1</td><td>)&nbsp;%</td><td>3.0</td></tr></table>"
    assert html_to_text(html) == "Margin | (2.1)% | 3.0"


def test_a_cell_holding_a_sign_and_a_value_is_not_treated_as_a_sign():
    html = "<table><tr><td>Cash</td><td>$ 5</td><td>12</td><td>% 7</td></tr></table>"
    assert html_to_text(html) == "Cash | $ 5 | 12 | % 7"


def test_spacer_rows_and_cells_are_dropped():
    html = "<table><tr><td>&#160;</td><td></td></tr><tr><td>A</td><td> </td><td>B</td></tr></table>"
    assert html_to_text(html) == "A | B"


def test_source_newlines_inside_a_cell_are_spaces():
    html = "<table><tr><td>Diluted earnings\nper share</td><td>$1.02</td></tr></table>"
    assert html_to_text(html) == "Diluted earnings per share | $1.02"


@pytest.mark.parametrize("br", ["<br>", "<br/>", "<BR />"])
def test_a_line_break_inside_a_cell_separates_its_words(br):
    html = (
        f"<table><tr><td>Three Months Ended{br}March 31, 2026</td><td>Six Months{br}Ended</td></tr>"
        f"<tr><td>Revenue{br}</td><td>{br}$412.5</td></tr></table>"
    )
    assert html_to_text(html).splitlines() == [
        "Three Months Ended March 31, 2026 | Six Months Ended",
        "Revenue | $412.5",
    ]


def test_inline_markup_inside_a_cell_still_reads_as_one_word():
    html = "<table><tr><td>Net sales</td><td>$<span>1</span>,<b>284</b></td></tr></table>"
    assert html_to_text(html) == "Net sales | $1,284"


@pytest.mark.parametrize(("html", "expected"), [
    ("<p>diluted EPS of $0.45<sup>2</sup> for the quarter</p>", "diluted EPS of $0.45[2] for the quarter"),
    ("<p>Adjusted EBITDA<sup>(1)</sup> rose</p>", "Adjusted EBITDA[1] rose"),
    ("<p>Revenue of $5.0 billion<sup>*</sup></p>", "Revenue of $5.0 billion[*]"),
    ("<p>Margin of 41%<sup>\u2020\u2020</sup></p>", "Margin of 41%[\u2020\u2020]"),
    ("<p>Net sales $412.5<sup><span>3</span></sup>.</p>", "Net sales $412.5[3]."),
    # A unit exponent can't be told from a marker; "m[2]" still can't be misread as a figure.
    ("<p>area of 40 m<sup>2</sup></p>", "area of 40 m[2]"),
])
def test_a_footnote_marker_after_text_is_bracketed(html, expected):
    assert html_to_text(html) == expected


def test_a_footnote_marker_in_a_table_cell_is_bracketed():
    html = "<table><tr><td>Revenue</td><td>$1,284<sup>(a)</sup></td></tr></table>"
    assert html_to_text(html) == "Revenue | $1,284[a]"


@pytest.mark.parametrize(("html", "expected"), [
    ("<p>the 10<sup>th</sup> anniversary</p>", "the 10th anniversary"),  # an ordinal, not a marker
    ("<p>see note <sup>4</sup></p>", "see note 4"),  # already separated by a space
    ("<p><sup>1</sup> Non-GAAP measure.</p>", "1 Non-GAAP measure."),  # opens the footnote itself
    ("<p>x<sup>1234</sup></p>", "x1234"),  # too long for a marker
])
def test_other_superscripts_read_as_plain_inline_text(html, expected):
    assert html_to_text(html) == expected


def test_layout_table_keeps_paragraphs_on_their_own_lines():
    html = (
        "<table><tr><td><p>First paragraph of the release.</p><p>Second paragraph.</p></td>"
        "<td><div>Sidebar note.</div></td></tr></table>"
    )
    assert html_to_text(html).splitlines() == [
        "First paragraph of the release.", "Second paragraph.", "Sidebar note.",
    ]


@pytest.mark.parametrize("tag", ["p", "div"])
def test_cells_that_wrap_their_value_in_a_paragraph_stay_on_one_line(tag):
    def row(*cells):
        return "<tr>" + "".join(f"<td>\n<{tag} style='margin:0'>{c}</{tag}>\n</td>" for c in cells) + "</tr>"

    html = (
        "<table>" + row("", "Three Months Ended<br>March 31, 2026", "&nbsp;", "2025")
        + row("Revenue", "$", "412.5", "&nbsp;", "$", "368.1")
        + row("Net loss", "$", "(4.7", ")", "&#8203;", "&mdash;") + "</table>"
    )
    assert html_to_text(html) == (
        "Three Months Ended March 31, 2026 | 2025\n"
        "Revenue | $412.5 | $368.1\n"
        "Net loss | $(4.7) | \u2014"
    )


def test_a_row_mixing_plain_and_paragraph_cells_stays_on_one_line():
    html = "<table><tr><td>Revenue</td><td><p>$</p></td><td>412.5</td></tr></table>"
    assert html_to_text(html) == "Revenue | $412.5"


def test_an_item_heading_split_over_paragraph_cells_is_still_found():
    html = "<table><tr><td><p>Item 5.02</p></td><td><p>Departure of Directors</p></td></tr></table>"
    text = html_to_text(html)
    assert text == "Item 5.02 | Departure of Directors"
    assert items_in(text) == ["5.02"]


@pytest.mark.parametrize("cells", ["<td>{}</td>", "<td>&nbsp;</td><td>{}</td><td><p></p></td>"])
def test_a_row_with_one_filled_cell_keeps_the_line_breaks_of_its_paragraph(cells):
    # A layout table around a signature block: joined to one line, the heading would no longer stand alone.
    html = "<table><tr>" + cells.format("<p>SIGNATURES<br>Pursuant to the requirements</p>") + "</tr></table>"
    assert html_to_text(html) == "SIGNATURES\nPursuant to the requirements"


def test_row_holding_a_nested_table_keeps_the_inner_rows():
    html = (
        "<table><tr><td>Outer</td><td>"
        "<table><tr><td>Revenue</td><td>$5.0</td></tr></table>"
        "</td></tr></table>"
    )
    assert html_to_text(html).splitlines() == ["Outer", "Revenue | $5.0"]


def test_plain_text_filing_keeps_its_lines():
    txt = "ITEM 8.01 OTHER EVENTS\n\nThe company announced a dividend.\nSIGNATURES\nBy: /s/ CFO"
    assert html_to_text(txt).splitlines() == [
        "ITEM 8.01 OTHER EVENTS", "The company announced a dividend.", "SIGNATURES", "By: /s/ CFO",
    ]


def test_html_comments_do_not_leak_into_text():
    assert html_to_text("<p>Kept<!-- a\nnote --> text.</p>") == "Kept text."


def test_zero_width_spacer_paragraphs_are_dropped():
    html = "<div><p>Revenue rose.</p><p>&#8203;</p><p>&#xFEFF;</p><p>Costs fell.</p></div>"
    assert html_to_text(html) == "Revenue rose.\nCosts fell."


def test_zero_width_characters_inside_a_word_are_removed():
    assert html_to_text("<p>Net\u200b sales\u2060 rose.</p>") == "Net sales rose."


@pytest.mark.parametrize("mark", ["\u200e", "\u200f", "\u061c", "\u202a", "\u202e", "\u2066", "\u2069"])
def test_directional_marks_before_an_item_heading_still_find_the_item(mark):
    assert items_in(html_to_text(f"<p>{mark}Item 5.02 Departure of Directors</p>")) == ["5.02"]


def test_soft_hyphen_inside_an_item_number_still_finds_the_item():
    assert items_in(html_to_text("<p>Item 5.&shy;02 Departure</p>")) == ["5.02"]


def test_signature_heading_behind_a_directional_mark_is_still_cut():
    html = "<p>" + "Revenue rose. " * 10 + "</p><p>&lrm;SIGNATURES</p><p>Jane Doe</p>"
    assert drop_boilerplate(html_to_text(html)) == ("Revenue rose. " * 10).strip()


def test_soft_hyphens_are_removed_so_words_come_out_whole():
    assert html_to_text("<p>an&shy;nounced a re\u00adstructuring</p>") == "announced a restructuring"


def test_a_line_of_only_directional_marks_is_blank():
    assert html_to_text("<p>Revenue rose.</p><p>&rlm;&lrm;</p><p>Costs fell.</p>") == "Revenue rose.\nCosts fell."


def test_unicode_spaces_collapse_to_one_space():
    html = "<p>Net\u2002sales\u2009rose\u202f12%\u3000in\u00a0\u2003Q3.</p>"
    assert html_to_text(html) == "Net sales rose 12% in Q3."


def test_zero_width_and_unicode_spaced_cells_flatten_like_plain_ones():
    html = (
        "<table><tr><td>Net sales</td><td>&#8203;</td><td>$</td>"
        "<td>&#8203;412.5</td><td>&#xFEFF;</td><td> %</td></tr></table>"
    )
    assert html_to_text(html) == "Net sales | $412.5%"


def test_pre_blocks_keep_their_source_lines():
    html = "<p>Intro\ntext.</p><pre>Line one\n  Line two\n\nLine three</pre><p>After.</p>"
    assert html_to_text(html).splitlines() == ["Intro text.", "Line one", "Line two", "Line three", "After."]


def test_br_breaks_a_line_in_html_and_plain_text():
    assert html_to_text("<p>Acme Corp.<br>Investor Relations<br/>(555) 010-0100</p>").splitlines() == [
        "Acme Corp.", "Investor Relations", "(555) 010-0100",
    ]
    assert html_to_text("Dividend declared<br>Payable May 1").splitlines() == [
        "Dividend declared", "Payable May 1",
    ]


def _sibling_heavy_doc(blocks: int) -> str:
    paras = "".join(f"<p>Paragraph {i} of the\nrelease.</p>" for i in range(blocks))
    rows = "".join(f"<tr><td>Item {i}</td><td>$</td><td>1,234</td><td>(56</td><td>)</td></tr>" for i in range(blocks))
    return f"<html><body>{paras}<table>{rows}</table><span style='display:none'>hidden</span></body></html>"


def test_html_to_text_does_not_scan_siblings_per_block(monkeypatch):
    # bs4 locates a node for insert/replace/extract with Tag.index, a linear scan of the parent's
    # children. Calling it once per block made big exhibits quadratic (a 4 MB filing took ~13 s),
    # so the number of scans must not grow with the document.
    calls = 0
    index = bs4.element.Tag.index

    def counting_index(self, element):
        nonlocal calls
        calls += 1
        return index(self, element)

    monkeypatch.setattr(bs4.element.Tag, "index", counting_index)
    counts = []
    for blocks in (100, 400):
        calls = 0
        text = html_to_text(_sibling_heavy_doc(blocks))
        counts.append(calls)
        assert text.splitlines()[-1] == f"Item {blocks - 1} | $1,234 | (56)"
    assert counts[0] == counts[1] <= 5


def test_html_to_text_handles_deep_nesting():
    html = "<div>" * 5000 + "<p>Deep.</p>" + "</div>" * 5000
    assert html_to_text(html) == "Deep."


def test_state_text_cut_ends_on_a_whole_figure():
    main = _page("Item 2.02 " + "filler " * 80 + "Net revenue was $1,284,615 thousand for the quarter.")
    for budget in range(560, 610):
        text = build_state_text(main, None, max_chars=budget)
        assert len(text) <= budget
        assert "$1,284,615" in text or "$1," not in text, budget
        assert text.split()[-1] in {"filler", "Net", "revenue", "was", "$1,284,615", "thousand", "for", "the"}


def test_state_text_cuts_exhibit_on_a_whole_word():
    main = _page("Item 8.01 Other Events.")
    ex = _page("The Board approved a repurchase of up to 250 million shares. " * 20)
    for budget in range(200, 260):
        text = build_state_text(main, ex, max_chars=budget)
        assert len(text) <= budget
        assert text.split()[-1] in set("The Board approved a repurchase of up to 250 million shares.".split())


def test_state_text_hard_cuts_a_long_unbroken_run():
    main = _page("Item 8.01 " + "x" * 2000)
    text = build_state_text(main, None, max_chars=600)
    assert len(text) == 600


def test_exhibit_only_filing_starts_at_the_exhibit_label():
    ex = _page("Acme reports record revenue.")
    assert build_state_text("", ex, 1000) == "EXHIBIT 99.1 (press release)\nAcme reports record revenue."


def test_exhibit_only_filing_over_budget_uses_the_whole_budget():
    ex = _page("Acme reports record revenue. " * 100)
    text = build_state_text("", ex, 300)
    assert text.startswith("EXHIBIT 99.1 (press release)\n")
    assert 290 <= len(text) <= 300


def test_a_cut_exhibit_the_budget_clipped_first_does_not_reach_the_state_text():
    main = "Item 2.02 Results of Operations. " * 20
    exhibit = "Record quarterly revenue. " * 4000  # ~100k characters before the cut
    assert not cut_reaches_state_text(main, exhibit, 12_000, part="exhibit")
    assert cut_reaches_state_text(main, exhibit, 12_000, part="main")  # the short body was used in full
    assert cut_reaches_state_text(main, exhibit, 1_000_000, part="exhibit")


def test_a_cut_body_reaches_the_state_text_only_when_it_was_used_in_full():
    exhibit = "Record quarterly revenue."
    assert not cut_reaches_state_text("Item 5.02 Departure. " * 2000, exhibit, 12_000, part="main")
    assert cut_reaches_state_text("Item 5.02 Departure.", exhibit, 12_000, part="main")


def test_a_longer_exhibit_that_would_take_room_from_the_body_reaches_the_state_text():
    # The body is clipped to the room the short exhibit leaves; a longer exhibit would take more of
    # the budget and change the body's share, not just its own text.
    main = "word " * 2400  # 12,000 characters
    exhibit = "row " * 500  # 2,000 characters
    text = state_text(main, exhibit, 12_000)
    assert text.count("row") == 500 and text.count("word") < 2400
    assert cut_reaches_state_text(main, exhibit, 12_000, part="exhibit")


def test_a_cut_after_the_signature_block_does_not_reach_the_state_text():
    exhibit = "Record quarterly revenue. " * 10 + "\nForward-Looking Statements\nThis release contains"
    assert drop_boilerplate(exhibit) != exhibit  # the safe-harbor section is dropped
    assert not cut_reaches_state_text("Item 2.02.", exhibit, 100_000, part="exhibit")


def test_a_body_cut_inside_a_safe_harbor_notice_may_have_lost_an_item():
    notice = LEAD + "Forward-Looking Statements\nThis report contains"
    assert cut_reaches_state_text(notice, "Record quarterly revenue.", 12_000, part="main")
    signed = LEAD + "SIGNATURES\nPursuant to the requirements"
    assert not cut_reaches_state_text(signed, "Record quarterly revenue.", 12_000, part="main")


def test_cut_reaches_state_text_rejects_an_unknown_part():
    with pytest.raises(ValueError, match="part"):
        cut_reaches_state_text("a", "b", 100, part="body")
