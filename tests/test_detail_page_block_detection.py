from src.parsers.job_parser import JobParser
from src.config.sites.base import SiteConfig, SiteSelectors

SELECTORS = SiteSelectors(
    card="ul.jobs-search__results-list li",
    title="h3.title",
    company="h4.company",
    description="div.description",
    block_indicator="div.authwall, form.sign-in-form",
)

CONFIG = SiteConfig(
    name="test-site",
    base_url="https://example.com",
    selectors=SELECTORS,
    url_builder=lambda q, l, p: "https://example.com",
)


def test_short_but_genuine_detail_page_is_not_flagged_as_blocked():
    # Regression test: before the fix, _looks_blocked() checked for the
    # LISTING page's `card` selector even on detail pages, which never
    # contain card elements — causing every short detail page to be
    # misclassified as blocked regardless of whether it had real content.
    html = """
    <html><body>
    <div class="description">Short but real job description text.</div>
    </body></html>
    """
    parser = JobParser(CONFIG)
    result = parser.parse_detail_page(html)
    assert result == "Short but real job description text."


def test_genuine_auth_wall_detail_page_still_detected():
    html = """
    <html><body><form class="sign-in-form">Please sign in</form></body></html>
    """
    parser = JobParser(CONFIG)
    result = parser.parse_detail_page(html)
    assert result == ""


def test_detail_page_with_no_description_and_no_block_indicator_returns_empty():
    html = "<html><body><p>Totally unrelated short content.</p></body></html>"
    parser = JobParser(CONFIG)
    result = parser.parse_detail_page(html)
    assert result == ""


def test_listing_page_block_detection_still_uses_card_selector():
    # Listing pages should still use the card-based heuristic — this
    # must keep working exactly as before for parse_listing_page.
    from src.exceptions import BlockedByWebsiteException
    short_no_cards_html = "<html><body><p>short</p></body></html>"
    parser = JobParser(CONFIG)
    try:
        parser.parse_listing_page(short_no_cards_html)
        assert False, "expected BlockedByWebsiteException"
    except BlockedByWebsiteException:
        pass


def test_long_detail_page_never_flagged_regardless_of_content():
    # Once a page clears MIN_PLAUSIBLE_PAGE_LENGTH, it's not blocked
    # (barring an explicit block_indicator match) — length alone is
    # enough signal, same as before this fix.
    filler = "<!-- padding --> " * 200
    html = f"<html><body>{filler}<div class='description'>Real content.</div></body></html>"
    parser = JobParser(CONFIG)
    result = parser.parse_detail_page(html)
    assert result == "Real content."
