from urllib.parse import urljoin

from bs4 import BeautifulSoup
from bs4.element import Tag

from src.config.sites.base import SiteConfig
from src.exceptions import ParsingException, BlockedByWebsiteException
from src.utils import clean_text
from src.logging_system import get_logger

logger = get_logger(__name__)

# A job posting with no real text on it isn't worth keeping, this also
# protects JobSchema's min_length validation downstream from rejecting
# the entire record over a one-line snippet.
MIN_DESCRIPTION_LENGTH = 10


class JobParser:
    """
    Turns raw HTML into plain job dicts using whatever selectors the
    site's SiteConfig defines. Has no idea Playwright exists, it just
    takes a string of HTML and gives back data, so it's trivial to
    test against a saved fixture file instead of a live site.
    """

    def __init__(self, site_config: SiteConfig) -> None:
        self.site_config = site_config

    def parse_listing_page(self, html: str) -> list[dict]:
        soup = BeautifulSoup(html, "lxml")

        if self._looks_blocked(soup, page_type="listing"):
            raise BlockedByWebsiteException(
                f"{self.site_config.name} returned a captcha/login wall instead of results."
            )

        cards = soup.select(self.site_config.selectors.card)

        if not cards:
            return []

        previews = []

        for card in cards:
            try:
                previews.append(self._extract_preview(card))
            except ParsingException:
                logger.warning(f"[{self.site_config.name}] skipped a malformed job card.")
                continue

        return previews

    def parse_detail_page(self, html: str) -> str:
        """
        Pulls the full job description out of a detail page. Returns
        an empty string rather than raising if nothing matches, the
        caller already has the listing snippet as a fallback.
        """

        soup = BeautifulSoup(html, "lxml")

        if self._looks_blocked(soup, page_type="detail"):
            return ""

        for selector in self.site_config.selectors.candidates("description"):
            node = soup.select_one(selector)
            text = clean_text(node.get_text(" ")) if node else ""

            if text:
                return text

        return ""

    def _extract_preview(self, card: Tag) -> dict:
        selectors = self.site_config.selectors

        title = self._text(card, selectors, "title")
        company = self._text(card, selectors, "company")
        location = self._text(card, selectors, "location")

        # If either company or location is still missing after all named
        # selectors, try the wrapper heuristic. Only fills in what's
        # absent — doesn't touch fields already found above.
        if selectors.company_location_wrapper and (not company or not location):
            wrapper_company, wrapper_location = self._extract_from_wrapper(
                card,
                selectors.company_location_wrapper,
            )

            if not company:
                company = wrapper_company

            if not location:
                location = wrapper_location

        if not title or not company:
            raise ParsingException("Card is missing a title or company, skipping.")

        description = self._text(card, selectors, "snippet")

        # CHANGED: Freshness visibility — additive field, doesn't
        # affect title/company validation above. Empty string if the
        # site has no posted_at selector or the card doesn't match it.
        posted_at = self._text(card, selectors, "posted_at")

        return {
            "title": title,
            "company": company,
            "location": location or None,
            "url": self._resolve_link(card, selectors),
            "description": self._with_fallback_description(description, title, company),
            "posted_at": posted_at or None,
        }

    def _with_fallback_description(self, description: str, title: str, company: str) -> str:
        """
        Some sites (LinkedIn's guest search, mainly) don't expose a
        snippet at all, and we may not be fetching the detail page.
        Rather than dropping the job at validation, fall back to a
        short generated line so it still carries searchable content.
        """

        if len(description) >= MIN_DESCRIPTION_LENGTH:
            return description

        return f"{title} position at {company}. Full details available at the source listing."

    def _resolve_link(self, card: Tag, selectors) -> str:
        for selector in selectors.candidates("link"):
            node = card.select_one(selector)

            if node and node.get("href"):
                return urljoin(self.site_config.base_url, node["href"])

        return ""

    def _extract_from_wrapper(
        self,
        card: Tag,
        wrapper_selector: str,
    ) -> tuple[str, str]:
        """
        Last-resort company/location extraction for sites that wrap
        both fields in one stable container div, but use
        CSS-in-JS generated class names on the inner elements that
        change with every build.

        Strips <style>/<script> noise, then walks descendants looking
        for leaf nodes — elements with visible text but no child
        elements. Returns the first two distinct non-empty values as
        (company, location). Either may be an empty string if the
        wrapper is absent or doesn't contain enough text nodes.
        """

        wrapper = card.select_one(wrapper_selector)

        if not wrapper:
            return "", ""

        for noise_tag in wrapper.find_all(["style", "script"]):
            noise_tag.decompose()

        leaf_texts: list[str] = []

        for element in wrapper.find_all(True):
            meaningful_children = [
                child for child in element.children
                if hasattr(child, "name") and child.name
            ]

            if meaningful_children:
                continue

            text = clean_text(element.get_text(" "))

            if text and text not in leaf_texts:
                leaf_texts.append(text)

            if len(leaf_texts) >= 2:
                break

        company = leaf_texts[0] if leaf_texts else ""
        location = leaf_texts[1] if len(leaf_texts) > 1 else ""

        return company, location

    # Page sizes a real results page is never this small, a results
    # page has dozens of job cards worth of markup. Anything under this
    # is almost certainly a denial/challenge page, not real content.
    MIN_PLAUSIBLE_PAGE_LENGTH = 2000

    BLOCK_PAGE_TITLE_MARKERS = (
        "access denied",
        "just a moment",
        "are you a human",
        "unusual traffic",
        "verify you are",
        "blocked",
        "captcha",
    )

    def _looks_blocked(self, soup: BeautifulSoup, page_type: str = "listing") -> bool:
        """
        page_type distinguishes listing vs. detail pages because the
        "does this page have the content it should have" check needs
        a different selector for each — a real detail page will never
        contain listing `card` elements, so using that selector here
        would flag every genuine detail page as blocked once its HTML
        happens to be shorter than MIN_PLAUSIBLE_PAGE_LENGTH.
        """
        indicator = self.site_config.selectors.block_indicator

        if indicator and soup.select_one(indicator) is not None:
            return True

        page_title = soup.title.string.lower() if soup.title and soup.title.string else ""

        if any(marker in page_title for marker in self.BLOCK_PAGE_TITLE_MARKERS):
            return True

        page_length = len(str(soup))

        if page_length >= self.MIN_PLAUSIBLE_PAGE_LENGTH:
            return False

        if page_type == "detail":
            has_expected_content = any(
                soup.select_one(sel) is not None
                for sel in self.site_config.selectors.candidates("description")
            )
        else:
            has_expected_content = bool(soup.select(self.site_config.selectors.card))

        return not has_expected_content

    @staticmethod
    def _text(card: Tag, selectors, field_name: str) -> str:
        for selector in selectors.candidates(field_name):
            node = card.select_one(selector)
            text = clean_text(node.get_text(" ")) if node else ""

            if text:
                return text

        return ""
