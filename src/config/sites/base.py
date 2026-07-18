from dataclasses import dataclass, field
from typing import Callable, Optional, Union

from src.config.settings import settings

# A field can be one selector, or a list of fallback candidates tried
# in order until one matches. Sites that lean on hashed CSS-in-JS class
# names change those classes between builds, a single guessed selector
# breaks the moment that happens. A short fallback chain, ideally
# anchored on something stable like a data-testid attribute, survives
# a lot more of that churn.
SelectorField = Union[str, list, None]


@dataclass
class SiteSelectors:
    """
    CSS selectors for one job site. `card` is the repeating job-listing
    element, every other selector except `description` is resolved
    relative to that card. `description` is resolved on the detail page,
    not the listing page.
    """

    card: str
    title: SelectorField
    company: SelectorField
    location: SelectorField = None
    link: SelectorField = None
    snippet: SelectorField = None
    description: SelectorField = None

    # CHANGED: Freshness visibility — selector(s) for the on-card
    # relative-time text (e.g. "2 days ago", "Just posted"). Optional;
    # sites that don't expose this just leave it as None and
    # posted_at comes back empty.
    posted_at: SelectorField = None

    # If all named company/location selectors miss (common on sites
    # that use CSS-in-JS where child class names change every build),
    # the parser falls back to extracting the first two leaf text nodes
    # from this wrapper element instead. Needs to be a stable semantic
    # class, not a generated one. Set to None to disable the fallback.
    company_location_wrapper: Optional[str] = None

    # If this selector matches anything on a fetched page, we treat it
    # as a captcha/login-wall and stop instead of parsing garbage.
    block_indicator: Optional[str] = None

    def candidates(self, field_name: str) -> list:
        """
        Always returns a list, even for fields configured as a single
        string, so the parser has one code path regardless of how a
        given site happened to configure that field.
        """

        value = getattr(self, field_name, None)

        if value is None:
            return []

        if isinstance(value, str):
            return [value]

        return list(value)


@dataclass
class SiteConfig:
    """
    Everything the generic scraper + parser need to know about one
    job site. Adding a new source later means adding one of these,
    not a new scraper class.
    """

    name: str
    base_url: str
    selectors: SiteSelectors
    url_builder: Callable[[str, str, int], str]

    fetch_full_description: bool = True
    max_pages: int = field(default_factory=lambda: settings.MAX_PAGES_PER_SITE)
    request_delay: float = field(default_factory=lambda: settings.REQUEST_DELAY)

    def build_search_url(self, query: str, location: str, page: int) -> str:
        return self.url_builder(query, location, page)
