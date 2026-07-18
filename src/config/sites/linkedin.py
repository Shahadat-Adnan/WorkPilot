from urllib.parse import urlencode

from src.config.sites.base import SiteConfig, SiteSelectors


def build_linkedin_url(query: str, location: str, page: int) -> str:
    """
    This hits LinkedIn's public guest job search, no login. It pages
    with a `start` offset of 25 per page and is the first of the three
    to get rate-limited if you push past a couple of pages too fast.

    CHANGED: Freshness — f_TPR=r259200 restricts results to jobs
    posted in the last 3 days (259200 seconds), and sortBy=DD sorts
    newest-first within that window. Without these, LinkedIn defaults
    to relevance-based ranking with no date cutoff, which let
    weeks-old postings surface ahead of fresh ones.
    """

    params = {
        "keywords": query,
        "location": location,
        "start": (page - 1) * 25,
        "f_TPR": "r259200",
        "sortBy": "DD",
    }

    return f"https://www.linkedin.com/jobs/search?{urlencode(params)}"


LINKEDIN_CONFIG = SiteConfig(
    name="linkedin",
    base_url="https://www.linkedin.com",
    selectors=SiteSelectors(
        card="ul.jobs-search__results-list li",
        title="h3.base-search-card__title",
        company="h4.base-search-card__subtitle",
        location="span.job-search-card__location",
        # CHANGED: Freshness visibility — LinkedIn renders a <time>
        # element with the relative-time text (e.g. "2 days ago") on
        # a stable semantic class.
        posted_at="time.job-search-card__listdate",
        link="a.base-card__full-link",
        snippet=None,
        # Fallback chain, not a single selector: LinkedIn has used a
        # few different markup versions for the description container
        # over time, and this can't be verified live from here. Tried
        # in order, first match wins — see SiteSelectors.candidates().
        # The "show more" toggle on LinkedIn's own job pages is a CSS
        # max-height truncation, not a JS lazy-load, so the full text
        # is already present in the raw HTML Playwright captures —
        # no click/interaction needed to get the complete description.
        description=[
            "div.show-more-less-html__markup",
            "div.description__text",
            "section.description",
            "div.jobs-description__content",
        ],
        block_indicator="div.authwall, form.sign-in-form",
    ),
    url_builder=build_linkedin_url,
    # CHANGED: individual /jobs/view/<id> detail pages are generally
    # reachable without login when visited directly — unlike the
    # paginated /jobs/search listing endpoint, which is what actually
    # rate-limits and shows an auth wall fastest. If a specific detail
    # page does get blocked, _looks_blocked() + the PageLoadException
    # handling in _fetch_full_description() already fall back to the
    # listing-snippet description with no crash and no data loss —
    # this only adds an upside, it can't make things worse than before.
    fetch_full_description=True,
)
