from bs4 import BeautifulSoup

from src.parsers import JobParser
from src.config.sites.base import SiteConfig, SiteSelectors
from src.config.sites.linkedin import LINKEDIN_CONFIG
from src.exceptions import BlockedByWebsiteException


LINKEDIN_FIXTURE = """
<ul class="jobs-search__results-list">
<li>
    <h3 class="base-search-card__title">Backend Engineer</h3>
    <h4 class="base-search-card__subtitle">Acme Corp</h4>
    <span class="job-search-card__location">Bengaluru, India</span>
    <a class="base-card__full-link" href="https://www.linkedin.com/jobs/view/999">link</a>
</li>
</ul>
"""

# A synthetic SiteConfig standing in for any site that leans on
# CSS-in-JS class names (hashed, regenerated every build) with a
# company/location wrapper instead of stable per-field selectors.
# This is the hardest real-world shape the parser has to survive, so
# it's used as the stress-test fixture for the site-agnostic wrapper
# fallback heuristic — not tied to any specific job site.
CSS_IN_JS_SELECTORS = SiteSelectors(
    card="div.job_seen_beacon",
    title=["h3.jobTitle span", "h2.jobTitle span"],
    company=["span[data-testid='company-name']", "span.companyName"],
    location=["div[data-testid='text-location']", "div.companyLocation"],
    link=["h3.jobTitle a", "h2.jobTitle a"],
    snippet=["div.job-snippet"],
    description=["div#jobDescriptionText"],
    company_location_wrapper="div.company_location",
    block_indicator="form#captcha-form, #challenge-running",
)

CSS_IN_JS_CONFIG = SiteConfig(
    name="generic-css-in-js",
    base_url="https://example-jobs.test",
    selectors=CSS_IN_JS_SELECTORS,
    url_builder=lambda q, l, p: "https://example-jobs.test/jobs",
)

# Trimmed from a real-world job card with CSS-in-JS style blocks still
# in place — this is the actual structure the wrapper-fallback
# heuristic has to deal with. h3 (not h2) for title, company_location
# wrapper with generated CSS class names on inner elements (no stable
# data-testid in sight).
CSS_IN_JS_CARD_FIXTURE = """
<html><body>
<div class="job_seen_beacon">
  <h3 class="jobTitle css-1o1rnx9" tabindex="-1">
    <a class="jcs-JobTitle css-1baag51" data-jk="abc123"
       href="/rc/clk?jk=abc123" role="button">
      <span id="jobTitle-abc123" title="Data Analyst">Data Analyst</span>
    </a>
  </h3>
  <div class="company_location css-1lmuv2y">
    <style data-emotion="mosaic-provider-jobcards noise">.noise{block-size:48px;}</style>
    <div class="css-generated-1">
      <style data-emotion="mosaic-provider-jobcards inner">.inner{display:flex;}</style>
      <span class="css-generated-2">Acme Technologies Pvt Ltd</span>
    </div>
    <div class="css-generated-3">
      <div class="css-generated-4">Kolkata, West Bengal</div>
    </div>
  </div>
</div>
</body></html>
"""


def test_access_denied_page_raises_blocked_exception():
    # Tests the generic title-heuristic fallback: no block_indicator
    # element is present, detection must fall back to the page title.
    # Uses CSS_IN_JS_CONFIG because the heuristic is site-agnostic.
    access_denied_html = "<html><head><title>Access Denied</title></head><body>Access Denied</body></html>"

    parser = JobParser(CSS_IN_JS_CONFIG)

    try:
        parser.parse_listing_page(access_denied_html)
        assert False, "expected BlockedByWebsiteException"
    except BlockedByWebsiteException:
        pass


def test_genuine_no_results_page_returns_empty_list_not_blocked():
    # padded out to a realistic page size — real "no results" pages still
    # ship full site chrome (nav, footer, css/js), they're never tiny
    filler = "<!-- site chrome --> " * 200
    no_results_html = f"<html><body>{filler}<p>No jobs found for this search.</p></body></html>"

    parser = JobParser(CSS_IN_JS_CONFIG)
    jobs = parser.parse_listing_page(no_results_html)

    assert jobs == []


def test_linkedin_card_without_snippet_gets_fallback_description():
    parser = JobParser(LINKEDIN_CONFIG)
    jobs = parser.parse_listing_page(LINKEDIN_FIXTURE)

    assert len(jobs) == 1
    # no snippet selector on linkedin config, so this must come from the fallback
    assert "Backend Engineer" in jobs[0]["description"]
    assert len(jobs[0]["description"]) >= 10


def test_multi_selector_title_fallback():
    # synthetic config — tests the fallback chain on the title field
    # itself, independent of any particular site.
    selectors = SiteSelectors(
        card="div.card",
        title=["h2.title-that-does-not-exist", "h2.title"],
        company="span.company",
    )
    config = SiteConfig(
        name="synthetic",
        base_url="https://example.com",
        selectors=selectors,
        url_builder=lambda q, l, p: "https://example.com",
    )

    html = """
    <div class="card">
        <h2 class="title">Real Title</h2>
        <span class="company">Real Company</span>
    </div>
    """

    parser = JobParser(config)
    jobs = parser.parse_listing_page(html)

    assert len(jobs) == 1
    assert jobs[0]["title"] == "Real Title"


def test_css_in_js_card_extracts_all_fields_via_wrapper_heuristic():
    # Confirms the complete fix against a real-world CSS-in-JS card
    # structure: h3 title, company_location wrapper with generated
    # noise inside, no stable data-testid attributes — the wrapper
    # heuristic handles it.
    parser = JobParser(CSS_IN_JS_CONFIG)
    jobs = parser.parse_listing_page(CSS_IN_JS_CARD_FIXTURE)

    assert len(jobs) == 1, (
        f"expected 1 job, got {len(jobs)} — "
        "'malformed card' warning is still firing"
    )

    job = jobs[0]
    assert job["title"] == "Data Analyst"
    assert job["company"] == "Acme Technologies Pvt Ltd"
    assert job["location"] == "Kolkata, West Bengal"
    assert "example-jobs.test" in job["url"]
