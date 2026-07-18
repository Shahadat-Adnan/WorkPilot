import time
from pathlib import Path

from src.scrappers.base_scraper import BaseScraper
from src.config.sites.base import SiteConfig
from src.config.constants import RAW_DATA_DIR, MAX_JOBS_PER_ROLE
from src.config.settings import settings
from src.parsers.job_parser import JobParser
from src.exceptions import PageLoadException, BlockedByWebsiteException
from src.utils import ensure_directory
from src.utils.skills_extractor import extract_skills
from src.utils.salary_extractor import extract_salary


class JobSiteScraper(BaseScraper):
    """
    Config-driven scraper. One class handles every site in SITE_REGISTRY.
    Per-site behaviour comes entirely from the SiteConfig passed in.
    """

    def __init__(self, site_config: SiteConfig, parser: JobParser | None = None) -> None:
        super().__init__()
        self.site_config = site_config
        self.parser      = parser or JobParser(site_config)
        self._detail_dumped = False

    def scrape(self, query: str, location: str = "", max_pages: int | None = None) -> list[dict]:
        pages_to_visit = max_pages or self.site_config.max_pages
        collected: list[dict] = []

        for page_number in range(1, pages_to_visit + 1):
            if len(collected) >= MAX_JOBS_PER_ROLE:
                self.logger.info(
                    f"[{self.site_config.name}] reached {MAX_JOBS_PER_ROLE}-job cap "
                    f"for '{query}', stopping early."
                )
                break

            search_url = self.site_config.build_search_url(query, location, page_number)

            try:
                listing_html = self.fetch_page(search_url)
            except PageLoadException:
                self.logger.warning(f"[{self.site_config.name}] couldn't load page {page_number}.")
                break

            self._dump_raw_html(listing_html, page_number, label="page")

            try:
                previews = self.parser.parse_listing_page(listing_html)
            except BlockedByWebsiteException:
                self.logger.warning(f"[{self.site_config.name}] blocked on page {page_number}.")
                break

            if not previews:
                self.logger.info(f"[{self.site_config.name}] no listings on page {page_number}.")
                break

            for preview in previews:
                if len(collected) >= MAX_JOBS_PER_ROLE:
                    break
                collected.append(self._finalize_job(preview))

            time.sleep(self.site_config.request_delay)

        self.logger.info(f"[{self.site_config.name}] collected {len(collected)} jobs for '{query}'.")
        return collected

    def _finalize_job(self, preview: dict) -> dict:
        job          = dict(preview)
        job["source"] = self.site_config.name

        if self.site_config.fetch_full_description and preview.get("url"):
            full_description = self._fetch_full_description(preview["url"])
            if full_description:
                job["description"] = full_description

        description    = job.get("description", "")

        # Skills: extracted from the full description (when available)
        # or the card snippet (LinkedIn). Stored as list[str].
        job["skills"] = extract_skills(description)

        # Salary/CTC: regex extraction from description text.
        # Indian postings often embed CTC in the description rather than
        # a dedicated field. Returns None when not found.
        job["salary"] = extract_salary(description)

        return job

    def _fetch_full_description(self, detail_url: str) -> str:
        time.sleep(self.site_config.request_delay)

        description_candidates = self.site_config.selectors.candidates("description")
        wait_for = description_candidates[0] if description_candidates else None

        try:
            detail_html = self.fetch_page(detail_url, wait_for_selector=wait_for)
        except PageLoadException:
            self.logger.warning(f"[{self.site_config.name}] detail page failed, keeping snippet.")
            return ""

        if not self._detail_dumped:
            self._dump_raw_html(detail_html, page_number=0, label="detail")
            self._detail_dumped = True

        return self.parser.parse_detail_page(detail_html)

    def _dump_raw_html(self, html: str, page_number: int, label: str = "page") -> None:
        if not settings.SAVE_RAW_HTML:
            return

        ensure_directory(RAW_DATA_DIR)
        dump_path = Path(RAW_DATA_DIR) / f"{self.site_config.name}_{label}{page_number}.html"

        try:
            dump_path.write_text(html, encoding="utf-8")
        except OSError:
            self.logger.warning(f"[{self.site_config.name}] couldn't write HTML dump.")
