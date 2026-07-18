from datetime import datetime

from src.config import SITE_REGISTRY, settings
from src.config.constants import TARGET_JOB_ROLES
from src.scrappers import JobSiteScraper
from src.parsers import job_to_text_block
from src.storage import StorageManager
from src.validators import JobValidator
from src.pipeline.deduplication import deduplicate_jobs
from src.exceptions import ScraperException, ValidationException
from src.logging_system import get_logger, reset_log_files

logger = get_logger(__name__)


class ScrapingPipeline:
    """
    The thing main.py actually calls. Scrapes every requested site,
    validates whatever came back, and hands the survivors off to
    StorageManager. One site failing outright (blocked, timed out,
    whatever) doesn't take the other sites down with it.
    """

    def __init__(self, site_names: list[str] | None = None, keep_archives: int | None = None) -> None:
        self.site_names = site_names or list(SITE_REGISTRY.keys())
        self.storage = StorageManager(keep_archives=keep_archives or settings.MAX_ARCHIVES_TO_KEEP)

    def run(self, query: str, location: str = "") -> list[dict]:
        # Clear logs at the top of every pipeline run so each cycle
        # gets its own clean log — whether called from main.py locally
        # or scripts/daily_scrape_sync.py on GitHub Actions.
        reset_log_files()

        raw_jobs: list[dict] = []

        for site_name in self.site_names:
            site_config = SITE_REGISTRY.get(site_name)

            if site_config is None:
                logger.warning(f"'{site_name}' isn't a known site, check SITE_REGISTRY. Skipping.")
                continue

            raw_jobs.extend(self._scrape_site(site_config, query, location))

        validated_jobs = self._validate(raw_jobs)
        deduplicated_jobs = deduplicate_jobs(validated_jobs)
        text_blocks = [job_to_text_block(job) for job in deduplicated_jobs]

        self.storage.persist(deduplicated_jobs, text_blocks)

        duplicates_dropped = len(validated_jobs) - len(deduplicated_jobs)

        logger.info(
            f"Pipeline run complete: {len(raw_jobs)} scraped, "
            f"{len(validated_jobs)} valid, {duplicates_dropped} duplicates dropped, "
            f"{len(deduplicated_jobs)} saved."
        )

        return deduplicated_jobs

    def run_all_roles(self, location: str = "") -> list[dict]:
        """
        Iterates through every role in TARGET_JOB_ROLES, scrapes each one
        against all configured sites, then validates, deduplicates, and
        persists the combined result in one shot.
        """

        # Clear logs at the top of every pipeline run so each cycle
        # gets its own clean log — whether called from main.py locally
        # or scripts/daily_scrape_sync.py on GitHub Actions.
        reset_log_files()

        all_raw: list[dict] = []

        for role in TARGET_JOB_ROLES:
            logger.info(f"Scraping role: '{role}' in '{location or 'All India'}'")

            for site_name in self.site_names:
                site_config = SITE_REGISTRY.get(site_name)

                if site_config is None:
                    logger.warning(f"'{site_name}' isn't a known site, check SITE_REGISTRY. Skipping.")
                    continue

                role_jobs = self._scrape_site(site_config, role, location)
                all_raw.extend(role_jobs)

                logger.info(
                    f"[{site_config.name}] '{role}': {len(role_jobs)} raw jobs collected."
                )

        validated_jobs = self._validate(all_raw)
        deduplicated_jobs = deduplicate_jobs(validated_jobs)
        text_blocks = [job_to_text_block(job) for job in deduplicated_jobs]

        self.storage.persist(deduplicated_jobs, text_blocks)

        duplicates_dropped = len(validated_jobs) - len(deduplicated_jobs)

        logger.info(
            f"Full role sweep complete: {len(TARGET_JOB_ROLES)} roles, "
            f"{len(all_raw)} scraped, {len(validated_jobs)} valid, "
            f"{duplicates_dropped} duplicates dropped, {len(deduplicated_jobs)} saved."
        )

        return deduplicated_jobs

    def _scrape_site(self, site_config, query: str, location: str) -> list[dict]:
        try:
            with JobSiteScraper(site_config) as scraper:
                jobs = scraper.scrape(query, location)

            return jobs

        except ScraperException:
            logger.exception(f"[{site_config.name}] failed outright, continuing with the remaining sites.")
            return []

    def _validate(self, raw_jobs: list[dict]) -> list[dict]:
        validated = []

        for raw_job in raw_jobs:
            raw_job.setdefault("scraped_at", datetime.now())

            try:
                job_model = JobValidator.validate(raw_job)
            except ValidationException:
                logger.warning(f"Dropped invalid job '{raw_job.get('title', 'unknown')}' from {raw_job.get('source')}.")
                continue

            validated.append(job_model.model_dump(mode="json"))

        return validated
