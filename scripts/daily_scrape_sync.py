"""
Standalone daily scrape + Supabase sync.

Deliberately separate from main.py: main.py is the local-dev/ad-hoc tool
(single-role override, site override, no Supabase side effects at all —
that stays exactly as-is for anyone testing locally). This script has
one job only: run the FULL role sweep and push it to Supabase, meant to
be triggered exclusively by the GitHub Actions cron
(.github/workflows/daily-scrape.yml), never manually against production
data by accident the way a stray `python main.py --query "..."` for
local testing could if Supabase sync were bolted onto main.py directly.

Why this runs on GitHub's own runner and NOT inside the deployed app:
Playwright driving a real Chromium browser for 15-30 minutes is a
genuine CPU/memory load. Running it inside the same container that's
also serving live chat requests means both compete for the same limited
CPU the whole time. Running it here instead means the deployed app
NEVER launches a browser at all — see api.py's module docstring and
POST /api/admin/reindex-from-supabase, which only ever reads from
Supabase and reindexes, no scraping.

Run standalone:
    python scripts/daily_scrape_sync.py

Requires SUPABASE_URL / SUPABASE_KEY in the environment — loaded from
.env for a local test run, from GitHub Actions secrets in CI. Missing
either one is treated as a hard failure (not a silent no-op): if this
script is running at all, the whole point was to sync to Supabase, so a
misconfigured secret should fail loud in the Actions log, not quietly
scrape and throw the result away.
"""

import os
import sys
from pathlib import Path

# Run from anywhere (this file's own directory, repo root, CI's working
# dir) by anchoring sys.path to the repo root explicitly, rather than
# relying on however the caller happened to invoke python.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv

load_dotenv(Path(__file__).resolve().parent.parent / ".env")

from src.pipeline import ScrapingPipeline
from src.config import settings
from src.storage.supabase_store import save_scrape_run, prune_expired_runs, RETENTION_HOURS
from src.logging_system import setup_logging, get_logger

logger = get_logger("daily_scrape_sync")


def main() -> None:
    setup_logging()

    if not (os.getenv("SUPABASE_URL") and os.getenv("SUPABASE_KEY")):
        logger.error(
            "SUPABASE_URL / SUPABASE_KEY not set. Refusing to run — this "
            "script's only purpose is syncing to Supabase, so a missing "
            "secret here should fail the Actions run loudly instead of "
            "scraping for 15-30 minutes and then silently discarding the "
            "result. Set both as GitHub Actions repo secrets."
        )
        sys.exit(1)

    logger.info(f"Starting full role sweep across all sites, location='{settings.DEFAULT_LOCATION}'...")
    pipeline = ScrapingPipeline()
    jobs = pipeline.run_all_roles(location=settings.DEFAULT_LOCATION)
    logger.info(f"Scrape done — {len(jobs)} jobs found, saved locally to data/current/ as usual.")

    if not jobs:
        logger.error(
            "Scrape returned zero jobs. Refusing to report a successful sync; "
            "check scraper output and source-site availability."
        )
        sys.exit(1)

    run_id = save_scrape_run(jobs)
    logger.info(f"Pushed {len(jobs)} jobs to Supabase under run_id={run_id}.")

    prune_expired_runs()
    logger.info(f"Removed scrape runs older than {RETENTION_HOURS} hours.")


if __name__ == "__main__":
    main()
