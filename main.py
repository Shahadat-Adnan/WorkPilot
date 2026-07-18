import argparse

from src.logging_system import setup_logging, get_logger
from src.pipeline import ScrapingPipeline
from src.config import settings, SITE_REGISTRY
from src.config.constants import TARGET_JOB_ROLES

logger = get_logger("main")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run the Job Market AI scraping pipeline."
    )

    # CHANGED: Strict job role scoping — --query is now optional. When omitted,
    # the pipeline iterates over every role in TARGET_JOB_ROLES automatically.
    # Pass --query only to override with a single ad-hoc search term.
    parser.add_argument(
        "--query",
        default=None,
        help=(
            "Single role/keyword override, e.g. 'Data Analyst'. "
            "When omitted, the pipeline scrapes all roles in TARGET_JOB_ROLES."
        ),
    )

    parser.add_argument(
        "--location",
        default=settings.DEFAULT_LOCATION,
        help="Location to search in. Defaults to 'India' (All India).",
    )

    parser.add_argument(
        "--sites",
        nargs="+",
        choices=list(SITE_REGISTRY.keys()),
        default=None,
        help="Which sites to scrape. Defaults to all registered sites.",
    )

    return parser.parse_args()


def main() -> None:
    setup_logging()

    args = parse_args()

    pipeline = ScrapingPipeline(site_names=args.sites)

    # CHANGED: Strict job role scoping — when no --query is provided, run the
    # full role sweep across all TARGET_JOB_ROLES. A manual --query still works
    # exactly as before for ad-hoc single-role runs.
    if args.query:
        logger.info(
            f"Starting single-role scrape: query='{args.query}', "
            f"location='{args.location}', sites={args.sites or 'all'}"
        )
        jobs = pipeline.run(query=args.query, location=args.location)
    else:
        logger.info(
            f"Starting full role sweep: {len(TARGET_JOB_ROLES)} roles, "
            f"location='{args.location}', sites={args.sites or 'all'}"
        )
        jobs = pipeline.run_all_roles(location=args.location)

    logger.info(f"Done. {len(jobs)} jobs saved to data/current.")


if __name__ == "__main__":
    main()
