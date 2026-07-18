# Load environment variables.

from pathlib import Path

import os

from dotenv import load_dotenv

BASE_DIR = Path(__file__).resolve().parent.parent.parent

load_dotenv(BASE_DIR / ".env")


class Settings:
    """
    Centralized project configuration.
    """


    # Database


    DATABASE_URL = os.getenv(
        "DATABASE_URL",
        ""
    )


    # Scraper


    SCRAPER_TIMEOUT = int(
        os.getenv(
            "SCRAPER_TIMEOUT",
            30
        )
    )

    SCRAPER_RETRIES = int(
        os.getenv(
            "SCRAPER_RETRIES",
            3
        )
    )

    REQUEST_DELAY = float(
        os.getenv(
            "REQUEST_DELAY",
            2
        )
    )

    HEADLESS_MODE = (
        os.getenv(
            "HEADLESS_MODE",
            "True"
        ).lower()
        == "true"
    )


    # Pipeline run defaults
    # Manual for now, these become the params a GenAI agent fills in later


    DEFAULT_SEARCH_QUERY = os.getenv(
        "DEFAULT_SEARCH_QUERY",
        "Data Analyst"
    )

    DEFAULT_LOCATION = os.getenv(
        "DEFAULT_LOCATION",
        "India"
    )

    MAX_PAGES_PER_SITE = int(
        os.getenv(
            "MAX_PAGES_PER_SITE",
            2
        )
    )

    MAX_ARCHIVES_TO_KEEP = int(
        os.getenv(
            "MAX_ARCHIVES_TO_KEEP",
            5
        )
    )

    SCRAPER_USER_AGENT = os.getenv(
        "SCRAPER_USER_AGENT",
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
        "(KHTML, like Gecko) Chrome/124.0.0.0 Safari/537.36"
    )

    SAVE_RAW_HTML = (
        os.getenv(
            "SAVE_RAW_HTML",
            "True"
        ).lower()
        == "true"
    )

    SCHEDULE_INTERVAL_HOURS = float(
        os.getenv(
            "SCHEDULE_INTERVAL_HOURS",
            6
        )
    )


settings = Settings()