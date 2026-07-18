from pathlib import Path

PROJECT_NAME = "Job Market AI"
VERSION      = "2.0.0"

BASE_DIR          = Path(__file__).resolve().parent.parent.parent
DATA_DIR          = BASE_DIR / "data"
RAW_DATA_DIR      = DATA_DIR / "raw"
CURRENT_DATA_DIR  = DATA_DIR / "current"
ARCHIVE_DATA_DIR  = DATA_DIR / "archive"
LOG_DIR           = BASE_DIR / "logs"

JOBS_JSON_FILENAME = "jobs.json"
RAW_TEXT_FILENAME  = "scraped_jobs.txt"

DEFAULT_TIMEOUT = 30
DEFAULT_RETRIES = 3
DEFAULT_DELAY   = 2

LOG_FORMAT  = "%(asctime)s | %(levelname)s | %(name)s | %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"

TARGET_JOB_ROLES: list[str] = [
    "AI Engineer",
    "Machine Learning Engineer",
    "Full-Stack Software Developer",
    "Cybersecurity Specialist / Engineer",
    "DevOps Engineer",
    "Data Engineer",
    "Data Scientist",
    "Data Analyst",
    "Business Analyst",
    "UI/UX Designer",
    "Front End Software Developer",
    "Backend Software Developer",
]

MAX_JOBS_PER_ROLE = 20
