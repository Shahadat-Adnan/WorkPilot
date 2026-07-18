import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path

from src.config.constants import LOG_DIR, LOG_FORMAT, DATE_FORMAT
from src.config.settings import settings

# 5MB per file x 5 backups = ~30MB ceiling per log (application.log,
# errors.log each), same retention COUNT as MAX_ARCHIVES_TO_KEEP for
# consistency — even though the trigger here is size, not "cycles".
# A long-running server process (api.py) has no discrete cycle boundary
# to hook a per-run archive into the way the scraper does (see
# reset_log_files() below), so size is the right trigger for it. The
# scraper gets both: this as a safety net, plus its own proactive
# archive-per-cycle behavior.
_MAX_LOG_BYTES = 5 * 1024 * 1024
_LOG_BACKUP_COUNT = 5


def setup_logging() -> None:
    """
    Attaches handlers to the root logger once per process.

    Uses RotatingFileHandler rather than a plain FileHandler — verified
    directly that api.py's own import chain never called this function
    at all before this existed, meaning none of its logger.info()/
    logger.exception() calls (including everything added for
    reindexing, tracing, guardrail decisions, etc.) were being written
    anywhere, ever, for the entire lifetime of a long-running API
    process. Wiring this into api.py's startup (see api.py's
    _bootstrap()) fixes that gap; using a rotating handler here (instead
    of a plain one) is what stops that now-real log file from growing
    unbounded for however long that process stays up, since it has no
    natural "cycle" boundary the way a scrape run does.

    Both log files open in 'w' mode so the first run after a process
    start always gets a clean file. Subsequent pipeline cycles within
    the same process are handled by reset_log_files().
    """

    LOG_DIR.mkdir(parents=True, exist_ok=True)

    root_logger = logging.getLogger()

    if root_logger.handlers:
        return

    root_logger.setLevel(logging.INFO)

    formatter = logging.Formatter(fmt=LOG_FORMAT, datefmt=DATE_FORMAT)

    app_handler = RotatingFileHandler(
        LOG_DIR / "application.log",
        mode="w",
        maxBytes=_MAX_LOG_BYTES,
        backupCount=_LOG_BACKUP_COUNT,
        encoding="utf-8",
    )
    app_handler.setFormatter(formatter)

    error_handler = RotatingFileHandler(
        LOG_DIR / "errors.log",
        mode="w",
        maxBytes=_MAX_LOG_BYTES,
        backupCount=_LOG_BACKUP_COUNT,
        encoding="utf-8",
    )
    error_handler.setLevel(logging.ERROR)
    error_handler.setFormatter(formatter)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)

    root_logger.addHandler(app_handler)
    root_logger.addHandler(error_handler)
    root_logger.addHandler(console_handler)


def reset_log_files() -> None:
    """
    Archives the current log files — same ArchiveManager pattern already
    used for jobs.json/scraped_jobs.txt (see src.storage.archive_manager
    and src.storage.storage_manager) — instead of discarding the
    previous cycle's logs outright the way this used to just truncate
    them. Keeps the last MAX_ARCHIVES_TO_KEEP (5) cycles of logs on disk
    in logs/archive/, so if something went wrong a few scrape cycles
    ago, that log is still there to check, not already gone the moment
    the next cycle started.

    Works directly on each handler's already-open stream (flush, copy
    the bytes to the archive, then truncate that same stream) — no
    close/reopen needed, same safe approach the original truncate-only
    version already used, just with an archive step inserted first.

    Called by ScrapingPipeline.run() and run_all_roles() before any
    scraping begins, which means the CURRENT log always reflects only
    the most recent pipeline cycle, while the previous 5 stay available
    in the archive — whether that cycle came from a local main.py run
    or scripts/daily_scrape_sync.py on GitHub Actions.
    """
    from src.storage.archive_manager import ArchiveManager

    root_logger = logging.getLogger()
    archiver = ArchiveManager(archive_dir=LOG_DIR / "archive")

    for handler in root_logger.handlers:
        if not isinstance(handler, logging.FileHandler):
            continue

        log_path = Path(handler.baseFilename)

        # Make sure every buffered line is actually on disk before
        # copying it — archiving straight from the handler's in-memory
        # buffer isn't possible, only what's already flushed to the file.
        handler.flush()

        archiver.archive_file(log_path)
        archiver.cleanup_old_archives(
            f"{log_path.stem}_*{log_path.suffix}",
            keep_last=settings.MAX_ARCHIVES_TO_KEEP,
        )

        handler.stream.seek(0)
        handler.stream.truncate(0)
