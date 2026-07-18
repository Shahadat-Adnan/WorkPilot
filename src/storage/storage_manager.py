from src.config.constants import (
    CURRENT_DATA_DIR,
    JOBS_JSON_FILENAME,
    RAW_TEXT_FILENAME,
)
from src.config.settings import settings
from src.storage.json_storage import JsonStorage
from src.storage.raw_text_storage import RawTextStorage
from src.storage.archive_manager import ArchiveManager
from src.logging_system import get_logger

logger = get_logger(__name__)


class StorageManager:
    """
    Single entry point the pipeline talks to for persistence.

    This is where the "replace on every run" memory model actually lives:
    whatever is sitting in data/current right now gets archived first,
    then the fresh batch gets written in its place, then old archives
    beyond the retention window get deleted. Nothing else in the codebase
    should be writing to data/current or data/archive directly.
    """

    def __init__(self, keep_archives: int = settings.MAX_ARCHIVES_TO_KEEP) -> None:
        self.json_path = CURRENT_DATA_DIR / JOBS_JSON_FILENAME
        self.raw_text_path = CURRENT_DATA_DIR / RAW_TEXT_FILENAME

        self.json_storage = JsonStorage()
        self.raw_storage = RawTextStorage(self.raw_text_path)
        self.archive_manager = ArchiveManager()

        self.keep_archives = keep_archives

    def persist(self, jobs: list[dict], text_blocks: list[str]) -> None:
        """
        jobs: validated job dicts, written as data/current/jobs.json
        text_blocks: one readable text block per job, written as the
        raw text memory file used later for RAG ingestion.
        """

        self._archive_existing()

        self.json_storage.save(jobs, self.json_path)
        self.raw_storage.save(text_blocks)

        self._cleanup_archives()

        logger.info(f"Persisted {len(jobs)} jobs, older data moved to archive.")

    def load_current_jobs(self) -> list:
        return self.json_storage.load(self.json_path)

    def load_current_text(self) -> str:
        return self.raw_storage.load()

    def _archive_existing(self) -> None:
        self.archive_manager.archive_file(self.json_path)
        self.archive_manager.archive_file(self.raw_text_path)

    def _cleanup_archives(self) -> None:
        json_stem = self.json_path.stem
        text_stem = self.raw_text_path.stem

        self.archive_manager.cleanup_old_archives(
            pattern=f"{json_stem}_*{self.json_path.suffix}",
            keep_last=self.keep_archives,
        )
        self.archive_manager.cleanup_old_archives(
            pattern=f"{text_stem}_*{self.raw_text_path.suffix}",
            keep_last=self.keep_archives,
        )
