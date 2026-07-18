from datetime import datetime
from pathlib import Path
from shutil import copy2

from src.config.constants import ARCHIVE_DATA_DIR
from src.utils import ensure_directory
from src.logging_system import get_logger

logger = get_logger(__name__)


class ArchiveManager:
    """
    Handles the "memory management" side of storage: before any current
    file gets overwritten by a fresh scrape, it gets copied here first,
    timestamped, and old copies beyond the retention limit get pruned.

    Generic on purpose, the same instance archives jobs.json and the
    raw text dump, no need for a separate class per file type.
    """

    def __init__(self, archive_dir: Path = ARCHIVE_DATA_DIR) -> None:
        self.archive_dir = archive_dir

    def archive_file(self, current_file: Path) -> Path | None:
        """
        Copies current_file into the archive dir with a timestamp suffix.
        Returns None if there was nothing to archive yet (first run).
        """

        if not current_file.exists():
            return None

        ensure_directory(self.archive_dir)

        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        archived_path = self.archive_dir / f"{current_file.stem}_{timestamp}{current_file.suffix}"

        copy2(current_file, archived_path)
        logger.info(f"Archived {current_file.name} -> {archived_path.name}")

        return archived_path

    def cleanup_old_archives(self, pattern: str, keep_last: int = 5) -> int:
        """
        Deletes everything matching pattern in the archive dir except the
        most recent keep_last files. Returns how many were removed.
        """

        if not self.archive_dir.exists():
            return 0

        archived_files = sorted(self.archive_dir.glob(pattern))

        if len(archived_files) <= keep_last:
            return 0

        stale_files = archived_files[:-keep_last]

        for stale_file in stale_files:
            stale_file.unlink()
            logger.info(f"Removed stale archive: {stale_file.name}")

        return len(stale_files)
