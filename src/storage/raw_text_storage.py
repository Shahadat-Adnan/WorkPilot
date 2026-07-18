from pathlib import Path

from src.utils import ensure_directory
from src.logging_system import get_logger

logger = get_logger(__name__)

SEPARATOR = "\n\n" + ("-" * 80) + "\n\n"


class RawTextStorage:
    """
    Owns the single rolling .txt file that holds the readable, scraped
    content for every job in the latest run. This is the "memory" file
    the rest of the pipeline keeps replacing on each scrape, eventually
    it's also the thing a RAG loader reads to build the vector store.

    It does not decide what gets archived, that's ArchiveManager's job.
    This class only knows how to read and write the current file.
    """

    def __init__(self, file_path: Path) -> None:
        self.file_path = file_path

    def save(self, text_blocks: list[str]) -> None:
        ensure_directory(self.file_path.parent)

        content = SEPARATOR.join(text_blocks)

        # CHANGED: File overwrite for memory management — open(..., 'w') always
        # truncates and replaces the file contents. Never appends.
        with open(self.file_path, "w", encoding="utf-8") as file:
            file.write(content)

        logger.info(f"Wrote {len(text_blocks)} text blocks to {self.file_path.name}")

    def load(self) -> str:
        if not self.file_path.exists():
            return ""

        with open(self.file_path, "r", encoding="utf-8") as file:
            return file.read()
