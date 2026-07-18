from pathlib import Path
import json

from src.utils import ensure_directory


class JsonStorage:
    """
    Reads and writes the structured job dataset as a single JSON file.
    Always works against whatever absolute path it's given, the storage
    manager decides what that path actually is.
    """

    def save(self, jobs: list, file_path: Path) -> None:
        ensure_directory(file_path.parent)

        # CHANGED: File overwrite for memory management — open(..., 'w') always
        # truncates and replaces the file contents. Never appends.
        with open(file_path, "w", encoding="utf-8") as file:
            json.dump(jobs, file, indent=4, ensure_ascii=False, default=str)

    def load(self, file_path: Path) -> list:
        if not file_path.exists():
            return []

        with open(file_path, "r", encoding="utf-8") as file:
            return json.load(file)
