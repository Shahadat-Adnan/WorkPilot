import json

from src.storage import ArchiveManager, JsonStorage


def test_archive_file_copies_and_timestamps(tmp_path):
    current_file = tmp_path / "current" / "jobs.json"
    current_file.parent.mkdir(parents=True)
    current_file.write_text("[]", encoding="utf-8")

    archive_dir = tmp_path / "archive"
    manager = ArchiveManager(archive_dir=archive_dir)

    archived_path = manager.archive_file(current_file)

    assert archived_path is not None
    assert archived_path.exists()
    assert archived_path.name.startswith("jobs_")
    assert archived_path.suffix == ".json"


def test_archive_file_returns_none_when_nothing_to_archive(tmp_path):
    current_file = tmp_path / "current" / "jobs.json"  # never created
    archive_dir = tmp_path / "archive"
    manager = ArchiveManager(archive_dir=archive_dir)

    assert manager.archive_file(current_file) is None


def test_cleanup_old_archives_keeps_only_latest_n(tmp_path):
    archive_dir = tmp_path / "archive"
    archive_dir.mkdir()

    # 5 fake archive files, named so sorted() order is predictable
    for i in range(5):
        (archive_dir / f"jobs_2026010{i}_000000_000000.json").write_text("[]")

    manager = ArchiveManager(archive_dir=archive_dir)
    removed = manager.cleanup_old_archives(pattern="jobs_*.json", keep_last=2)

    remaining = sorted(archive_dir.glob("jobs_*.json"))

    assert removed == 3
    assert len(remaining) == 2
    # the two that survive should be the most recently named ones
    assert remaining[-1].name == "jobs_20260104_000000_000000.json"


def test_json_storage_round_trip(tmp_path):
    storage = JsonStorage()
    file_path = tmp_path / "jobs.json"

    jobs = [{"title": "Data Analyst", "company": "Acme"}]
    storage.save(jobs, file_path)

    loaded = storage.load(file_path)

    assert loaded == jobs


def test_json_storage_load_missing_file_returns_empty_list(tmp_path):
    storage = JsonStorage()
    loaded = storage.load(tmp_path / "does_not_exist.json")

    assert loaded == []
