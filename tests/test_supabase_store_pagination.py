from datetime import datetime, timedelta, timezone
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import pytest

_MODULE_PATH = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "storage"
    / "supabase_store.py"
)

_SPEC = spec_from_file_location(
    "workpilot_supabase_store_under_test",
    _MODULE_PATH,
)

supabase_store = module_from_spec(_SPEC)
assert _SPEC and _SPEC.loader
_SPEC.loader.exec_module(supabase_store)


class FakeQuery:
    def __init__(self, client):
        self.client = client
        self.operation = "select"
        self.columns = "*"
        self.orders = []
        self.offset = 0
        self.limit = None
        self.filters = []

    def select(self, columns):
        self.operation = "select"
        self.columns = columns
        return self

    def order(self, column, desc=False):
        self.orders.append((column, desc))
        return self

    def range(self, start, end):
        self.offset = start
        self.limit = end - start + 1
        self.client.range_calls.append((start, end))
        return self

    def gte(self, column, value):
        self.filters.append((column, "gte", value))
        return self

    def lt(self, column, value):
        self.filters.append((column, "lt", value))
        return self

    def delete(self):
        self.operation = "delete"
        return self

    def _matches(self, row):
        for column, operator, value in self.filters:
            actual = row.get(column)

            if actual is None:
                return False

            if operator == "gte" and not actual >= value:
                return False

            if operator == "lt" and not actual < value:
                return False

        return True

    def execute(self):
        if self.operation == "delete":
            before = len(self.client.rows)

            self.client.rows = [
                row for row in self.client.rows
                if not self._matches(row)
            ]

            self.client.deleted_rows += before - len(self.client.rows)

            return SimpleNamespace(data=[])

        rows = [
            row for row in self.client.rows
            if self._matches(row)
        ]

        # Stable sorting: apply lower-priority columns first.
        for column, desc in reversed(self.orders):
            rows.sort(
                key=lambda row: (
                    row.get(column) is None,
                    row.get(column),
                ),
                reverse=desc,
            )

        if self.columns != "*":
            columns = [
                column.strip()
                for column in self.columns.split(",")
            ]

            rows = [
                {column: row.get(column) for column in columns}
                for row in rows
            ]

        stop = (
            None
            if self.limit is None
            else self.offset + self.limit
        )

        return SimpleNamespace(data=rows[self.offset:stop])


class FakeClient:
    def __init__(self, rows):
        self.rows = rows
        self.range_calls = []
        self.deleted_rows = 0

    def table(self, name):
        assert name == "job_postings"
        return FakeQuery(self)


def test_fetch_recent_jobs_paginates_and_excludes_expired_runs(monkeypatch):
    now = datetime.now(timezone.utc)

    fresh_run = (now - timedelta(hours=1)).isoformat()
    expired_run = (now - timedelta(hours=49)).isoformat()

    rows = [
        {
            "run_id": fresh_run,
            "url": f"https://example.test/jobs/{index}",
            "title": f"Engineer {index}",
            "company": "Example",
            "scraped_at": now.isoformat(),
            "skills": ["Python"],
        }
        for index in range(1203)
    ]

    # Duplicate URL: the newest record must win.
    rows.append({
        "run_id": fresh_run,
        "url": "https://example.test/jobs/0",
        "title": "Older duplicate",
        "company": "Example",
        "scraped_at": (now - timedelta(hours=2)).isoformat(),
        "skills": ["Old"],
    })

    # Expired run must never enter the returned dataset.
    rows.append({
        "run_id": expired_run,
        "url": "https://example.test/expired",
        "title": "Expired Engineer",
        "company": "Example",
        "scraped_at": expired_run,
        "skills": ["Old"],
    })

    client = FakeClient(rows)

    monkeypatch.setattr(
        supabase_store,
        "_client",
        lambda: client,
    )

    jobs = supabase_store.fetch_recent_jobs()

    assert len(jobs) == 1203
    assert [call[0] for call in client.range_calls] == [0, 500, 1000]

    job_zero = next(
        job for job in jobs
        if job["url"].endswith("/0")
    )

    assert job_zero["title"] == "Engineer 0"

    assert not any(
        job["url"].endswith("/expired")
        for job in jobs
    )


def test_prune_expired_runs_deletes_complete_expired_batches(monkeypatch):
    now = datetime.now(timezone.utc)

    expired_runs = [
        (now - timedelta(hours=72)).isoformat(),
        (now - timedelta(hours=49)).isoformat(),
    ]

    fresh_run = (now - timedelta(hours=1)).isoformat()

    rows = [
        {
            "run_id": run_id,
            "url": f"https://example.test/{run_index}/{item}",
        }
        for run_index, run_id in enumerate(
            expired_runs + [fresh_run]
        )
        for item in range(200)
    ]

    client = FakeClient(rows)

    monkeypatch.setattr(
        supabase_store,
        "_client",
        lambda: client,
    )

    supabase_store.prune_expired_runs()

    assert client.deleted_rows == 400
    assert {row["run_id"] for row in client.rows} == {fresh_run}
    assert len(client.rows) == 200


def test_prune_expired_runs_rejects_invalid_retention(monkeypatch):
    def unexpected_client():
        raise AssertionError(
            "Supabase client must not be created for invalid retention."
        )

    monkeypatch.setattr(
        supabase_store,
        "_client",
        unexpected_client,
    )

    for invalid_value in (0, -1, True, 48.5, "48"):
        with pytest.raises(ValueError):
            supabase_store.prune_expired_runs(
                max_age_hours=invalid_value
            )