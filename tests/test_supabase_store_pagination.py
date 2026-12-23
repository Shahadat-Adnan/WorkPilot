from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace

import pytest

_MODULE_PATH = Path(__file__).resolve().parents[1] / "src" / "storage" / "supabase_store.py"
_SPEC = spec_from_file_location("workpilot_supabase_store_under_test", _MODULE_PATH)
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
        self.filters = {}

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

    def delete(self):
        self.operation = "delete"
        return self

    def eq(self, column, value):
        self.filters[column] = value
        return self

    def execute(self):
        if self.operation == "delete":
            before = len(self.client.rows)
            self.client.rows = [
                row for row in self.client.rows
                if not all(row.get(k) == v for k, v in self.filters.items())
            ]
            self.client.deleted_rows += before - len(self.client.rows)
            self.client.deleted_run_ids.append(self.filters.get("run_id"))
            return SimpleNamespace(data=[])

        rows = list(self.client.rows)
        for key, value in self.filters.items():
            rows = [row for row in rows if row.get(key) == value]

        # Stable sorting: apply lower-priority columns first.
        for column, desc in reversed(self.orders):
            rows.sort(
                key=lambda row: (row.get(column) is None, row.get(column)),
                reverse=desc,
            )

        if self.columns != "*":
            columns = [column.strip() for column in self.columns.split(",")]
            rows = [{column: row.get(column) for column in columns} for row in rows]

        stop = None if self.limit is None else self.offset + self.limit
        return SimpleNamespace(data=rows[self.offset:stop])


class FakeClient:
    def __init__(self, rows):
        self.rows = rows
        self.range_calls = []
        self.deleted_rows = 0
        self.deleted_run_ids = []

    def table(self, name):
        assert name == "job_postings"
        return FakeQuery(self)


def test_fetch_recent_jobs_reads_past_default_api_page_limit(monkeypatch):
    rows = [
        {
            "url": f"https://example.test/jobs/{index}",
            "title": f"Engineer {index}",
            "company": "Example",
            "scraped_at": f"2026-12-23T12:{index % 60:02d}:00",
            "skills": ["Python"],
        }
        for index in range(1203)
    ]
    # Add a duplicate URL from an older row; the newest copy must win.
    rows.append({
        "url": "https://example.test/jobs/0",
        "title": "Older duplicate",
        "company": "Example",
        "scraped_at": "2026-12-20T10:00:00",
        "skills": ["Old"],
    })
    client = FakeClient(rows)
    monkeypatch.setattr(supabase_store, "_client", lambda: client)

    jobs = supabase_store.fetch_recent_jobs()

    assert len(jobs) == 1203
    assert [call[0] for call in client.range_calls] == [0, 500, 1000]
    assert next(job for job in jobs if job["url"].endswith("/0"))["title"] != "Older duplicate"


def test_prune_old_runs_reads_all_pages_before_retaining_latest_five(monkeypatch):
    run_ids = [f"2026-12-{day:02d}T20:00:00+00:00" for day in range(1, 8)]
    rows = [
        {
            "run_id": run_id,
            "url": f"https://example.test/{run_index}/{item}",
            "scraped_at": run_id,
        }
        for run_index, run_id in enumerate(run_ids)
        for item in range(200)
    ]
    client = FakeClient(rows)
    monkeypatch.setattr(supabase_store, "_client", lambda: client)

    supabase_store.prune_old_runs(keep=5)

    assert [call[0] for call in client.range_calls] == [0, 500, 1000]
    assert set(client.deleted_run_ids) == set(run_ids[:2])
    assert client.deleted_rows == 400
    assert {row["run_id"] for row in client.rows} == set(run_ids[-5:])


def test_prune_old_runs_refuses_keep_zero(monkeypatch):
    client = FakeClient([])
    monkeypatch.setattr(supabase_store, "_client", lambda: client)

    with pytest.raises(ValueError, match="at least 1"):
        supabase_store.prune_old_runs(keep=0)

    assert client.deleted_rows == 0
