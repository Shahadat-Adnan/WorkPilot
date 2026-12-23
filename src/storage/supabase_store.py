"""
Durable job storage, external to the HF Space container entirely.

Why this exists: on Hugging Face Spaces' free tier, local disk is
ephemeral — wiped on every redeploy, and on any sleep/wake cycle if the
daily cron trigger ever fails to keep the Space active. Supabase's
free Postgres tier isn't tied to the Space's lifecycle at all, so it
becomes the actual source of truth for scraped jobs. Local
data/current/jobs.json becomes a rebuildable CACHE synced from here —
see api.py's _bootstrap() (pulls on cold boot, before the reindex
check) and scripts/daily_scrape_sync.py (pushes after every scrape, run
on GitHub Actions — see .github/workflows/daily-scrape.yml).

Retention: keeps the 5 most recent scrape runs (grouped by run_id),
deletes anything older. At ~200-300 jobs/run this stays well under
Supabase's 500MB free-tier database cap indefinitely.
"""

import os
from datetime import datetime, timezone

RUNS_TO_KEEP = 5
PAGE_SIZE = 500  # Stay below the common PostgREST 1,000-row response cap.


def _client():
    from supabase import create_client

    url = os.environ["SUPABASE_URL"]
    key = os.environ["SUPABASE_KEY"]
    return create_client(url, key)


def save_scrape_run(jobs: list[dict]) -> str:
    """
    Inserts every job from one scrape run, tagged with a shared run_id
    (this run's UTC timestamp) so prune_old_runs() can identify and
    delete whole runs at a time, not individual rows.
    """
    if not jobs:
        return ""

    run_id = datetime.now(timezone.utc).isoformat()
    rows = [
        {
            "run_id":      run_id,
            "title":       job.get("title"),
            "company":     job.get("company"),
            "location":    job.get("location"),
            "description": job.get("description"),
            "source":      job.get("source"),
            "url":         job.get("url"),
            "scraped_at":  job.get("scraped_at"),
            "posted_at":   job.get("posted_at"),
            "skills":      job.get("skills"),
            "salary":      job.get("salary"),
        }
        for job in jobs
    ]

    client = _client()
    # Supabase/PostgREST batches large inserts fine, but chunking keeps
    # any single request well clear of payload-size limits regardless
    # of how large one scrape run gets.
    for i in range(0, len(rows), 500):
        client.table("job_postings").insert(rows[i:i + 500]).execute()

    return run_id


def _select_all_rows(client, columns: str, order_column: str, desc: bool = False) -> list[dict]:
    """
    Read a complete table projection in deterministic pages.

    Supabase/PostgREST commonly limits a response to 1,000 rows. The
    scraper retains multiple runs, so relying on one unpaged response
    can silently omit older run IDs or jobs as the dataset grows.
    """
    rows: list[dict] = []
    offset = 0

    while True:
        result = (
            client.table("job_postings")
            .select(columns)
            .order(order_column, desc=desc)
            .range(offset, offset + PAGE_SIZE - 1)
            .execute()
        )
        page = result.data or []
        rows.extend(page)

        if len(page) < PAGE_SIZE:
            break
        offset += PAGE_SIZE

    return rows


def prune_old_runs(keep: int = RUNS_TO_KEEP) -> None:
    """Retain the newest `keep` complete scrape runs and delete older runs."""
    if keep < 1:
        raise ValueError("keep must be at least 1; refusing to delete every scrape run.")

    client = _client()
    run_rows = _select_all_rows(client, "run_id", "run_id", desc=True)

    # Preserve ordering from the descending query while removing duplicates.
    distinct_runs: list[str] = []
    seen_runs: set[str] = set()
    for row in run_rows:
        run_id = row.get("run_id")
        if run_id and run_id not in seen_runs:
            seen_runs.add(run_id)
            distinct_runs.append(run_id)

    if len(distinct_runs) <= keep:
        return

    stale_runs = distinct_runs[keep:]
    for run_id in stale_runs:
        client.table("job_postings").delete().eq("run_id", run_id).execute()


import json as _json


def _normalize_skills(raw) -> list:
    """
    skills is the only jsonb column here — everything else is plain
    text, no type ambiguity possible. jsonb SHOULD round-trip as a
    native Python list through supabase-py, but this is exactly the
    kind of silent-corruption risk worth guarding rather than assuming:
    if it ever came back as a JSON string instead (a double-encoding
    edge case some Postgres clients hit), _build_document()'s
    ', '.join(skills) would iterate character-by-character instead of
    raising an error — wrong output with no exception to notice.
    Handles both shapes explicitly so that failure mode can't happen
    regardless of client-library behavior, now or after a future
    library version change.
    """
    if isinstance(raw, list):
        return raw
    if isinstance(raw, str) and raw.strip():
        try:
            parsed = _json.loads(raw)
            return parsed if isinstance(parsed, list) else []
        except (ValueError, TypeError):
            return []
    return []


def fetch_recent_jobs() -> list[dict]:
    """
    Pulls every job from whichever runs are currently retained (up to
    RUNS_TO_KEEP), deduplicated by URL — the same posting can appear in
    multiple runs if it's still live, and only the newest copy of it is
    useful. Returns plain dicts matching the same shape jobs.json
    already uses, so run_ingestion() needs zero changes to consume this.
    """
    client = _client()

    rows: list[dict] = []
    offset = 0
    while True:
        result = (
            client.table("job_postings")
            .select("*")
            .order("scraped_at", desc=True)
            .order("url", desc=False)
            .range(offset, offset + PAGE_SIZE - 1)
            .execute()
        )
        page = result.data or []
        rows.extend(page)

        if len(page) < PAGE_SIZE:
            break
        offset += PAGE_SIZE

    seen_urls: set[str] = set()
    jobs: list[dict] = []
    for row in rows:
        url = row.get("url")
        if url and url in seen_urls:
            continue
        if url:
            seen_urls.add(url)
        jobs.append({
            "title":       row.get("title"),
            "company":     row.get("company"),
            "location":    row.get("location"),
            "description": row.get("description"),
            "source":      row.get("source"),
            "url":         row.get("url"),
            "scraped_at":  row.get("scraped_at"),
            "posted_at":   row.get("posted_at"),
            "skills":      _normalize_skills(row.get("skills")),
            "salary":      row.get("salary"),
        })

    return jobs
