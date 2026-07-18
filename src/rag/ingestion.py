"""
Ingestion pipeline: data/current/jobs.json → Chroma vectorstore.

page_content = semantic text (title + company + location + salary + skills + description).
              Salary and skills are in page_content so "show me 15 LPA Python jobs"
              finds docs via both BM25 (exact keyword) and semantic search.

metadata     = all structured fields for Python-side filtering, including
              a standalone "description" field (also folded into
              page_content above for search, but kept here unparsed so
              generator_node can render a clean job card without having
              to strip the title/company/location prefix back out).

After indexing both the Chroma singleton and the BM25 singleton are
invalidated so the next search uses the freshly built index.

Rebuilds use a blue-green collection swap (see vectorstore.py's module
docstring) instead of drop-then-rebuild-in-place — the previously active
collection stays fully queryable for the entire rebuild, and only a
one-line marker-file write switches which one serves traffic, once the
new one is completely built.
"""

import hashlib
import shutil
import sqlite3
import uuid

import chromadb

from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma

from src.storage.storage_manager import StorageManager
from src.rag.config import VECTORSTORE_DIR, CHROMA_COLLECTION
from src.rag.vectorstore import (
    get_embeddings,
    invalidate_vectorstore,
    resolve_active_collection_name,
    other_collection_name,
    set_active_collection_name,
)
from src.logging_system import get_logger

logger = get_logger(__name__)

# Where the fingerprint of whatever's currently indexed is stored — see
# needs_reindex()'s docstring for why this replaced a plain job-count
# comparison.
_SIGNATURE_PATH = VECTORSTORE_DIR / ".indexed_signature"


def compute_jobs_signature(jobs: list[dict]) -> str:
    """
    Cheap fingerprint of what's in data/current/jobs.json — hashes
    (url, scraped_at) pairs, sorted, rather than just counting them.

    WHY: a plain len(jobs) comparison treats "same number of postings,
    completely different postings" (a normal outcome of the daily
    re-scrape — postings expire, new ones appear, totals often land
    close to where they started) as "nothing changed", silently leaving
    stale data indexed indefinitely. Hashing actual job identities
    instead catches that case, at essentially the same cost (this is a
    few microseconds of string hashing over data already loaded into
    memory — no I/O, no model calls).
    """
    fingerprint = sorted(f"{j.get('url', '')}|{j.get('scraped_at', '')}" for j in jobs)
    return hashlib.sha256("\n".join(fingerprint).encode("utf-8")).hexdigest()


def needs_reindex(jobs: list[dict]) -> bool:
    """
    True if `jobs` doesn't match what's currently indexed. Used both at
    api.py startup and by its periodic background check — one shared
    definition of "changed", instead of two implementations (e.g. a
    count check in one place and a hash check in another) that could
    silently drift apart over time.

    Deliberately does NOT touch Chroma, the embedding model, or the BM25
    index at all — this is a pure in-memory comparison against a small
    text file, safe to call as often as the caller likes.
    """
    if not jobs:
        return False
    try:
        indexed_signature = _SIGNATURE_PATH.read_text().strip()
    except FileNotFoundError:
        indexed_signature = None
    return compute_jobs_signature(jobs) != indexed_signature


def run_ingestion(jobs: list[dict] | None = None) -> int:
    """
    Embed `jobs` and persist to Chroma. Returns the number of documents
    indexed (0 if no jobs found).

    jobs=None (default): loads from data/current/jobs.json, same as
    before — this is the local-dev path when Supabase isn't configured.

    jobs=<list>: embeds directly from what the caller already has in
    memory — no local file involved at all. Used when the caller just
    pulled from Supabase (api.py's cold-boot recovery and post-scrape
    reindex both do this now): Supabase -> embed is now a direct path,
    not Supabase -> write local file -> read local file -> embed. One
    less place for a disk write/serialization bug, and no dependency on
    ephemeral local disk for data that already has a durable source.

    Always rebuilds unconditionally when called — callers decide whether
    a rebuild is actually warranted (see needs_reindex()); this function
    itself doesn't skip anything, so a manual "force reindex" always
    works even if nothing looks changed by the signature check.
    """
    if jobs is None:
        jobs = StorageManager().load_current_jobs()

    if not jobs:
        logger.warning("No jobs to index (empty local cache and none passed in).")
        return 0

    documents = [_build_document(job) for job in jobs]

    logger.info(f"Embedding {len(documents)} job documents…")

    embeddings = get_embeddings()
    VECTORSTORE_DIR.mkdir(parents=True, exist_ok=True)

    current_name = resolve_active_collection_name()
    next_name     = other_collection_name(current_name)

    # The slot we're about to build into may still hold data from two
    # rebuilds ago (see vectorstore.py's module docstring) — clear it.
    # `current_name` itself is untouched here and stays fully queryable
    # by any in-flight request for the entire rest of this function.
    _drop_collection_if_exists(next_name)

    Chroma.from_documents(
        documents=documents,
        embedding=embeddings,
        collection_name=next_name,
        persist_directory=str(VECTORSTORE_DIR),
    )

    # The one moment the new index goes live. Every request is reading
    # current_name right up until this line, and next_name immediately
    # after — no window where a query could see a half-built or missing
    # collection.
    set_active_collection_name(next_name)

    # Retire the pre-blue-green legacy collection, if it's still sitting
    # around. Verified directly against this project's real data: the
    # first-ever migration correctly REUSED the old plain-named
    # CHROMA_COLLECTION collection instead of forcing an unwanted
    # reindex on upgrade (see resolve_active_collection_name()), but
    # nothing ever followed up by dropping it once the blue-green scheme
    # took over for good — so it just sat there forever afterward,
    # holding a full duplicate copy of the same documents, invisible to
    # the 2-generation limit because it was never part of that rotation.
    # This check is safe to run on every single ingestion call (cheap —
    # a no-op once already cleaned up), so it self-heals deployments
    # where that migration already happened before this existed, not
    # just future ones.
    if next_name != CHROMA_COLLECTION:
        _drop_collection_if_exists(CHROMA_COLLECTION)

    # Invalidate both singletons so next search loads fresh data.
    invalidate_vectorstore()

    # Delayed import avoids circular dependency at module load time.
    from src.rag.hybrid_search import invalidate_bm25
    invalidate_bm25()

    _SIGNATURE_PATH.write_text(compute_jobs_signature(jobs))

    # Reclaim any segment directories nothing references anymore — see
    # _sweep_orphaned_segments()'s docstring. Runs after the swap above,
    # not before, so it only ever considers a directory orphaned once
    # Chroma's own bookkeeping agrees nothing points to it anymore.
    _sweep_orphaned_segments()

    # SQLite doesn't shrink chroma.sqlite3 when delete_collection() above
    # removes rows — deleted space is marked internally reusable, not
    # returned to the OS, so the file only ever grows or stays flat
    # otherwise (verified directly: a 5.14MB file stayed exactly 5.14MB
    # after every one of its rows was deleted). VACUUM rebuilds the file
    # containing only what's still live, reclaiming that space.
    #
    # Real, bounded cost: VACUUM needs an exclusive lock on the whole
    # file for its duration — measured ~280ms at this project's current
    # ~30MB size, during which a concurrent query touching the same file
    # (the metadata-segment lookup behind any retrieval) would briefly
    # wait rather than error out, then proceed normally. Run here rather
    # than on its own separate schedule so it only ever happens
    # alongside a rebuild that's already doing real work (and is already
    # thread-offloaded + lock-guarded against overlapping with another
    # reindex — see api.py) instead of adding a new, separate window
    # where it could collide with live traffic for no added reason.
    try:
        vacuum_conn = sqlite3.connect(str(VECTORSTORE_DIR / "chroma.sqlite3"))
        try:
            vacuum_conn.execute("VACUUM")
        finally:
            vacuum_conn.close()
        logger.info("Vacuumed chroma.sqlite3 — reclaimed space from dropped collections.")
    except Exception:
        logger.exception("VACUUM failed — file size wasn't reclaimed this cycle, will retry next reindex.")

    logger.info(
        f"Ingestion complete — {len(documents)} documents indexed under "
        f"'{next_name}' (was '{current_name}')."
    )
    return len(documents)


def _build_document(job: dict) -> Document:
    title       = job.get("title", "")
    company     = job.get("company", "")
    location    = job.get("location") or "India"
    description = job.get("description", "")
    skills      = job.get("skills") or []
    salary      = job.get("salary") or ""

    # Build semantic page_content — skills and salary included so both
    # BM25 (exact keyword match) and semantic search find them.
    skills_text = f"Skills: {', '.join(skills)}. " if skills else ""
    salary_text = f"Salary: {salary}. " if salary else ""
    page_content = f"{title} at {company} in {location}. {salary_text}{skills_text}{description}"

    metadata = {
        "title":       title,
        "company":     company,
        "location":    location,
        "source":      job.get("source", ""),
        "url":         str(job.get("url", "")),
        "posted_at":   job.get("posted_at") or "",
        "scraped_at":  str(job.get("scraped_at", "")),
        "skills":      ", ".join(skills) if skills else "",
        # Salary stored as metadata for future filter support.
        "salary":      salary,
        # Kept standalone (not just folded into page_content) so nodes
        # that render structured job cards directly from metadata don't
        # have to parse it back out of the combined semantic text.
        "description": description,
    }

    return Document(page_content=page_content, metadata=metadata)


def _drop_collection_if_exists(collection_name: str) -> None:
    try:
        client = chromadb.PersistentClient(path=str(VECTORSTORE_DIR))
        client.delete_collection(collection_name)
        logger.info(f"Dropped existing '{collection_name}' collection.")
    except Exception:
        pass


def _sweep_orphaned_segments() -> None:
    """
    chromadb.delete_collection() (see _drop_collection_if_exists above)
    only removes a collection's SQLite metadata rows — it never deletes
    the physical on-disk directory that actually holds its vectors.
    Verified directly against this project's real data/vectorstore/: 2 of
    3 UUID folders present were already orphaned this way, left behind by
    past rebuilds, taking up disk space indefinitely with nothing
    referencing them anymore.

    This is true regardless of the blue-green scheme's 2-generation
    logical limit (see vectorstore.py's module docstring) — that limit
    bounds how much data is ever considered "live", it doesn't make
    Chroma clean up the physical folder for whatever it drops to enforce
    that limit.

    SAFETY: a collection's own id does NOT match its physical segment
    folder name — a single collection can own multiple segments (vector
    + metadata), each with its own separate id — so deleting "the folder
    matching the collection I just dropped" isn't a reliable operation.
    Instead, this reads Chroma's own `segments` table (its authoritative
    record of what's actually live right now) and only removes an
    on-disk UUID-named folder if it does NOT appear there at all. That's
    true regardless of how many collections exist, what they're named,
    or what caused a given folder to become orphaned in the first place
    — including the pre-existing orphans in this project from before
    this function existed.

    Reads Chroma's internal SQLite schema directly, since chromadb has
    no public API for "list orphaned segment directories" — wrapped
    defensively (both the DB read and each individual delete) so a
    future chromadb version changing this schema just skips cleanup for
    that run rather than breaking ingestion. This never touches
    chroma.sqlite3 itself, only directories sitting alongside it.
    """
    sqlite_path = VECTORSTORE_DIR / "chroma.sqlite3"
    if not sqlite_path.exists():
        return

    try:
        conn = sqlite3.connect(str(sqlite_path))
        try:
            live_ids = {row[0] for row in conn.execute("SELECT id FROM segments")}
        finally:
            conn.close()
    except Exception:
        logger.warning("Orphan sweep: could not read Chroma's segments table — skipping this run.")
        return

    removed = 0
    for entry in VECTORSTORE_DIR.iterdir():
        if not entry.is_dir():
            continue
        # Segment directories are named after their own UUID — anything
        # that doesn't parse as one isn't a Chroma segment folder at all
        # (could be an unrelated dir someone placed here), leave it alone.
        try:
            uuid.UUID(entry.name)
        except ValueError:
            continue
        if entry.name in live_ids:
            continue
        try:
            shutil.rmtree(entry)
            removed += 1
            logger.info(f"Orphan sweep: removed stale segment directory '{entry.name}'.")
        except Exception:
            logger.exception(f"Orphan sweep: failed to remove '{entry.name}'.")

    if removed:
        logger.info(
            f"Orphan sweep complete — removed {removed} orphaned segment "
            f"director{'y' if removed == 1 else 'ies'}."
        )
