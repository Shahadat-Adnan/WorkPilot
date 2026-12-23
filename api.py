"""
Job Market AI — FastAPI backend.

Serves the chat UI (static/index.html) and a streaming chat API.

Scraping does NOT happen in this process. It runs entirely on a
separate GitHub Actions runner (see scripts/daily_scrape_sync.py and
.github/workflows/daily-scrape.yml), which pushes straight to Supabase.
This app only ever READS job data (from Supabase, falling back to local
disk) and embeds/reindexes it — it never launches Playwright/Chromium
itself. That split exists specifically so a 15-30 minute scrape never
competes for this container's CPU with a live user's chat request.

Generation calls OpenRouter (GENERATOR_MODEL/FALLBACK_MODEL, see
src/rag/config.py); only the small query-analyzer model (ANALYZER_MODEL,
llama3.2:1b) still runs locally via Ollama.

Run with:
    uvicorn api:app --reload --port 8000
"""

import json
import os
import asyncio
from contextlib import asynccontextmanager

from fastapi import FastAPI, Header, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from src.rag.agent          import JobMarketAgent
from src.rag.ingestion      import run_ingestion, needs_reindex
from src.storage.storage_manager import StorageManager
from src.config.constants   import TARGET_JOB_ROLES
from src.rag.config         import ANALYZER_MODEL, GENERATOR_MODEL, OLLAMA_BASE_URL, FINAL_K, REINDEX_CHECK_INTERVAL_MINUTES
from src.rag.nodes.query_analyzer import warm_up_analyzer
from src.rag.nodes.generator      import warm_up_generator
from src.rag.nodes.guardrail      import warm_up_guardrail
from src.logging_system import get_logger, setup_logging

logger = get_logger(__name__)

# Mutable holder instead of a bare global — avoids "global" statements
# scattered across handlers, same object referenced everywhere below.
state: dict = {"agent": None, "index_count": 0, "jobs_source": "local disk"}

# Guards every actual run_ingestion() call (the periodic background
# check below, the manual POST /api/reindex, AND the post-scrape
# reindex-from-supabase trigger) so none of them can ever overlap and
# rebuild at the same time — see _run_ingestion_locked().
_reindex_lock = asyncio.Lock()


def _load_latest_jobs() -> list[dict]:
    """
    Supabase is the durable source of truth when configured; local disk
    (data/current/jobs.json) is the fallback for local/non-HF dev, or if
    a Supabase call fails. Shared by _bootstrap(), the periodic reindex
    loop, and POST /api/admin/reindex-from-supabase — all three need the
    identical "prefer Supabase, fall back to local disk" logic, and
    keeping it in one place means that logic can't drift between them.
    """
    if os.getenv("SUPABASE_URL") and os.getenv("SUPABASE_KEY"):
        try:
            from src.storage.supabase_store import fetch_recent_jobs
            jobs = fetch_recent_jobs()
            if jobs:
                state["jobs_source"] = "Supabase"
                return jobs
            logger.warning("Supabase returned zero jobs — falling back to local disk.")
        except Exception:
            logger.exception("Supabase pull failed — falling back to local disk.")

    state["jobs_source"] = "local disk"
    return StorageManager().load_current_jobs()


def _source_counts(jobs: list) -> dict:
    counts: dict = {}
    for j in jobs:
        src = j.get("source", "unknown")
        counts[src] = counts.get(src, 0) + 1
    return counts


def _bootstrap() -> None:
    """
    Auto-index if jobs.json changed, warm up both Ollama models plus the
    guardrail's embedding-based check, all before the first real request
    arrives.
    """
    # Must run first, before any logger.info()/logger.exception() call
    # below (or anywhere else in the process) — verified directly that
    # api.py never called this at all before, meaning every log call
    # throughout the whole RAG pipeline (retrieval, guardrail decisions,
    # reindexing, tracing, all of it) was going nowhere for the entire
    # lifetime of the running server. See log_config.py for the rotation
    # behavior this now also gets.
    setup_logging()

    from src.rag.config import HF_TOKEN, LANGSMITH_TRACING_ENABLED, GENERATOR_MODEL, FALLBACK_MODEL

    logger.info(f"HF_TOKEN configured: {bool(HF_TOKEN)}")
    logger.info(f"LangSmith tracing enabled: {LANGSMITH_TRACING_ENABLED}")

    # OpenRouter's free-model catalog rotates — verify GENERATOR_MODEL and
    # FALLBACK_MODEL are still actually free right now, against the live
    # catalog, rather than trusting whatever was true when .env was
    # written. See cost_guard.py — this raises and refuses to start by
    # default (STRICT_FREE_ONLY=true) rather than silently billing.
    from src.rag.cost_guard import verify_free_models
    verify_free_models([GENERATOR_MODEL, FALLBACK_MODEL])

    # Supabase is the durable source now (this app never scrapes itself —
    # see module docstring); local disk is only the fallback. See
    # _load_latest_jobs() for the shared "prefer Supabase" logic used
    # here, in the periodic loop below, and in the admin reindex endpoint.
    jobs = _load_latest_jobs()
    logger.info(f"Loaded {len(jobs)} jobs at boot (source: {state['jobs_source']}).")

    state["jobs"] = jobs   # /api/status reads this instead of hitting disk/Supabase again

    if needs_reindex(jobs):
        run_ingestion(jobs=jobs)

    warm_up_analyzer()
    warm_up_generator()
    warm_up_guardrail()

    state["agent"] = JobMarketAgent()
    state["index_count"] = len(jobs)


async def _run_ingestion_locked(jobs: list[dict] | None = None) -> int:
    """
    Guarded by _reindex_lock so this can never run concurrently with
    itself — whether triggered by the periodic background loop below,
    a manual POST /api/reindex, or the post-scrape reindex.

    jobs=None (default, used by POST /api/reindex): loads from local
    disk, same as always — that endpoint's whole point is "reindex
    whatever's currently in data/current/jobs.json".

    jobs=<list>: embeds directly from what the caller already has in
    memory (used by the Supabase-sourced paths — cold boot, post-scrape)
    — no local file involved.

    The actual embedding/rebuild work is offloaded to a thread
    (asyncio.to_thread) so it can't block the event loop and stall every
    other in-flight request for however long a rebuild takes — the whole
    point of the blue-green swap (see vectorstore.py) is that live
    queries keep working DURING a rebuild, which only holds if the
    rebuild itself isn't hogging the same thread those queries need to
    run on.
    """
    async with _reindex_lock:
        new_count = await asyncio.to_thread(run_ingestion, jobs)
        state["index_count"] = new_count
        if jobs is not None:
            state["jobs"] = jobs
        return new_count


async def _periodic_reindex_loop() -> None:
    """
    Self-healing backstop. Scraping+sync now happens entirely on GitHub
    Actions (see scripts/daily_scrape_sync.py), which pings
    POST /api/admin/reindex-from-supabase right after a successful sync
    for near-immediate pickup. This loop exists for the case that ping
    never arrives — the Action didn't run, the network call failed, the
    Space was mid-restart — so a long-lived deployment still notices new
    data on its own within REINDEX_CHECK_INTERVAL_MINUTES, worst case,
    rather than silently serving stale data indefinitely until someone
    happens to notice.

    _load_latest_jobs() (prefers Supabase, falls back to local disk) is
    the same helper _bootstrap() and the admin endpoint use — this loop
    doesn't special-case anything about where data currently lives.

    The check itself (needs_reindex) is a cheap hash comparison against
    data already fetched — negligible cost regardless of how often this
    runs. Only calls the actual (thread-offloaded, lock-guarded) rebuild
    when something genuinely changed.
    """
    while True:
        await asyncio.sleep(REINDEX_CHECK_INTERVAL_MINUTES * 60)
        try:
            jobs = await asyncio.to_thread(_load_latest_jobs)
            if needs_reindex(jobs):
                new_count = await _run_ingestion_locked(jobs=jobs)
                logger.info(f"Background reindex complete — {new_count} documents.")
        except Exception:
            logger.exception("Background reindex check failed — will retry next interval.")


@asynccontextmanager
async def lifespan(app: FastAPI):
    _bootstrap()
    reindex_task = asyncio.create_task(_periodic_reindex_loop())
    yield
    reindex_task.cancel()


app = FastAPI(title="Job Market AI", lifespan=lifespan)

# Permissive CORS: the frontend is served from this same app in normal
# use, but this also allows opening static/index.html directly during
# local development without hitting cross-origin errors.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class ChatMessage(BaseModel):
    role:    str
    content: str


class ChatRequest(BaseModel):
    query:        str
    chat_history: list[ChatMessage] = []


@app.get("/api/status")
def get_status():
    """
    Everything app.py's sidebar shows: index count, model names, data
    freshness, source breakdown. Polled by the frontend on load.

    Reads state["jobs"] (populated in memory at boot and after every
    scrape+reindex) instead of hitting local disk — consistent with the
    rest of the app no longer treating local disk as the source of
    truth for job data. Falls back to local disk only if state["jobs"]
    was never populated (e.g. Supabase not configured and local disk
    itself came up empty).
    """
    jobs = state.get("jobs") or StorageManager().load_current_jobs()
    latest = max(jobs, key=lambda j: j.get("scraped_at", ""), default=None)

    return {
        "index_count":   state["index_count"],
        "total_jobs":    len(jobs),
        "data_source":   state.get("jobs_source", "unknown"),
        "last_scraped":  str(latest.get("scraped_at", ""))[:19] if latest else None,
        "sources":       _source_counts(jobs),
        "roles_tracked": len(TARGET_JOB_ROLES),
        "analyzer_model":  ANALYZER_MODEL,
        "generator_model": GENERATOR_MODEL,
        "final_k":         FINAL_K,
        "example_prompts": [
            "Show me AI Engineer jobs in Kolkata",
            "Data Scientist roles in Hyderabad from LinkedIn",
            "DevOps jobs posted this week",
            "What skills do Data Engineers need?",
            "How do I become a Cybersecurity Engineer?",
            "Compare remote vs on-site Data Analyst roles",
            "What's the salary range for Full-Stack Developers?",
        ],
    }


@app.post("/api/reindex")
async def reindex():
    new_count = await _run_ingestion_locked()
    return {"index_count": new_count}


@app.post("/api/admin/reindex-from-supabase")
async def reindex_from_supabase(authorization: str = Header(None)):
    """
    Called by the GitHub Actions workflow (see
    .github/workflows/daily-scrape.yml) immediately after it finishes
    scraping and pushing to Supabase — pulls that freshly-synced data
    straight from Supabase and reindexes, so new postings are searchable
    within seconds of the scrape finishing rather than waiting for the
    next REINDEX_CHECK_INTERVAL_MINUTES poll (see _periodic_reindex_loop,
    which still runs regardless, as a backstop in case this call itself
    fails to arrive).

    Deliberately does NOT scrape anything — scraping runs entirely on
    the GitHub Actions runner now (see scripts/daily_scrape_sync.py),
    never inside this app's container. That's the whole point of this
    endpoint replacing the old /api/admin/trigger-scrape: this call is a
    Supabase fetch + an embed/reindex pass (seconds to low minutes), not
    a 15-30 minute in-process Playwright run competing for this
    container's CPU with whoever's chatting at the same time.

    Same shared-secret bearer-token auth as before (ADMIN_TRIGGER_TOKEN).
    """
    token = os.getenv("ADMIN_TRIGGER_TOKEN")
    if not token or authorization != f"Bearer {token}":
        raise HTTPException(status_code=401, detail="Unauthorized")

    jobs = await asyncio.to_thread(_load_latest_jobs)
    if not needs_reindex(jobs):
        return {"status": "up_to_date", "index_count": state["index_count"]}

    new_count = await _run_ingestion_locked(jobs=jobs)
    return {"status": "reindexed", "index_count": new_count}


@app.post("/api/clear-cache")
def clear_cache():
    state["agent"].clear_cache()
    return {"ok": True}


@app.post("/api/chat")
async def chat(req: ChatRequest):
    """
    Streams the answer as Server-Sent Events. Two event types:
      data: {"chunk": "...", "intent": "...", "from_cache": bool}  — repeated per token/chunk
      data: {"done": true, "intent": "...", "from_cache": bool}    — exactly once, last

    `intent`/`from_cache` are included on every chunk event (not just
    the final "done" one) so the frontend can decide HOW to render the
    streamed markdown (e.g. only restructure it into job cards for
    intent="search") using the actual server-known intent, instead of
    guessing from text patterns in the markdown itself. This adds no
    extra computation: agent.chat_stream() already populates
    `result_info["intent"]` inside query_analyzer_node, which runs
    BEFORE the first chunk is ever yielded — so every chunk event below
    already has this value sitting in `result_info` for free.

    Reuses agent.chat_stream() directly — the same generator app.py
    passes to st.write_stream(). No pipeline logic lives in this file;
    this endpoint only adapts that generator's output into SSE framing.
    """
    if not state.get("jobs"):
        def _no_data_stream():
            msg = (
                "No job data yet.\n\n"
                "This app doesn't scrape itself — data comes from a daily "
                "GitHub Actions job that pushes to Supabase (see "
                "scripts/daily_scrape_sync.py). Either wait for the next "
                "scheduled run, trigger it manually from the repo's Actions "
                "tab, or call `POST /api/admin/reindex-from-supabase` once "
                "Supabase actually has data in it."
            )
            yield f"data: {json.dumps({'chunk': msg, 'intent': 'search', 'from_cache': False})}\n\n"
            yield f"data: {json.dumps({'done': True, 'intent': 'search', 'from_cache': False})}\n\n"
        return StreamingResponse(_no_data_stream(), media_type="text/event-stream")

    chat_history = [m.model_dump() for m in req.chat_history]
    result_info: dict = {}

    def _event_stream():
        for chunk in state["agent"].chat_stream(req.query, chat_history, result_info):
            yield f"data: {json.dumps({'chunk': chunk, **result_info})}\n\n"
        yield f"data: {json.dumps({'done': True, **result_info})}\n\n"

    return StreamingResponse(_event_stream(), media_type="text/event-stream")


# ── Static frontend ──────────────────────────────────────────────────────────
# Mounted last so it doesn't shadow the /api/* routes above.

app.mount("/static", StaticFiles(directory="static"), name="static")


@app.get("/")
def index():
    return FileResponse("static/index.html")
