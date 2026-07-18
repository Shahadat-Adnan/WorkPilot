---
title: WorkPilot
emoji: 🧭
colorFrom: red
colorTo: orange
sdk: docker
app_port: 7860
pinned: false
---

# WorkPilot

An end-to-end system for Indian tech job search: a Playwright scraper
that collects listings, and a LangGraph agent — served over FastAPI —
that answers questions about them.

Three parts:

1. **Scraping pipeline** — LinkedIn → validated, deduplicated `jobs.json` /
   `scraped_jobs.txt`. Runs on a GitHub Actions schedule, not inside the
   deployed app. Covered in detail below.
2. **Durable storage** — Supabase Postgres. The deployed app's local disk
   is ephemeral (wiped on redeploy or a sleep/wake cycle), so Supabase is
   the actual source of truth; local `jobs.json` is just a rebuildable
   cache.
3. **RAG / agent layer** — Supabase → Chroma vectorstore → a LangGraph
   agent (query analysis, hybrid retrieval, guardrails, generation) → a
   FastAPI backend that streams answers to the static HTML/CSS/JS chat
   UI in `static/`.

---

## How the scraper fits together

```
scripts/daily_scrape_sync.py   (GitHub Actions, once daily — see below)
  -> ScrapingPipeline.run_all_roles(location)   # sweeps all TARGET_JOB_ROLES
       -> for each role in TARGET_JOB_ROLES:
            for each site in SITE_REGISTRY:
              JobSiteScraper (Playwright)   -- fetches raw HTML
              JobParser (BeautifulSoup)     -- extracts fields from it
       -> JobValidator                      -- drops anything malformed
       -> deduplicate_jobs                  -- drops repeat URLs within this run
       -> StorageManager.persist(...)       -- archives old data, writes new (local, CI-runner-only)
  -> save_scrape_run() + prune_old_runs()   -- pushes straight to Supabase
```

```
src/
  config/
    settings.py          env-driven config (timeouts, delays, defaults)
    constants.py         paths, filenames, TARGET_JOB_ROLES, MAX_JOBS_PER_ROLE
    sites/               one file per job site — this is what you edit to add sources
      base.py            SiteConfig / SiteSelectors schema
      linkedin.py        LinkedIn guest search (active)
  scrappers/
    base_scraper.py      Playwright browser lifecycle, retries, logging
    job_site_scraper.py  generic engine driven by a SiteConfig
  parsers/
    job_parser.py        HTML -> dict, no browser dependency
    text_extractor.py    job dict -> readable text block (RAG-ready)
  storage/
    json_storage.py      reads/writes jobs.json
    raw_text_storage.py  reads/writes the raw memory .txt file
    archive_manager.py   copies + prunes old snapshots
    storage_manager.py   facade that ties the above three together
    supabase_store.py    durable storage — save_scrape_run / prune_old_runs / fetch_recent_jobs
  pipeline/
    scraping_pipeline.py  orchestrates the whole run
    deduplication.py      drops repeat URLs within one run
  validators/
    job_schema.py / job_validator.py    Pydantic schema + validation
  rag/                    see "RAG / Agent Layer" below
  exceptions/, logging_system/, utils/  shared infrastructure

main.py         local/ad-hoc scrape: single run, no Supabase side effects
scheduler.py    same pipeline, repeats on a fixed interval (local dev)

scripts/
  daily_scrape_sync.py   the ONLY thing that pushes to Supabase — full
                          role sweep, meant to run on GitHub Actions
                          (see .github/workflows/daily-scrape.yml), kept
                          deliberately separate from main.py so a stray
                          local `python main.py --query "..."` test run
                          can never pollute production data
  check_data.py       sanity check on data/current/jobs.json
  inspect_card.py     diagnose which selectors match/miss in a saved HTML dump
  find_element.py     locate known text in raw HTML and trace its container chain
```

Adding a new job site means adding one file under `src/config/sites/`
and registering it in `src/config/sites/__init__.py`. Nothing else changes.

---

## Job roles and extraction limits

`TARGET_JOB_ROLES` in `src/config/constants.py` defines the 12 roles the
pipeline scrapes on every run. `MAX_JOBS_PER_ROLE` (default 20) caps how
many jobs are collected per role per site before moving on.

To change which roles are scraped or how many are kept, edit those two
constants — nothing else needs to touch.

---

## Running the scraper locally

```bash
pip install -r requirements.txt
playwright install chromium

# Sweep all 12 roles (recommended — the normal mode)
python main.py

# Single role override
python main.py --query "Data Scientist" --location "Bangalore"

# Specific sites only
python main.py --sites linkedin
```

Output lands in `data/current/jobs.json` and `data/current/scraped_jobs.txt`.
This local path never touches Supabase — see "Daily scrape (production)" below
for the one that does.

```bash
python scheduler.py                          # all roles, every 6 hours
python scheduler.py --interval-hours 12     # all roles, every 12 hours
python scheduler.py --sites linkedin        # LinkedIn only, every 6 hours
```

---

## Daily scrape (production) — runs on GitHub Actions, not the app

`.github/workflows/daily-scrape.yml` runs once a day (`workflow_dispatch`
also lets you trigger it manually from the Actions tab):

```
GitHub Actions runner (ubuntu-latest, disposable, free)
  -> pip install -r requirements.txt && playwright install --with-deps chromium
  -> python scripts/daily_scrape_sync.py
       -> full role sweep (same ScrapingPipeline as local dev)
       -> save_scrape_run() + prune_old_runs()   -- pushes to Supabase
  -> POST /api/admin/reindex-from-supabase        -- tells the live app to
                                                       pull the fresh data
                                                       and reindex
```

This is deliberate: Playwright driving a real Chromium browser for
15-30 minutes is genuine CPU/memory load. Running it on GitHub's own
runner means the deployed app's container **never launches a browser
at all** — it only ever reads from Supabase and embeds/reindexes, so a
live chat user is never competing with a scrape for the same CPU.

Required GitHub repo secrets: `SUPABASE_URL`, `SUPABASE_KEY`,
`HF_SPACE_URL`, `ADMIN_TRIGGER_TOKEN` (same value as the Space's own
secret of the same name).

If the final reindex ping fails for any reason, that's logged but
doesn't fail the workflow — the data's already safely in Supabase, and
the app's own periodic reindex loop (`REINDEX_CHECK_INTERVAL_MINUTES`)
picks it up on its own regardless, just slightly later.

---

## The memory management model

Every run, `StorageManager.persist()` does three things in order:

1. Archives whatever's currently in `data/current/` (both `jobs.json`
   and `scraped_jobs.txt`) into `data/archive/`, timestamped.
2. Overwrites `data/current/` with the fresh batch.
3. Deletes archives beyond the retention window (`MAX_ARCHIVES_TO_KEEP`,
   default 5 per file type).

`data/raw/*.html` files (one per site per page) use fixed filenames
(e.g. `linkedin_page1.html`) and are overwritten in-place each run,
so that folder stays bounded to 2-3 files per active site.

`data/current/` always holds only the latest run. `data/archive/` holds
a short rolling history. This all lives on whichever machine ran the
scrape (locally, or the GitHub Actions runner) — it's local-disk
bookkeeping, separate from the Supabase sync described above.

On the Supabase side, `prune_old_runs()` keeps the last 5 scrape runs
(grouped by `run_id`), deleting anything older — at ~200-300 jobs/run
this stays well under Supabase's 500MB free-tier database cap
indefinitely.

---

## Diagnosing selector failures

When a scrape comes back with 0 results from a site, the first step is:

```bash
python scripts/inspect_card.py linkedin
```

This reads the HTML dump the scraper just saved and tells you exactly
which selectors matched, which missed, and what the page actually
contained. A one-line edit in the relevant `src/config/sites/*.py` file
is usually enough to fix it.

---

## Running the tests

```bash
pytest tests/ -v
```

Tests don't hit the network. `test_job_parser.py` runs against HTML
fixtures and `test_storage.py` runs against `tmp_path`. They confirm
the parsing and archiving logic is correct; they can't confirm live
selectors still match what's on each site today — `inspect_card.py`
does that.

---

## Known limitations

- **Selectors are best-effort.** Job sites change their markup without
  warning. If a scrape returns 0 results, run `inspect_card.py` to
  find out which selector stopped matching and update it.
- **LinkedIn is rate-limit prone.** Its guest job search rate-limits
  fairly quickly, and individual job pages mostly redirect to a login
  wall, so `fetch_full_description` is `False` for LinkedIn and it uses
  a short generated description instead of a real snippet.
- **Deduplication is within a run only.** `deduplicate_jobs` drops
  repeat URLs within one scrape. It deliberately doesn't compare
  against previous runs — every run is an independent snapshot (the
  cross-run dedup, by URL, happens later in `fetch_recent_jobs()` on
  the Supabase read path).
- **Anti-bot detection is reported, not defeated.** `BlockedByWebsiteException`
  is raised when a captcha/denial page is detected. The other sites in
  the run keep going; only the blocked one stops.

---

# RAG / Agent Layer

Turns the scraped job data into a chat interface.

## How it fits together

```
Supabase (job_postings table)
  -> api.py's _load_latest_jobs()   pulls latest, deduped by URL, straight into memory
       -> ingestion.py            chunk + embed -> Chroma (blue-green collection swap)
            -> vectorstore.py     lazy singleton accessors for the Chroma store + embedder
            -> hybrid_search.py   BM25 + semantic search, fused via Reciprocal Rank Fusion

api.py (FastAPI) — never scrapes, only reads + embeds
  -> JobMarketAgent (src/rag/agent.py)     compiled LangGraph graph + response cache
       START -> query_analyzer -> [router] -> retriever  -> generator -> END
                                            \-> aggregator /
                                            \-> guardrail  -> END

  -> /api/chat                      streams the answer as SSE, reusing agent.chat_stream()
  -> /api/status                    index count, model names, data freshness, source breakdown
  -> /api/reindex                   forces a rebuild from local disk (dev convenience)
  -> /api/admin/reindex-from-supabase   pulls latest from Supabase + reindexes (bearer-token protected;
                                          called by the daily-scrape workflow, see above)
  -> /api/clear-cache               clears the agent's response cache
  -> static/                        the chat UI (index.html / script.js / style.css)
```

```
src/rag/
  agent.py              JobMarketAgent — builds/compiles the LangGraph graph,
                         wraps it with an exact-match response cache, exposes
                         .chat() (sync) and .chat_stream() (SSE-friendly generator)
  config.py             every RAG constant in one place — models, k values,
                         OpenRouter/Ollama endpoints, .env loading
  cost_guard.py          verifies GENERATOR_MODEL/FALLBACK_MODEL are still
                         actually free on OpenRouter's live catalog at
                         startup — refuses to boot otherwise (STRICT_FREE_ONLY)
  ingestion.py          jobs -> Chroma, via a blue-green collection swap
                         so live queries keep working during a rebuild
  vectorstore.py        lazy singletons for the Chroma store and the embedder
  hybrid_search.py      BM25 + semantic search fused with Reciprocal Rank Fusion
  query_expander.py     rule-based synonym expansion (no LLM call) for recall
  skill_extractor.py    curated tech-skill matcher, run at ingestion time
  job_utils.py          shared helpers: is_remote, dedup, role-title matching,
                         recency scoring — used by retriever/aggregator/generator
  nodes/
    query_analyzer.py   LLM-based intent/role/location extraction, with a
                         deterministic keyword/regex fallback for whatever
                         the small analyzer model misses
    router.py           conditional-edge function, no LLM cost — sends the
                         query to retriever / aggregator / guardrail
    retriever.py         full search-intent pipeline: query expansion ->
                         hybrid search -> dedup -> source/freshness/skills/
                         role filters -> reranked, recency-blended priority merge
    aggregator.py        broad-recall path for analytical/knowledge intents —
                         same recall tools as retriever, wider k, no reranking
    generator.py         search intent renders deterministically from metadata
                         (no LLM call); analytical/knowledge intents call
                         GENERATOR_MODEL (OpenRouter), falling back to
                         FALLBACK_MODEL if that call fails
    guardrail.py         short-circuits off-topic or unsupported-role queries
                         before any retrieval or generation happens
```

## Models

| Purpose | Model | Where it runs |
|---|---|---|
| Query analysis | `llama3.2:1b` | Local, via Ollama -- every single query, including guardrail-blocked ones |
| Answer generation (primary) | `openai/gpt-oss-20b:free` | OpenRouter |
| Answer generation (fallback) | `google/gemma-4-31b-it:free` | OpenRouter -- used only if the primary call fails |
| Embeddings | `BAAI/bge-small-en-v1.5` | Local |
| Reranking | `cross-encoder/ms-marco-MiniLM-L-6-v2` | Local |

All of the above, plus retrieval widths (`CANDIDATE_K`, `FINAL_K`,
`AGGREGATOR_K_BASIC`/`_DETAILED`), OpenRouter timeout/retry budget, and
cache size are defined in `src/rag/config.py` -- that file's comments
explain the reasoning behind each current value.

`cost_guard.py` checks the two OpenRouter model IDs against the live
`/api/v1/models` catalog at every startup, since free-tier listings can
be repriced or retired without notice. `STRICT_FREE_ONLY=true` (the
default) refuses to start if either model isn't actually free anymore,
rather than silently drawing down a balance.

## Deployment (Hugging Face Spaces, Docker SDK)

`Dockerfile` + `entrypoint.sh` build a single container that:
- installs Ollama and bakes in `llama3.2:1b` at build time (the only
  local model -- generation is a remote OpenRouter call)
- does **not** install Playwright/Chromium -- this container never scrapes
- on start, waits for Ollama to actually be ready, then hands off to
  `uvicorn api:app --host 0.0.0.0 --port 7860` (port fixed by HF Spaces)

Required Space secrets (see `env.example` for the full list with
explanations): `OPENROUTER_API_KEY`, `SUPABASE_URL`, `SUPABASE_KEY`,
`ADMIN_TRIGGER_TOKEN`, optionally `HF_TOKEN` and the LangSmith tracing
vars.

## Running it locally

```bash
ollama pull llama3.2:1b

# Needs SUPABASE_URL/SUPABASE_KEY in .env to pull real data, or
# data/current/jobs.json from a local scrape (see above) as a fallback
uvicorn api:app --reload --port 8000
```

Visit `http://localhost:8000` for the chat UI.
