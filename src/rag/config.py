"""
RAG layer configuration — all constants for the Ollama-backed pipeline
live here in one place: vectorstore path, embedding/reranker models,
retrieval parameters, LLM model names, and the Ollama endpoint.

Setup:
    1. Install Ollama: https://ollama.com/download
    2. Pull the model: ollama pull gemma3:4b
    3. Ollama starts automatically on localhost:11434

Also loads .env here (not just in src/config/settings.py, which is
scraper-only and never gets imported by api.py or app.py — so a
HF_TOKEN or LANGCHAIN_API_KEY in .env was silently never reaching the
RAG server at all). This module is imported by every RAG node
(vectorstore, retriever, aggregator, generator, guardrail,
query_analyzer, agent), so loading .env here — first — guarantees those
keys are set before anything tries to read them, regardless of whether
the process started via api.py, app.py, ingestion, or a test.
load_dotenv() is safe to call more than once (idempotent, a no-op after
the first successful load), so this doesn't conflict with settings.py
also calling it for the scraper's own env vars.
"""

import os

from dotenv import load_dotenv

from src.config.constants import BASE_DIR

load_dotenv(BASE_DIR / ".env")

VECTORSTORE_DIR   = BASE_DIR / "data" / "vectorstore"
CHROMA_COLLECTION = "job_market"

# ── External API keys (from .env) ───────────────────────────────────────────
#
# HF_TOKEN — not required for the models this project uses today (bge-
# small and the MiniLM cross-encoder are both public, no permission
# needed), but without it every model download is an anonymous request
# to the HF Hub, which is more aggressively rate-limited than an
# authenticated one. Matters most on a fresh deploy (Oracle Cloud) doing
# a cold model download — set this to avoid getting throttled there.
# Passed explicitly to the embedder/reranker in vectorstore.py and
# retriever.py rather than relying on huggingface_hub's automatic env
# var pickup, so it's obvious from reading those files where it's used.
HF_TOKEN = os.getenv("HF_TOKEN") or os.getenv("HUGGINGFACE_API_KEY") or None

# LANGCHAIN_API_KEY / LANGCHAIN_TRACING_V2 / LANGCHAIN_PROJECT — LangSmith
# tracing. No code here needs to read these directly: LangChain/LangGraph
# check os.environ for them automatically on every traced call, so simply
# having them set (via .env, loaded above) is enough to turn tracing on.
# This constant exists only so api.py can log whether tracing is active
# at startup, since there's otherwise no visible confirmation it worked.
LANGSMITH_TRACING_ENABLED = os.getenv("LANGCHAIN_TRACING_V2", "").lower() == "true"

# BAAI/bge-small-en-v1.5 — chosen over the earlier all-MiniLM-L6-v2
# because it's trained with an asymmetric query/passage objective, which
# matches this project's actual retrieval shape: a short question
# ("ai jobs in bengaluru") against a long passage (a full job posting).
# MiniLM is a general-purpose sentence-similarity model with no such
# query/passage distinction. Similar size/CPU cost to MiniLM (33M vs
# 23M params), so this shouldn't meaningfully change per-query latency.
#
# IMPORTANT — requires a full reindex after changing this. Chroma
# stores fixed vectors written by whatever model was active at
# ingestion time; mixing MiniLM-written vectors with a bge query
# embedding makes similarity search meaningless. Delete
# data/vectorstore/ and re-run ingestion (see vectorstore.py's
# get_embeddings() for the matching HuggingFaceBgeEmbeddings change).
# Also re-check guardrail.py's _OFFTOPIC_OVERRIDE_THRESHOLD /
# _ONTOPIC_RESCUE_THRESHOLD afterward — those were set for MiniLM's
# typical cosine-similarity spread and bge's may differ.
EMBEDDING_MODEL = "BAAI/bge-small-en-v1.5"
RERANKER_MODEL  = "cross-encoder/ms-marco-MiniLM-L-6-v2"

LLM_TEMPERATURE   = 0
CANDIDATE_K       = 60
FINAL_K           = 10
MAX_SYSTEM_TOKENS = 150
CACHE_SIZE        = 50

# Analytical/knowledge queries used to derive this as CANDIDATE_K * 2 (120),
# which combined with full job descriptions produced prompts of ~30K+
# tokens — comfortably past Ollama's default context window, meaning the
# model was very likely silently truncating most of that data rather than
# actually reasoning over it. Kept independent of CANDIDATE_K on purpose:
# search-intent retrieval quality (CANDIDATE_K/FINAL_K) must never move
# just because the analytical path's breadth needs tuning, or vice versa.
#
# CHANGED: split into a basic/detailed pair instead of one fixed value.
# "Basic" is the default for every analytical/knowledge query (see
# query_analyzer's _detect_detail_level) — most questions don't need 40
# full job descriptions in context to answer briefly, and on local CPU
# inference (gemma3:4b, no GPU) that much context was measurably the
# difference between a fast answer and a 2-minute wait with nothing
# streamed back. "Detailed" only kicks in when the query explicitly asks
# for it ("detailed", "elaborate", "in-depth", etc.), same trigger the
# basic/detailed system-prompt split in generator.py already uses — so
# breadth and prose length scale together instead of paying the wide-
# context cost on every single query regardless of what was asked for.
AGGREGATOR_K_BASIC    = 15
AGGREGATOR_K_DETAILED = 30

# Kept for backward compatibility with anything importing AGGREGATOR_K
# directly (and the existing test asserting its value) — equal to the
# "detailed" tier, which is what the old single constant actually was.
AGGREGATOR_K = AGGREGATOR_K_DETAILED

# llama3.2:1b stays LOCAL via Ollama, in every environment (dev AND the
# deployed HF Space) — intent/role/location extraction is a simple
# structured-output classification task, not something that needs
# API-model latency/cost, and the analyzer call runs on EVERY single
# query, including ones that end up hitting the guardrail. Keeping it
# local means this fixed per-query cost is free and has no network
# dependency.
#
# Real tradeoff, not a free lunch: a much smaller model can be less
# reliable at classification than a bigger one. If you notice role/
# location extraction or off_topic/unsupported_role detection getting
# noticeably worse, that's this model choice — the fix is trying a
# different small local model.
#
# Requires a one-time `ollama pull llama3.2:1b` before first use (and
# baked into the HF Space's Docker image for deployment, so it doesn't
# need to be pulled at container start).
ANALYZER_MODEL  = "llama3.2:1b"

# ── Generator: OpenRouter (API), main + fallback ────────────────────────────
#
# CHANGED: generator moved off local Ollama (gemma3:4b) to OpenRouter-
# hosted models. The reasoning task (analytical/knowledge synthesis)
# benefits from a stronger model than local CPU inference can comfortably
# serve, and running it as an API call also means the deployed Space
# doesn't need a heavy local model resident in RAM for generation — only
# the 1B analyzer stays local (see ANALYZER_MODEL above).
#
# GENERATOR_MODEL is the primary model for every analytical/knowledge
# call. FALLBACK_MODEL is only used if the primary call raises (timeout,
# rate limit, provider error, etc.) — see generator.py's try/except.
# Both are OpenRouter model IDs, not Ollama tags.
OPENROUTER_API_KEY  = os.getenv("OPENROUTER_API_KEY")
OPENROUTER_BASE_URL = "https://openrouter.ai/api/v1"
GENERATOR_MODEL     = os.getenv("GENERATOR_MODEL", "nvidia/nemotron-3.5-lightning:free")
FALLBACK_MODEL      = os.getenv("FALLBACK_MODEL", "prime-intellect/intellect-4:free")

# Per-attempt timeout and retry count, applied identically to BOTH the
# main and fallback OpenRouter clients (see generator.py's
# _get_generator/_get_fallback_generator). langchain_openai's ChatOpenAI
# passes these straight through to the underlying OpenAI-compatible HTTP
# client, which handles the retry loop itself — no manual retry code
# needed here.
#
# Worst-case total wait before the user sees an error: up to
# OPENROUTER_MAX_RETRIES+1 attempts on the main model, THEN up to
# OPENROUTER_MAX_RETRIES+1 attempts on the fallback, each capped at
# OPENROUTER_TIMEOUT_SECONDS — i.e. (2+1)*20s + (2+1)*20s = 120s worst
# case with these defaults. That's a real tradeoff: raising retries/
# timeout makes transient blips more likely to self-heal, but raises
# how long a genuinely-down request can hang before failing. Tune both
# together, not in isolation.
OPENROUTER_TIMEOUT_SECONDS = 20
OPENROUTER_MAX_RETRIES     = 2

# How long Ollama keeps a model loaded in memory after the last request
# before unloading it. Ollama's own default is 5 minutes — if there's
# ANY gap longer than that between queries, the next request pays the
# full model-load cost again, which is a large chunk of what shows up
# as "cold start" latency. "30m" trades a bit of idle RAM/VRAM for not
# repeatedly re-paying that cost. Use "-1" to never unload at all.
OLLAMA_KEEP_ALIVE = "30m"

# NOTE: no longer consumed by generator.py — the generator now calls
# OpenRouter (see GENERATOR_MODEL/FALLBACK_MODEL above), which manages
# its own context window server-side, so there's no local num_ctx to
# set. Left defined (not deleted) only because it's still imported
# elsewhere (see test_analytical_optimization.py) — if nothing ends up
# needing it going forward, it's safe to remove, but that's your call,
# not something I'll do unasked.
GENERATOR_NUM_CTX = 8192

OLLAMA_BASE_URL = "http://localhost:11434"

# How often the long-running api.py process re-checks whether job data
# changed and reindexes if so. This is a self-healing BACKSTOP, not the
# primary update path — GitHub Actions already pings
# POST /api/admin/reindex-from-supabase directly right after every daily
# scrape, so this loop only matters if that ping never arrives (the
# Action didn't run, the network call failed, the Space was mid-restart).
#
# The check itself (src.rag.ingestion.needs_reindex) is a cheap hash
# comparison against data already in memory, but when Supabase is
# configured, GETTING that data means a real network round-trip
# (fetch_recent_jobs() — up to 5 runs' worth of rows) every time this
# fires. Data only actually changes once a day; there's no reason to
# pay that Supabase read 48x/day (every 30 min) for a value that's
# stable the other 47 checks. 2 hours (12 checks/day) still catches a
# failed ping well within the same day, at a fraction of the reads.
REINDEX_CHECK_INTERVAL_MINUTES = 120
