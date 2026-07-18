"""
Retriever node — full production retrieval pipeline.

Flow per query:
  1. Query Expansion   — appends synonyms/related terms for better recall
  2. Hybrid Search     — BM25 + semantic search fused via RRF
  3. Deduplication     — URL-based + title+company+location signature dedup
  4. Source Filter     — "LinkedIn only" if user specified a platform
  5. Freshness Filter  — "today" / "this week"
  6. Skills Filter     — must mention specific tech skills if user asked
  7. Role Filter       — must actually match the requested role (see below)
  8. Priority Merge    — city-first, then remote to fill remaining slots,
                         all buckets scored in one batched cross-encoder
                         call blended with posting recency (see below)

Output: up to FINAL_K serialized doc dicts into state["retrieved_docs"]
        (see src/rag/config.py for the current value).
        City-specific jobs always appear before remote/WFH jobs.

Role filter (step 7) is deliberately STRICT — unlike steps 4-6, it does
NOT gracefully degrade to the unfiltered set when filtering leaves too
few results. Before this existed, the role the analyzer extracted was
never actually checked against candidates at all — hybrid search's
ranking was the only signal, a soft one, so semantically-similar-but-
wrong-role jobs (e.g. Data Engineer / Software Engineer ranking for a
"Data Science" query, since they share heavy vocabulary overlap) would
get swept into the remote/other backfill just to pad the result count
up toward FINAL_K. Asking for "Data Science jobs" and getting Software
Engineer postings padded in to hit a round number is exactly that bug.
Showing 6 genuinely-matching jobs is correct behavior now, even though
that's fewer than FINAL_K — it is NOT something to "fix" by relaxing
this filter back to graceful degradation.

The match itself is token-based (see job_utils.title_matches_role), not
a literal phrase match — an earlier version checked "ai engineer" as
one unbroken substring, which fails against nearly every real compound
title ("AI/ML Engineer", "AI / ML Engineer") and was the actual cause
of severe recall loss for common queries. Token matching fixes that
while keeping the strict, no-padding behavior above.

Step 8's ranking blends cross-encoder relevance with posting recency
(see job_utils.recency_score) so a job posted 2 days ago is preferred
over an equally-relevant one posted weeks ago, instead of ranking on
relevance alone and leaving posting age invisible to the order. All
buckets are also scored in a single batched cross-encoder call instead
of one call per bucket, cutting reranking overhead roughly 3x.
"""

from __future__ import annotations

from langsmith import traceable

from src.rag.config import CANDIDATE_K, FINAL_K, RERANKER_MODEL, HF_TOKEN
from src.rag.hybrid_search import hybrid_search
from src.rag.query_expander import expand_query
from src.rag.job_utils import is_remote, deduplicate_docs, filter_candidates_by_role, recency_score
from src.rag.nodes.guardrail import get_cached_query_embedding
from src.logging_system import get_logger

logger = get_logger(__name__)

# How much weight recency gets versus relevance when ranking within a
# bucket. 0.3 means relevance still dominates — this nudges newer
# postings ahead of older ones with similar relevance, it doesn't let
# posting date override a much better match. Tune here if results still
# skew too old/too new after real usage.
_RECENCY_WEIGHT = 0.3

_reranker = None


def _get_reranker():
    global _reranker
    if _reranker is None:
        from sentence_transformers import CrossEncoder
        logger.info(f"Loading reranker '{RERANKER_MODEL}' (first call only)…")
        _reranker = CrossEncoder(RERANKER_MODEL, token=HF_TOKEN) if HF_TOKEN else CrossEncoder(RERANKER_MODEL)
    return _reranker


# ── Main node ─────────────────────────────────────────────────────────────────

@traceable(name="retriever_node", run_type="retriever")
def retriever_node(state: dict) -> dict:
    query   = state["query"]
    filters = state.get("filters", {})

    # Step 1 — Expand query for better recall
    expanded = expand_query(query)
    if expanded != query:
        logger.info(f"Query expanded: {len(query)} → {len(expanded)} chars.")

    # Reuse the guardrail's already-computed embedding for this query
    # (see guardrail.get_cached_query_embedding()) instead of paying for
    # a second embedding-model forward pass on the same text — only
    # valid when expand_query() left the text unchanged, since a changed
    # string needs its own fresh embedding.
    precomputed_vector = (
        get_cached_query_embedding(query) if expanded == query else None
    )

    # Step 2 — Hybrid search (BM25 + semantic + RRF)
    candidates = hybrid_search(expanded, k=CANDIDATE_K, precomputed_vector=precomputed_vector)

    if not candidates:
        logger.warning("Hybrid search returned no candidates.")
        return {"retrieved_docs": []}

    # Step 3 — Deduplicate
    before_dedup = len(candidates)
    candidates   = deduplicate_docs(candidates)
    if len(candidates) < before_dedup:
        logger.info(f"Dedup removed {before_dedup - len(candidates)} duplicate(s).")

    # Step 4 — Source filter
    candidates = _apply_source_filter(candidates, filters)

    # Step 5 — Freshness filter
    candidates = _apply_freshness_filter(candidates, filters)

    # Step 6 — Skills filter
    candidates = _apply_skills_filter(candidates, filters)

    # Step 7 — Role filter (STRICT — no graceful degradation, see
    # module docstring for why). If nothing survives, that's the
    # honest answer: no jobs actually match the requested role.
    before_role_filter = len(candidates)
    candidates = _apply_role_filter(candidates, filters)
    if len(candidates) < before_role_filter:
        logger.info(
            f"Role filter: {before_role_filter} → {len(candidates)} "
            f"(removed {before_role_filter - len(candidates)} non-matching-role candidate(s))."
        )

    if not candidates:
        logger.info("No candidates match the requested role after filtering.")
        return {"retrieved_docs": []}

    # Step 8 — Priority merge (city-first → remote → other, reranked per bucket)
    top_docs = _priority_merge(query, candidates, filters)

    serialized = [
        {"page_content": doc.page_content, "metadata": doc.metadata}
        for doc in top_docs
    ]

    city_count   = sum(1 for d in serialized
                       if (filters.get("location") or "").lower()
                       in (d["metadata"].get("location") or "").lower())
    remote_count = sum(1 for d in serialized
                       if is_remote(d["metadata"].get("location") or ""))

    logger.info(
        f"Retriever: {len(serialized)} final docs "
        f"({city_count} city-specific, {remote_count} remote/WFH)."
    )

    return {"retrieved_docs": serialized}


# ── Steps 4-6: Filters ────────────────────────────────────────────────────────

def _apply_source_filter(candidates, filters: dict):
    source = (filters.get("source") or "").strip().lower()
    if not source:
        return candidates
    filtered = [d for d in candidates
                if d.metadata.get("source", "").lower() == source]
    return filtered if filtered else candidates  # graceful degradation


def _apply_freshness_filter(candidates, filters: dict):
    freshness = filters.get("freshness", "any")
    if freshness == "today":
        kw    = ["hour", "minute", "just now", "today"]
        fresh = [d for d in candidates
                 if any(k in (d.metadata.get("posted_at") or "").lower() for k in kw)]
        return fresh if fresh else candidates
    if freshness == "this_week":
        stale = ["month", "weeks ago", "week ago", "30 days"]
        week  = [d for d in candidates
                 if not any(k in (d.metadata.get("posted_at") or "").lower() for k in stale)]
        return week if week else candidates
    return candidates


def _apply_skills_filter(candidates, filters: dict):
    skills = [s.lower() for s in (filters.get("skills") or [])]
    if not skills:
        return candidates
    filtered = [d for d in candidates
                if any(s in d.page_content.lower() for s in skills)]
    return filtered if filtered else candidates


def _apply_role_filter(candidates, filters: dict):
    """
    Unlike the other filters above, this one does NOT fall back to the
    unfiltered set when filtering leaves few or zero results — that
    graceful-degradation pattern is exactly what let wrong-role jobs
    (Data Engineer, Software Engineer, etc.) get padded into results
    for a "Data Science" query. If only 6 jobs actually match the role,
    6 is the correct answer, not 15 with 9 unrelated ones mixed in.

    Match is a dynamic, corpus-driven BM25 comparison against titles
    (job_utils.filter_candidates_by_role), not a hardcoded synonym
    table — e.g. role="Data Scientist" matches "Senior Data Scientist"
    and "Data Scientist II", and role="AI Engineer" matches "AI/ML
    Engineer" and "AI Developer" — but never "Data Engineer" or
    "Machine Learning Engineer", which don't share the role's
    discriminating terms.
    """
    role = (filters.get("role") or "").strip()
    if not role:
        return candidates
    return filter_candidates_by_role(candidates, role)


# ── Step 7: Priority merge ────────────────────────────────────────────────────

def _bucket(doc, location: str) -> str:
    doc_loc = (doc.metadata.get("location") or "").lower()
    if location and location in doc_loc:
        return "city"
    if is_remote(doc_loc):
        return "remote"
    return "other"


@traceable(name="rerank_cross_encoder", run_type="chain")
def _score_relevance_and_recency(query: str, docs: list) -> dict:
    """
    Returns {id(doc): combined_score}, blending cross-encoder relevance
    with posting recency (see job_utils.recency_score) so a newer
    posting is favoured over an equally-relevant older one, instead of
    ranking on relevance alone and leaving posting date invisible.

    Runs ONE batched reranker.predict() call across every bucket
    combined, instead of one call per bucket (city/remote/other) as
    before — CrossEncoder.predict() has fixed per-call overhead
    (tokenizer batching, model dispatch) that was previously paid up to
    three times per query for no benefit, since the buckets are disjoint
    and could always be scored together then split back apart.
    """
    if not docs:
        return {}
    if len(docs) == 1:
        return {id(docs[0]): 1.0}

    try:
        reranker   = _get_reranker()
        pairs      = [(query, doc.page_content) for doc in docs]
        raw_scores = reranker.predict(pairs)
    except Exception:
        logger.exception("Reranking failed — using recency-only ordering.")
        raw_scores = [0.0] * len(docs)

    lo, hi = min(raw_scores), max(raw_scores)
    spread = hi - lo

    scored = {}
    for score, doc in zip(raw_scores, docs):
        relevance = (score - lo) / spread if spread > 1e-9 else 1.0
        recency   = recency_score(doc.metadata.get("posted_at"))
        scored[id(doc)] = (1 - _RECENCY_WEIGHT) * relevance + _RECENCY_WEIGHT * recency

    return scored


def _priority_merge(query: str, candidates: list, filters: dict) -> list:
    location = (filters.get("location") or "").strip().lower()

    city_docs   = [d for d in candidates if _bucket(d, location) == "city"]
    remote_docs = [d for d in candidates if _bucket(d, location) == "remote"]
    other_docs  = [d for d in candidates if _bucket(d, location) == "other"]

    # CHANGED: when the user asked for a specific city, a job that's
    # neither in that city NOR remote/WFH isn't a real match for what they
    # asked — it's the "other" bucket, i.e. some unrelated location. The
    # old behaviour backfilled "other" up to FINAL_K whenever city+remote
    # didn't reach the quota, which is exactly what produced reports like
    # "I asked for Data Analyst jobs in Kolkata and got Mumbai jobs." Same
    # "honest partial results over padded ones" principle the strict role
    # filter already applies (see retriever_node's module docstring) —
    # showing 3 genuine Kolkata/remote matches is correct, not something
    # to "fix" by padding in Mumbai postings to make the count look better.
    #
    # Only skip the "other" bucket when a location was actually requested.
    # A fully generic query ("show me jobs") has no city to be "other"
    # relative to, so it still gets that bucket as a last-resort fill.
    include_other = not location

    # Score only the buckets we'll actually use — skips wasted reranker
    # compute on "other" bucket docs when they're not going to be shown,
    # on top of fixing the correctness bug above.
    all_docs = city_docs + remote_docs + (other_docs if include_other else [])
    scored   = _score_relevance_and_recency(query, all_docs)

    def _sort_bucket(bucket_docs: list) -> list:
        return sorted(bucket_docs, key=lambda d: scored.get(id(d), 0.0), reverse=True)

    city_ranked   = _sort_bucket(city_docs)
    remote_ranked = _sort_bucket(remote_docs)

    result: list = list(city_ranked)

    remaining = FINAL_K - len(result)
    if remaining > 0:
        result += remote_ranked[:remaining]

    if include_other:
        other_ranked = _sort_bucket(other_docs)
        remaining = FINAL_K - len(result)
        if remaining > 0:
            result += other_ranked[:remaining]

    return result[:FINAL_K]
