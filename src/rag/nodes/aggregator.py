"""
Aggregator node — handles analytical and knowledge queries.

Used when the router sends intent="analytical" or intent="knowledge", e.g.:
  "What skills are most in demand for ML Engineer roles?"
  "Which companies hire the most Data Scientists in Bangalore?"
  "What skills do Data Engineers need?"

Instead of finding the best 5 matches (retriever's job), this node
loads a broader set of documents related to the user's topic and
passes them ALL to the generator so the LLM can reason across the
full dataset rather than cherry-picking one answer.

Strategy: same recall tools as retriever_node — query expansion +
hybrid search (BM25 keyword + semantic, fused) — at a wider k for
breadth, then dedup, then role/location filters applied in Python.
No reranking here because we WANT breadth, not precision.

k is AGGREGATOR_K_BASIC or AGGREGATOR_K_DETAILED (src/rag/config.py),
chosen per-query from filters["detail_level"] — most analytical/
knowledge questions don't need 40 full job descriptions in context to
answer briefly, and on local CPU inference that much unused context was
measurably the difference between a fast answer and a multi-minute wait.
Both constants are defined independently of CANDIDATE_K on purpose — the
old single AGGREGATOR_K was previously derived as CANDIDATE_K * 2 = 120,
which combined with full job descriptions produced prompts large enough
to silently exceed Ollama's context window. Kept as its own tunable knob
so search-intent retrieval (CANDIDATE_K/FINAL_K) and analytical/knowledge
breadth can each be tuned without affecting the other.

Dedup matters here just as much as in retriever_node: without it, the
same posting reachable under multiple near-duplicate URLs (LinkedIn
tracking params, reposts) would inflate its apparent weight in any
skill/company/count analysis, and would surface as literal repeated
entries in a knowledge-intent job listing.

Plain vector-only search was tried first and dropped: a question like
"What skills do Data Engineers need?" is phrased nothing like an actual
job posting, and role titles with heavy language overlap (Data Engineer /
Data Analyst / Data Scientist / ML Engineer) don't separate cleanly under
a lightweight embedding model on semantic similarity alone. BM25 catches
the exact role keywords cosine similarity blurs together, and query
expansion adds domain terms (e.g. "etl pipeline spark kafka airflow")
that plain job-title matching would otherwise miss.
"""

from langsmith import traceable

from src.rag.config import AGGREGATOR_K_BASIC, AGGREGATOR_K_DETAILED
from src.rag.hybrid_search import hybrid_search
from src.rag.query_expander import expand_query
from src.rag.job_utils import deduplicate_docs, filter_candidates_by_role
from src.rag.nodes.guardrail import get_cached_query_embedding
from src.logging_system import get_logger

logger = get_logger(__name__)

# Floor so a 3+-role comparison doesn't collapse to too few docs per
# role once total_k is divided evenly across them.
_MIN_PER_ROLE_K = 6

# The underlying hybrid_search call per role is done at a wider k than
# what's actually kept (per_role_cap below) — the role filter only keeps
# a fraction of any pool, so searching at exactly the final cap would
# often leave a role with too few (or zero) surviving matches even
# though plenty exist in the index. Widening the search itself is cheap
# (no cross-encoder rerank happens in this node, no LLM/embedding calls
# beyond the single hybrid_search already used elsewhere), while the
# final merged/serialized doc count stays capped at per_role_cap per
# role — so the generator's context size stays in the same bounds
# AGGREGATOR_K_BASIC/DETAILED already sets, regardless of how many
# roles are being compared.
_SEARCH_K_MULTIPLIER = 2


def _resolve_comparison_roles(filters: dict) -> list[str]:
    """
    Returns every distinct role relevant to this query. Reads
    filters["roles"] (populated by query_analyzer_node whenever a query
    names more than one supported role — see QueryAnalysis.roles and
    _detect_all_roles_from_query). Falls back to the single
    filters["role"] when only one (or zero) applies, so the existing
    single-role behavior below is unchanged for the common case.
    """
    roles = filters.get("roles") or []
    if len(roles) > 1:
        return roles
    role = (filters.get("role") or "").strip()
    return [role] if role else []


def _multi_role_search(
    expanded_query: str, roles: list[str], total_k: int, precomputed_vector: list | None = None
) -> list:
    """
    Runs one hybrid_search + role-filter pass PER role instead of a
    single shared top-k pool, then merges the results.

    WHY THIS EXISTS: "compare Data Scientist and Data Analyst jobs" was
    observed to produce an answer that only ever discussed Data
    Scientist. A single shared top-k pool ranks every candidate against
    the same blended query, and whichever role's postings happen to
    score higher overall (more of them scraped, or a closer semantic
    match to the query's exact wording) crowds out the other before the
    role filter downstream ever runs — so the "losing" role can end up
    with zero representation in that shared pool even when plenty of
    matching postings exist in the index. Retrieving and filtering per
    role first guarantees each named role gets a fair, bounded share of
    the total k budget regardless of how the roles rank against each
    other.

    Same hybrid_search/BM25 machinery as the single-role path, just
    called once per role — no new kind of expensive operation, so cost
    scales only with the (small) number of roles actually being compared,
    not with anything model-inference-bound.

    precomputed_vector, when given, is passed to EVERY per-role
    hybrid_search call below — since expanded_query is the same string
    each time, this turns what would otherwise be N separate embedding-
    model calls (one per role) into a single embed, reused N times. See
    aggregator_node for the one condition under which this is valid.
    """
    per_role_cap = max(total_k // len(roles), _MIN_PER_ROLE_K)
    search_k = per_role_cap * _SEARCH_K_MULTIPLIER

    merged: list = []
    seen_keys: set = set()

    for role in roles:
        try:
            pool = hybrid_search(expanded_query, k=search_k, precomputed_vector=precomputed_vector)
        except Exception:
            logger.exception(f"Aggregator multi-role search failed for role={role!r}.")
            continue
        pool = filter_candidates_by_role(pool, role)[:per_role_cap]

        added = 0
        for doc in pool:
            key = doc.metadata.get("url") or doc.page_content[:80]
            if key in seen_keys:
                continue
            seen_keys.add(key)
            merged.append(doc)
            added += 1
        logger.info(
            f"Aggregator multi-role search: role={role!r} contributed {added} doc(s) "
            f"(searched k={search_k}, capped at {per_role_cap})."
        )

    return merged


@traceable(name="aggregator_node", run_type="retriever")
def aggregator_node(state: dict) -> dict:
    """
    Reads: state["query"], state["filters"]
    Writes: state["retrieved_docs"]
    """

    query   = state["query"]
    filters = state.get("filters", {})

    # CHANGED: k now depends on detail_level instead of one fixed value —
    # see AGGREGATOR_K_BASIC/_DETAILED in config.py for why. Most queries
    # never ask for "detailed", so this is the token/latency win on the
    # common path.
    detail_level = filters.get("detail_level", "basic")
    k = AGGREGATOR_K_DETAILED if detail_level == "detailed" else AGGREGATOR_K_BASIC

    expanded = expand_query(query)
    if expanded != query:
        logger.info(f"Aggregator query expanded: {len(query)} → {len(expanded)} chars.")

    # Reuse the guardrail's already-computed embedding for this query
    # (see guardrail.get_cached_query_embedding()) instead of paying for
    # a second embedding-model forward pass on the same text — only
    # valid when expand_query() left the text unchanged, since a changed
    # string needs its own fresh embedding. In the multi-role path below,
    # this one vector gets reused across every per-role search call too.
    precomputed_vector = (
        get_cached_query_embedding(query) if expanded == query else None
    )

    # Multi-role comparison queries ("compare X and Y") need explicit
    # per-role retrieval — see _multi_role_search's docstring for why a
    # single shared top-k pool silently favours whichever role ranks
    # higher overall, producing one-sided "comparisons" that only ever
    # discuss one of the roles asked about. Everything else (the common,
    # single-role case) is completely unchanged from before.
    roles = _resolve_comparison_roles(filters)

    try:
        if len(roles) > 1:
            candidates = _multi_role_search(expanded, roles, k, precomputed_vector=precomputed_vector)
        else:
            candidates = hybrid_search(expanded, k=k, precomputed_vector=precomputed_vector)
    except Exception:
        logger.exception("Aggregator search failed.")
        return {"retrieved_docs": []}

    if not candidates:
        logger.warning("Aggregator: hybrid search returned no candidates.")
        return {"retrieved_docs": []}

    # Dedup before filtering — same two-pass logic retriever_node uses.
    # Without this, the same posting reachable under multiple near-duplicate
    # URLs (LinkedIn tracking params, reposts) would inflate its apparent
    # weight in any skill/company/count analysis, and would surface as
    # literal repeated entries in a knowledge-intent job listing.
    before_dedup = len(candidates)
    candidates   = deduplicate_docs(candidates)
    if len(candidates) < before_dedup:
        logger.info(f"Aggregator dedup removed {before_dedup - len(candidates)} duplicate(s).")

    # Single-role filter only applies when the multi-role path above
    # wasn't used — each role's own pool there was already filtered to
    # that role individually, so re-filtering the merged set here with
    # just one of those role names would wrongly drop every other role's
    # docs right back out again.
    if len(roles) <= 1:
        # Apply role filter — narrows to the specific role the user asked
        # about, without which broad topics (skills, salary, demand) drift
        # toward whatever roles dominate the corpus. Graceful degradation:
        # falls back to the unfiltered set if the filter would empty it out.
        role = (filters.get("role") or "").strip()
        if role:
            # Dynamic BM25-based match (see job_utils.filter_candidates_by_role)
            # instead of a hardcoded synonym table — a plain phrase substring
            # check misses most real compound titles ("AI/ML Engineer" doesn't
            # literally contain "ai engineer").
            role_filtered = filter_candidates_by_role(candidates, role)
            if role_filtered:
                candidates = role_filtered

    # Apply location filter to keep analysis geographically relevant.
    location = (filters.get("location") or "").strip().lower()
    if location:
        location_filtered = [
            d for d in candidates
            if location in (d.metadata.get("location") or "").lower()
        ]
        if location_filtered:
            candidates = location_filtered

    serialized = [
        {
            "page_content": doc.page_content,
            "metadata":     doc.metadata,
        }
        for doc in candidates
    ]

    logger.info(f"Aggregator: {len(serialized)} documents collected for analysis.")

    return {"retrieved_docs": serialized}
