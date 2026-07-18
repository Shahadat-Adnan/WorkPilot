"""
Hybrid search: BM25 (keyword) + Semantic (vector) → Reciprocal Rank Fusion.

Why hybrid beats either alone:
  Semantic search finds conceptually related docs but can miss exact keywords.
    "Python 3.11" → finds Python jobs but might rank a generic description
    higher than one that explicitly says "Python 3.11".

  BM25 nails exact keyword matches but has no semantic awareness.
    "data engineer" misses a posting that says "data pipeline developer"
    even though they're the same role.

  RRF combines both ranked lists into one. A doc that appears high in BOTH
  lists gets a very high combined score. A doc that only appears in one list
  still gets some credit. Best of both worlds.

RRF formula: score(d) = Σ 1 / (k + rank(d, list))
  k=60 is the standard constant from the original RRF paper (Cormack 2009).

BM25 is rebuilt lazily from the Chroma collection on first call and cached.
invalidate_bm25() is called by ingestion after a fresh index so the next
search uses the updated document set.

The cached retriever's k is updated on every call to match the k the
caller actually asked for (see hybrid_search()) — different callers
request different amounts (retriever_node uses CANDIDATE_K, aggregator_node
uses a larger AGGREGATOR_K), and BM25Retriever reads its k fresh at query
time, so one cached index correctly serves every caller instead of being
frozen at whatever k it happened to be built with.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor

from langchain_core.documents import Document
from langsmith import traceable

from src.rag.config import CANDIDATE_K
from src.rag.vectorstore import get_vectorstore
from src.logging_system import get_logger

logger = get_logger(__name__)

_bm25_retriever = None


def _get_bm25_retriever():
    global _bm25_retriever

    if _bm25_retriever is not None:
        return _bm25_retriever

    vs = get_vectorstore()
    if vs is None:
        return None

    try:
        from langchain_community.retrievers import BM25Retriever

        # Load all docs from Chroma to build the BM25 index.
        # With ≤450 docs this is instant and fits comfortably in memory.
        result = vs._collection.get(include=["documents", "metadatas"])

        raw_docs  = result.get("documents") or []
        raw_metas = result.get("metadatas") or [{}] * len(raw_docs)

        docs = [
            Document(page_content=text, metadata=meta or {})
            for text, meta in zip(raw_docs, raw_metas)
        ]

        if not docs:
            logger.warning("BM25: no documents found in collection.")
            return None

        _bm25_retriever = BM25Retriever.from_documents(docs, k=CANDIDATE_K)
        logger.info(f"BM25 index built from {len(docs)} documents.")
        return _bm25_retriever

    except Exception:
        logger.exception("Failed to build BM25 retriever — semantic-only fallback.")
        return None


def invalidate_bm25() -> None:
    """Reset BM25 singleton so it rebuilds from fresh docs after ingestion."""
    global _bm25_retriever
    _bm25_retriever = None
    logger.info("BM25 index invalidated — will rebuild on next search.")


@traceable(name="hybrid_search", run_type="retriever")
def hybrid_search(query: str, k: int = CANDIDATE_K, precomputed_vector: list | None = None) -> list[Document]:
    """
    Runs BM25 and semantic search in parallel then fuses the ranked lists
    using Reciprocal Rank Fusion. Falls back to semantic-only if BM25
    is unavailable (first run before index is built, import error, etc.).

    precomputed_vector: if the caller already has an embedding for this
    exact `query` string (see guardrail.get_cached_query_embedding() —
    refine_intent() embeds the raw query for its domain-similarity check
    on essentially every non-whitelisted query), pass it here to search
    by vector directly instead of paying for a second forward pass
    through the embedding model for text that's already been embedded
    once this request. Only correct when `query` here is the exact same
    string that was embedded — callers are responsible for that check
    (see retriever_node/aggregator_node, which only pass this through
    when query_expander.expand_query() left the text unchanged).
    """
    vs = get_vectorstore()
    if vs is None:
        return []

    bm25 = _get_bm25_retriever()
    if bm25 is not None:
        # BM25Retriever's k is a mutable field read fresh at query time
        # (self.vectorizer.get_top_n(..., n=self.k)), so updating it here
        # lets one cached retriever correctly serve callers that ask for
        # different k values (e.g. retriever_node's CANDIDATE_K vs
        # aggregator_node's larger AGGREGATOR_K) instead of silently
        # capping every call at whatever k it happened to be built with.
        bm25.k = k

    def _run_semantic() -> list[Document]:
        try:
            if precomputed_vector is not None:
                return vs.similarity_search_by_vector(precomputed_vector, k=k)
            return vs.similarity_search(query, k=k)
        except Exception:
            logger.exception("Semantic search failed.")
            return []

    def _run_bm25() -> list[Document]:
        if bm25 is None:
            return []
        try:
            return bm25.invoke(query)
        except Exception:
            logger.exception("BM25 search failed — using semantic only.")
            return []

    # Semantic and BM25 search are fully independent of each other, so
    # running them sequentially was pure wasted latency — one call was
    # always just waiting on the other. This is one of the bigger
    # per-query latency wins available without touching model choice.
    with ThreadPoolExecutor(max_workers=2) as executor:
        semantic_future = executor.submit(_run_semantic)
        bm25_future     = executor.submit(_run_bm25)
        semantic_results = semantic_future.result()
        bm25_results     = bm25_future.result()

    if not bm25_results:
        logger.info("Hybrid search: BM25 unavailable, using semantic only.")
        return semantic_results

    # ── Reciprocal Rank Fusion ────────────────────────────────────────────────
    combined = _rrf(semantic_results, bm25_results)
    logger.info(
        f"Hybrid search: {len(semantic_results)} semantic + "
        f"{len(bm25_results)} BM25 → {len(combined)} fused."
    )
    return combined[:k]


def _rrf(list_a: list[Document], list_b: list[Document], k: int = 60) -> list[Document]:
    """
    Reciprocal Rank Fusion (Cormack et al., 2009).
    k=60 is the standard constant — lower k amplifies rank differences.
    """
    scores:  dict[str, float]    = {}
    doc_map: dict[str, Document] = {}

    def _id(doc: Document) -> str:
        # URL is the best unique key; fall back to first 80 chars of content.
        return doc.metadata.get("url") or doc.page_content[:80]

    for rank, doc in enumerate(list_a, 1):
        did = _id(doc)
        scores[did]  = scores.get(did, 0.0) + 1.0 / (k + rank)
        doc_map[did] = doc

    for rank, doc in enumerate(list_b, 1):
        did = _id(doc)
        scores[did]  = scores.get(did, 0.0) + 1.0 / (k + rank)
        doc_map[did] = doc

    sorted_ids = sorted(scores, key=lambda d: scores[d], reverse=True)
    return [doc_map[did] for did in sorted_ids]
