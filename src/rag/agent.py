"""
JobMarketAgent — LangGraph agent definition, Ollama-backed, $0 per query.

Graph structure:
  START → query_analyzer → [router] → retriever  → generator → END
                                    ↘ aggregator ↗
                                    ↘ guardrail  → END  (off-topic /
                                                  unsupported-role queries
                                                  skip retriever, aggregator,
                                                  AND generator entirely —
                                                  see guardrail.py)

JobMarketAgent wraps the compiled graph with:
  - An exact-match response cache (CACHE_SIZE most recent queries)
  - .chat() — the original synchronous interface, unchanged
  - .chat_stream() — yields the answer incrementally as it's generated,
    for analytical/knowledge queries (see its docstring for why this
    can't just be "stream the compiled graph" — LangGraph's node-based
    model doesn't support streaming partway through a single node, so
    this manually replicates the graph's routing instead of reusing it)
"""

from __future__ import annotations

from collections import OrderedDict
from typing import TypedDict

from langgraph.graph import StateGraph, END, START
from langsmith import traceable

from src.rag.config import CACHE_SIZE
from src.rag.nodes.query_analyzer import query_analyzer_node
from src.rag.nodes.router          import route_query
from src.rag.nodes.retriever       import retriever_node
from src.rag.nodes.aggregator      import aggregator_node
from src.rag.nodes.generator       import generator_node, stream_generator_answer
from src.rag.nodes.guardrail       import guardrail_node
from src.logging_system import get_logger

logger = get_logger(__name__)


class AgentState(TypedDict):
    query:          str
    intent:         str
    filters:        dict
    retrieved_docs: list[dict]
    answer:         str
    chat_history:   list[dict]


def _build_graph():
    workflow = StateGraph(AgentState)

    workflow.add_node("query_analyzer", query_analyzer_node)
    workflow.add_node("retriever",      retriever_node)
    workflow.add_node("aggregator",     aggregator_node)
    workflow.add_node("generator",      generator_node)
    workflow.add_node("guardrail",      guardrail_node)

    workflow.add_edge(START, "query_analyzer")

    workflow.add_conditional_edges(
        "query_analyzer",
        route_query,
        {
            "retriever":  "retriever",
            "aggregator": "aggregator",
            "guardrail":  "guardrail",
        },
    )

    workflow.add_edge("retriever",  "generator")
    workflow.add_edge("aggregator", "generator")
    workflow.add_edge("generator",  END)
    workflow.add_edge("guardrail",  END)

    return workflow.compile()


class JobMarketAgent:
    """
    Thin wrapper around the compiled LangGraph graph.
    Streamlit creates one instance via @st.cache_resource in app.py so
    the embedding model and reranker are loaded exactly once per process.
    """

    def __init__(self) -> None:
        self._graph = _build_graph()
        self._cache: OrderedDict[str, str] = OrderedDict()
        logger.info("JobMarketAgent ready (Ollama backend).")

    @traceable(name="JobMarketAgent.chat", run_type="chain")
    def chat(self, query: str, chat_history: list[dict]) -> dict:
        cache_key = query.strip().lower()

        if cache_key in self._cache:
            logger.info(f"Cache hit: {cache_key!r}")
            return {"answer": self._cache[cache_key], "from_cache": True, "intent": "cached"}

        result = self._graph.invoke({
            "query":          query,
            "intent":         "",
            "filters":        {},
            "retrieved_docs": [],
            "answer":         "",
            "chat_history":   chat_history,
        })

        answer = result.get("answer", "No answer generated.")
        intent = result.get("intent", "search")
        self._store_in_cache(cache_key, answer)

        return {"answer": answer, "from_cache": False, "intent": intent}

    @traceable(name="JobMarketAgent.chat_stream", run_type="chain")
    def chat_stream(self, query: str, chat_history: list[dict], result_info: dict | None = None):
        """
        Generator version of .chat() — yields the answer incrementally
        instead of returning it all at once. Only worth using for
        analytical/knowledge queries; search-intent and guardrail
        answers are already instant (no LLM call at all), so they're
        yielded as a single chunk rather than faked into a stream.

        LangGraph's compiled graph doesn't support streaming tokens from
        partway through a single node — `.stream()` on a graph streams
        *between* nodes, not token-by-token *within* one. So instead of
        streaming the graph, this method manually walks the same
        route_query() decision the graph itself uses, calling the same
        node functions directly. This is the one place routing logic
        exists twice (here and in _build_graph()) — if routing ever
        changes, both need updating together.

        `result_info`, if passed a dict, gets updated in place with
        {"intent": ..., "from_cache": ...} once known. This exists so a
        caller (e.g. app.py, for the intent badge) can get that
        metadata without changing what this method yields — Streamlit's
        st.write_stream() expects a plain iterator of text chunks, not
        chunks mixed with metadata.
        """
        if result_info is None:
            result_info = {}

        cache_key = query.strip().lower()

        if cache_key in self._cache:
            logger.info(f"Cache hit (stream): {cache_key!r}")
            result_info["from_cache"] = True
            result_info["intent"] = "cached"
            yield self._cache[cache_key]
            return

        result_info["from_cache"] = False

        state = {
            "query":          query,
            "intent":         "",
            "filters":        {},
            "retrieved_docs": [],
            "answer":         "",
            "chat_history":   chat_history,
        }

        # Individual nodes (query_analyzer_node, stream_generator_answer)
        # already catch their own most-likely failure (Ollama unreachable)
        # with a friendly fallback message. This outer try/except is the
        # safety net for everything else — an unexpected bug, a data-shape
        # issue, a ChromaDB hiccup in retriever_node/aggregator_node/
        # guardrail_node — so a failure anywhere in the pipeline degrades
        # to a clear message instead of silently killing the HTTP stream
        # mid-response (which is what happened before this existed: the
        # connection would just terminate with no explanation to the user).
        try:
            state.update(query_analyzer_node(state))
            intent = state.get("intent", "search")
            result_info["intent"] = intent

            route = route_query(state)

            if route == "guardrail":
                result = guardrail_node(state)
                answer = result.get("answer", "No answer generated.")
                self._store_in_cache(cache_key, answer)
                yield answer
                return

            if route == "retriever":
                state.update(retriever_node(state))
            else:
                state.update(aggregator_node(state))

            docs    = state.get("retrieved_docs", [])
            filters = state.get("filters", {})

            if intent == "search" or not docs:
                result = generator_node(state)
                answer = result.get("answer", "No answer generated.")
                self._store_in_cache(cache_key, answer)
                yield answer
                return

            chunks = []
            for chunk in stream_generator_answer(query, intent, docs, filters):
                chunks.append(chunk)
                yield chunk

            self._store_in_cache(cache_key, "".join(chunks))

        except Exception:
            logger.exception("chat_stream failed unexpectedly.")
            yield (
                "\n\n_Something went wrong while processing that. Please try "
                "again — if this keeps happening, check that Ollama is "
                "running (`ollama serve`)._"
            )

    def _store_in_cache(self, cache_key: str, answer: str) -> None:
        if len(self._cache) >= CACHE_SIZE:
            self._cache.popitem(last=False)
        self._cache[cache_key] = answer

    def clear_cache(self) -> None:
        self._cache.clear()
