from unittest.mock import patch, MagicMock

from src.rag.agent import JobMarketAgent
from src.rag.nodes.query_analyzer import QueryAnalysis


def test_chat_stream_degrades_gracefully_on_unexpected_pipeline_failure():
    # Any unexpected exception anywhere in the orchestration (not just
    # the Ollama-call sites that already have their own try/except)
    # must degrade to a friendly message, not propagate and kill the
    # generator mid-stream.
    with patch("src.rag.agent.query_analyzer_node", side_effect=RuntimeError("bug")):
        agent = JobMarketAgent()
        chunks = list(agent.chat_stream("test query", chat_history=[]))

    full = "".join(chunks)
    assert "Something went wrong" in full


def test_chat_stream_preserves_partial_content_on_mid_stream_failure():
    def broken_stream(query, intent, docs, filters):
        yield "Partial answer before "
        raise RuntimeError("connection dropped mid-token")

    from langchain_core.documents import Document

    with patch("src.rag.nodes.query_analyzer._get_analyzer") as mock_analyzer, \
         patch("src.rag.nodes.aggregator.hybrid_search") as mock_hs, \
         patch("src.rag.agent.stream_generator_answer", side_effect=broken_stream):

        mock_analyzer.return_value.invoke.return_value = QueryAnalysis(intent="analytical")
        mock_hs.return_value = [Document(page_content="x", metadata={
            "title": "X", "company": "Y", "location": "Z",
            "url": "https://x.com/1", "skills": "Python",
        })]

        agent = JobMarketAgent()
        chunks = list(agent.chat_stream("which companies hire most", chat_history=[]))

    full = "".join(chunks)
    assert "Partial answer before" in full
    assert "Something went wrong" in full


def test_chat_stream_result_info_still_populated_after_failure():
    with patch("src.rag.agent.query_analyzer_node", side_effect=RuntimeError("bug")):
        agent = JobMarketAgent()
        info = {}
        list(agent.chat_stream("test query", chat_history=[], result_info=info))

    assert info["from_cache"] is False


def test_normal_chat_stream_still_works_after_safety_net_added():
    # Regression guard: the try/except addition must not change
    # behavior on the success path at all.
    with patch("src.rag.nodes.query_analyzer._get_analyzer") as mock_analyzer, \
         patch("src.rag.nodes.retriever.hybrid_search") as mock_hs:
        from langchain_core.documents import Document
        mock_analyzer.return_value.invoke.return_value = QueryAnalysis(intent="search", role="X")
        mock_hs.return_value = [Document(page_content="x", metadata={
            "title": "X", "company": "Y", "location": "Z",
            "url": "https://x.com/1", "skills": "Python",
        })]
        agent = JobMarketAgent()
        chunks = list(agent.chat_stream("X jobs", chat_history=[]))

    full = "".join(chunks)
    assert "Title: X" in full
    assert "Something went wrong" not in full
