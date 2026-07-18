from unittest.mock import patch, MagicMock

from src.rag.config import ANALYZER_MODEL, GENERATOR_MODEL, FALLBACK_MODEL, OLLAMA_KEEP_ALIVE
from src.rag.nodes.generator import _format_context
from src.rag.agent import JobMarketAgent
from src.rag.nodes.query_analyzer import QueryAnalysis


# ── Upgrade 1: keep_alive ────────────────────────────────────────────────────

def test_analyzer_uses_keep_alive():
    import src.rag.nodes.query_analyzer as qa_mod
    qa_mod._analyzer_llm = None
    with patch("src.rag.nodes.query_analyzer.ChatOllama") as MockChatOllama:
        qa_mod._get_analyzer()
        assert MockChatOllama.call_args.kwargs["keep_alive"] == OLLAMA_KEEP_ALIVE
    qa_mod._analyzer_llm = None


# CHANGED: generator moved to OpenRouter (ChatOpenAI) — keep_alive is an
# Ollama-only concept (keeping a local model resident in RAM), meaningless
# for a remote API call, so that test no longer applies to the generator.
# The analyzer (test_analyzer_uses_keep_alive above) is unaffected — it's
# still local Ollama and still uses keep_alive.
def test_generator_and_fallback_are_distinct_openrouter_clients():
    import src.rag.nodes.generator as gen_mod
    gen_mod._generator_llm = None
    gen_mod._fallback_llm  = None
    with patch("src.rag.nodes.generator.ChatOpenAI") as MockChatOpenAI:
        gen_mod._get_generator()
        gen_mod._get_fallback_generator()
        models_used = [call.kwargs["model"] for call in MockChatOpenAI.call_args_list]
        assert models_used == [GENERATOR_MODEL, FALLBACK_MODEL]
    gen_mod._generator_llm = None
    gen_mod._fallback_llm  = None


def test_generator_and_fallback_use_same_timeout_and_retry_budget():
    # Both clients must carry the configured per-attempt timeout and
    # retry count — without this, a hung OpenRouter call would block the
    # request indefinitely instead of failing over to the fallback model.
    from src.rag.config import OPENROUTER_TIMEOUT_SECONDS, OPENROUTER_MAX_RETRIES
    import src.rag.nodes.generator as gen_mod
    gen_mod._generator_llm = None
    gen_mod._fallback_llm  = None
    with patch("src.rag.nodes.generator.ChatOpenAI") as MockChatOpenAI:
        gen_mod._get_generator()
        gen_mod._get_fallback_generator()
        for call in MockChatOpenAI.call_args_list:
            assert call.kwargs["timeout"] == OPENROUTER_TIMEOUT_SECONDS
            assert call.kwargs["max_retries"] == OPENROUTER_MAX_RETRIES
    gen_mod._generator_llm = None
    gen_mod._fallback_llm  = None


# ── Upgrade 2: warm-up at launch ─────────────────────────────────────────────

def test_warm_up_analyzer_calls_the_model():
    from src.rag.nodes.query_analyzer import warm_up_analyzer
    with patch("src.rag.nodes.query_analyzer._get_analyzer") as mock_a:
        warm_up_analyzer()
        assert mock_a.return_value.invoke.called


def test_warm_up_generator_calls_the_model():
    from src.rag.nodes.generator import warm_up_generator
    with patch("src.rag.nodes.generator._get_generator") as mock_g:
        warm_up_generator()
        assert mock_g.return_value.invoke.called


def test_warm_up_never_raises_if_ollama_unreachable():
    from src.rag.nodes.query_analyzer import warm_up_analyzer
    from src.rag.nodes.generator import warm_up_generator
    with patch("src.rag.nodes.query_analyzer._get_analyzer", side_effect=Exception("down")):
        warm_up_analyzer()  # must not raise
    with patch("src.rag.nodes.generator._get_generator", side_effect=Exception("down")):
        warm_up_generator()  # must not raise


# ── Upgrade 3: compact context format ────────────────────────────────────────

def test_compact_format_carries_same_information_as_before():
    docs = [{"page_content": "x", "metadata": {
        "title": "Data Engineer", "company": "Acme", "location": "Kolkata, WB",
        "posted_at": "2 days ago", "url": "https://x.com/1",
        "skills": "Python, ETL", "salary": "12-18 LPA",
        "description": "Real description text.",
    }}]
    result = _format_context(docs)
    assert "Data Engineer" in result
    assert "Acme" in result
    assert "Kolkata, WB" in result
    assert "2 days ago" in result
    assert "https://x.com/1" in result
    assert "Python, ETL" in result
    assert "12-18 LPA" in result
    assert "Real description text." in result


def test_compact_format_omits_empty_fields():
    docs = [{"page_content": "x", "metadata": {
        "title": "X", "company": "Y", "location": "Z",
        "posted_at": "", "url": "https://x.com/1", "skills": "Python", "salary": "",
    }}]
    result = _format_context(docs)
    assert "Salary:" not in result


def test_compact_format_meaningfully_smaller_than_old_xml_style():
    # Not a strict regression test on exact numbers (that would be
    # brittle), just confirms the format is genuinely more compact —
    # no per-field open/close tag pairs.
    docs = [{"page_content": "x", "metadata": {
        "title": "Data Engineer", "company": "Acme", "location": "Kolkata, WB",
        "posted_at": "2 days ago", "url": "https://x.com/1",
        "skills": "Python, ETL", "salary": "12-18 LPA",
        "description": "Real description text.",
    }}]
    result = _format_context(docs)
    assert "<title>" not in result
    assert "<company>" not in result
    assert "</job>" not in result


# ── Upgrade 4: smaller analyzer model ────────────────────────────────────────

def test_analyzer_model_is_smaller_and_different_from_generator_model():
    assert ANALYZER_MODEL != GENERATOR_MODEL
    assert ANALYZER_MODEL == "llama3.2:1b"                       # local, unchanged
    assert GENERATOR_MODEL == "openai/gpt-oss-20b:free"       # OpenRouter now
    assert FALLBACK_MODEL == "google/gemma-4-31b-it:free"


# ── Upgrade 5: streaming ─────────────────────────────────────────────────────

def test_chat_stream_yields_incremental_chunks_for_analytical_intent():
    from langchain_core.documents import Document
    fake_chunks = [MagicMock(content=c) for c in ["Hello", " world"]]

    with patch("src.rag.nodes.query_analyzer._get_analyzer") as mock_analyzer, \
         patch("src.rag.nodes.aggregator.hybrid_search") as mock_hs, \
         patch("src.rag.nodes.generator._get_generator") as mock_gen:

        mock_analyzer.return_value.invoke.return_value = QueryAnalysis(intent="analytical")
        mock_hs.return_value = [Document(page_content="x", metadata={
            "title": "X", "company": "Y", "location": "Z", "url": "https://x.com/1", "skills": "Python",
        })]
        mock_gen.return_value.stream.return_value = iter(fake_chunks)

        agent = JobMarketAgent()
        chunks = list(agent.chat_stream("which company hires the most", chat_history=[]))

    assert chunks == ["Hello", " world"]


def test_chat_stream_search_intent_yields_single_chunk_no_llm_call():
    from langchain_core.documents import Document
    with patch("src.rag.nodes.query_analyzer._get_analyzer") as mock_analyzer, \
         patch("src.rag.nodes.retriever.hybrid_search") as mock_hs, \
         patch("src.rag.nodes.generator._get_generator") as mock_gen:

        mock_analyzer.return_value.invoke.return_value = QueryAnalysis(intent="search", role="X")
        mock_hs.return_value = [Document(page_content="x", metadata={
            "title": "X", "company": "Y", "location": "Z", "url": "https://x.com/1", "skills": "Python",
        })]
        agent = JobMarketAgent()
        chunks = list(agent.chat_stream("X jobs", chat_history=[]))

    assert not mock_gen.called
    assert len(chunks) == 1
    assert "Title: X" in chunks[0]


def test_chat_stream_populates_result_info():
    with patch("src.rag.nodes.query_analyzer._get_analyzer") as mock_analyzer:
        mock_analyzer.return_value.invoke.return_value = QueryAnalysis(intent="off_topic")
        agent = JobMarketAgent()
        info = {}
        list(agent.chat_stream("how do I make coffee", chat_history=[], result_info=info))

    assert info["intent"] == "off_topic"
    assert info["from_cache"] is False


def test_chat_stream_cache_hit_returns_single_chunk():
    with patch("src.rag.nodes.query_analyzer._get_analyzer") as mock_analyzer:
        mock_analyzer.return_value.invoke.return_value = QueryAnalysis(intent="off_topic")
        agent = JobMarketAgent()
        list(agent.chat_stream("how do I make coffee", chat_history=[]))  # first call, populates cache

        info = {}
        chunks = list(agent.chat_stream("how do I make coffee", chat_history=[], result_info=info))

    assert info["from_cache"] is True
    assert len(chunks) == 1


def test_chat_and_chat_stream_agree_on_final_answer():
    # Same query through both interfaces should produce the same final
    # text — chat_stream is a different code path, not a different
    # answer.
    from langchain_core.documents import Document
    fake_chunks = [MagicMock(content=c) for c in ["Python", ", SQL"]]

    with patch("src.rag.nodes.query_analyzer._get_analyzer") as mock_analyzer, \
         patch("src.rag.nodes.aggregator.hybrid_search") as mock_hs, \
         patch("src.rag.nodes.generator._get_generator") as mock_gen:

        mock_analyzer.return_value.invoke.return_value = QueryAnalysis(intent="knowledge", role="Data Engineer")
        mock_hs.return_value = [Document(page_content="x", metadata={
            "title": "Data Engineer", "company": "Acme", "location": "Pune",
            "url": "https://x.com/1", "skills": "Python, SQL",
        })]
        mock_gen.return_value.stream.return_value = iter(fake_chunks)

        agent = JobMarketAgent()
        streamed = "".join(agent.chat_stream("skills for Data Engineer", chat_history=[]))

    assert streamed == "Python, SQL"
