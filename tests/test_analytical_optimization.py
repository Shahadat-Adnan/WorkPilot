from unittest.mock import patch, MagicMock

from src.rag.config import AGGREGATOR_K, CANDIDATE_K, FINAL_K, GENERATOR_MODEL, OPENROUTER_BASE_URL
from src.rag.nodes.generator import (
    _format_context, generator_node,
    _ANALYTICAL_SYSTEM_BASIC, _ANALYTICAL_SYSTEM_DETAILED,
    _KNOWLEDGE_SYSTEM_BASIC, _KNOWLEDGE_SYSTEM_DETAILED,
)


def test_aggregator_k_is_independent_of_candidate_k():
    # AGGREGATOR_K used to be derived as CANDIDATE_K * 2 — now it's its
    # own constant. Search-intent constants must never move because of
    # an analytical-path tuning change, or vice versa.
    assert CANDIDATE_K == 60
    assert FINAL_K == 10
    assert AGGREGATOR_K == 30
    assert AGGREGATOR_K != CANDIDATE_K * 2


def test_generator_points_at_openrouter_with_correct_model():
    # CHANGED: generator moved from local ChatOllama to OpenRouter-backed
    # ChatOpenAI. This replaces the old num_ctx/ChatOllama assertion —
    # OpenRouter manages context window server-side, there's no local
    # num_ctx to pass anymore.
    import src.rag.nodes.generator as gen_mod
    gen_mod._generator_llm = None
    with patch("src.rag.nodes.generator.ChatOpenAI") as MockChatOpenAI:
        gen_mod._get_generator()
        assert MockChatOpenAI.call_args.kwargs["model"] == GENERATOR_MODEL
        assert MockChatOpenAI.call_args.kwargs["base_url"] == OPENROUTER_BASE_URL
    gen_mod._generator_llm = None


def test_description_default_truncation_is_50_words_not_200():
    long_description = " ".join(f"word{i}" for i in range(200))
    docs = [{
        "page_content": "x",
        "metadata": {"title": "X", "company": "Y", "location": "Z", "posted_at": "N/A",
                      "url": "https://x.com/1", "skills": "Python", "salary": "",
                      "description": long_description},
    }]
    xml = _format_context(docs)  # uses the default, no explicit override
    assert "word49" in xml
    assert "word60" not in xml


def test_analytical_and_knowledge_prompts_instruct_honesty_over_fabrication():
    for prompt in (_ANALYTICAL_SYSTEM_BASIC, _ANALYTICAL_SYSTEM_DETAILED,
                   _KNOWLEDGE_SYSTEM_BASIC, _KNOWLEDGE_SYSTEM_DETAILED):
        assert "say so plainly" in prompt


def test_analytical_output_structure_unchanged_by_context_size_reduction():
    # The point of the optimization is smaller INPUT, identical OUTPUT
    # structure. Confirm a mocked analytical response still comes back
    # with the same Markdown shape regardless of the trimmed context.
    docs = [{"page_content": "x", "metadata": {
        "title": "Data Engineer", "company": "Acme", "location": "Pune",
        "url": "https://x.com/1", "skills": "Python", "salary": "",
        "posted_at": "1 day ago", "description": "Some real description.",
    }}]
    with patch("src.rag.nodes.generator._get_generator") as mock_gen:
        mock_gen.return_value.invoke.return_value = MagicMock(
            content="## Analysis\n- Acme leads in hiring."
        )
        result = generator_node({"query": "which companies hire the most",
                                  "intent": "analytical", "retrieved_docs": docs, "filters": {}})
    assert result["answer"].startswith("## Analysis")


def test_search_intent_completely_unaffected_by_these_changes():
    # Search intent doesn't call the LLM, doesn't use AGGREGATOR_K, and
    # doesn't use _format_context_xml at all — it must be byte-for-byte
    # identical regardless of any analytical-path tuning.
    docs = [{"page_content": "x", "metadata": {
        "title": "AI Engineer", "company": "Softobiz", "location": "Kochi, Kerala, India",
        "url": "https://x.com/1", "skills": "Python", "posted_at": "2 days ago", "salary": "",
    }}]
    with patch("src.rag.nodes.generator._get_generator") as mock_gen:
        result = generator_node({"query": "give me this job", "intent": "search",
                                  "retrieved_docs": docs, "filters": {}})
        assert not mock_gen.called
    assert "Title: AI Engineer" in result["answer"]
    assert "Company: Softobiz" in result["answer"]
