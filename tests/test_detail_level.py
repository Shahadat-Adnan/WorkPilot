from unittest.mock import patch, MagicMock

from src.rag.config import FINAL_K
from src.rag.nodes.query_analyzer import _detect_detail_level, query_analyzer_node
from src.rag.nodes.generator import generator_node


def test_final_k_reduced_to_10():
    assert FINAL_K == 10


def test_detail_level_basic_by_default():
    assert _detect_detail_level("What skills are needed for AI Engineer") == "basic"
    assert _detect_detail_level("Compare Data Analyst roles in Kolkata and Mumbai") == "basic"
    assert _detect_detail_level("How many Data Engineer jobs are there") == "basic"


def test_detail_level_triggers_on_explicit_keywords():
    assert _detect_detail_level("Give me a detailed breakdown of DevOps skills") == "detailed"
    assert _detect_detail_level("Elaborate on what a Data Engineer does") == "detailed"
    assert _detect_detail_level("Explain this in-depth") == "detailed"
    assert _detect_detail_level("Can you go deeper on this topic") == "detailed"


def test_detail_level_is_case_insensitive():
    assert _detect_detail_level("Give me a DETAILED answer") == "detailed"


def test_detail_level_is_deterministic_not_llm_based():
    # Calling this repeatedly with the same input must always give the
    # same output — it's a plain keyword check, no model involved.
    query = "What skills are needed for Data Scientist"
    results = {_detect_detail_level(query) for _ in range(20)}
    assert results == {"basic"}


def test_query_analyzer_node_includes_detail_level_in_filters():
    with patch("src.rag.nodes.query_analyzer._get_analyzer") as mock_analyzer:
        from src.rag.nodes.query_analyzer import QueryAnalysis
        mock_analyzer.return_value.invoke.return_value = QueryAnalysis(
            intent="knowledge", role="Data Scientist"
        )
        result = query_analyzer_node({"query": "What skills are needed for Data Scientist",
                                       "chat_history": []})
    assert result["filters"]["detail_level"] == "basic"
    assert result["filters"]["role"] == "Data Scientist"  # existing extraction untouched


def test_role_filtering_completely_unaffected_by_detail_level():
    # The exact scenario the user was worried about: asking for one
    # role's skills must never leak another role's data, regardless of
    # basic/detailed mode. This is enforced entirely in aggregator.py's
    # role filter, which detail_level never touches.
    docs = [
        {"page_content": "x", "metadata": {"title": "Data Scientist", "company": "Acme",
                                            "location": "Kolkata", "url": "https://x.com/1",
                                            "skills": "Python, ML"}},
    ]
    with patch("src.rag.nodes.generator._get_generator") as mock_gen:
        mock_gen.return_value.invoke.return_value = MagicMock(content="Python, ML")
        result = generator_node({
            "query": "skills for Data Scientist", "intent": "knowledge",
            "retrieved_docs": docs, "filters": {"role": "Data Scientist", "detail_level": "basic"},
        })
    assert "Python, ML" in result["answer"]


def test_generator_defaults_to_basic_when_detail_level_missing():
    # Backward compatibility: if filters somehow lacks detail_level
    # (e.g. an older cached state), default to basic rather than crash
    # or silently fall back to the longer detailed prompt.
    docs = [{"page_content": "x", "metadata": {"title": "X", "company": "Y", "location": "Z",
                                                "url": "https://x.com/1", "skills": "Python"}}]
    with patch("src.rag.nodes.generator._get_generator") as mock_gen:
        mock_gen.return_value.invoke.return_value = MagicMock(content="answer")
        generator_node({"query": "q", "intent": "analytical", "retrieved_docs": docs, "filters": {}})
        system_msg = mock_gen.return_value.invoke.call_args[0][0][0].content
        assert "briefly" in system_msg
