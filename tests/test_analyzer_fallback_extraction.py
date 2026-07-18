"""
Covers the deterministic fallback extraction added to query_analyzer.py —
see that module's comment block above _detect_role_from_query for the
real observed failures this fixes: "AI jobs in Bengaluru" and "Data
Analyst roles in Kolkata" both came back from the analyzer LLM with the
role/location field as None despite the query naming it in plain words,
and "What skills are needed for Data Science Roles" came back
intent="search" instead of "knowledge".
"""

from unittest.mock import patch

from src.rag.nodes.query_analyzer import (
    _detect_role_from_query,
    _detect_location_from_query,
    _override_search_misclassification,
    query_analyzer_node,
    QueryAnalysis,
)


# ── Role fallback ────────────────────────────────────────────────────────────

def test_detect_role_handles_bare_ai_abbreviation():
    assert _detect_role_from_query("Give me AI jobs in Bengaluru") == "AI Engineer"


def test_detect_role_prefers_longer_specific_phrase_over_short_one():
    # "ai engineer" must win over the bare "ai" fallback when both match.
    assert _detect_role_from_query("AI Engineer openings") == "AI Engineer"


def test_detect_role_handles_common_role_phrasings():
    assert _detect_role_from_query("Data Analyst roles in Kolkata") == "Data Analyst"
    assert _detect_role_from_query("devops openings") == "DevOps Engineer"
    assert _detect_role_from_query("full stack developer jobs") == "Full-Stack Software Developer"


def test_detect_role_returns_none_for_unrelated_query():
    assert _detect_role_from_query("what's the weather today") is None


# ── Location fallback ────────────────────────────────────────────────────────

def test_detect_location_handles_kolkata():
    assert _detect_location_from_query("Data Analyst roles in Kolkata") == "Kolkata"


def test_detect_location_normalizes_spelling_variants():
    assert _detect_location_from_query("AI jobs in Bangalore") == "Bengaluru"
    assert _detect_location_from_query("jobs in Gurgaon") == "Gurugram"


def test_detect_location_returns_none_when_no_city_named():
    assert _detect_location_from_query("What skills do Data Scientists need") is None


# ── Intent misclassification override ───────────────────────────────────────

def test_search_intent_flips_to_knowledge_on_skills_question():
    assert _override_search_misclassification(
        "What skills are needed for Data Science Roles", "search"
    ) == "knowledge"


def test_search_intent_flips_to_analytical_on_count_question():
    assert _override_search_misclassification(
        "How many Data Engineer jobs are there", "search"
    ) == "analytical"


def test_override_never_touches_non_search_intents():
    # Must not second-guess off_topic/analytical/knowledge decisions
    # already made by the LLM or refine_intent().
    assert _override_search_misclassification("what skills do I need", "off_topic") == "off_topic"
    assert _override_search_misclassification("what skills do I need", "knowledge") == "knowledge"


def test_override_leaves_genuine_search_queries_alone():
    assert _override_search_misclassification("show me AI Engineer jobs in Pune", "search") == "search"


# ── End-to-end through query_analyzer_node ──────────────────────────────────

def test_node_fills_in_role_when_llm_returns_none():
    with patch("src.rag.nodes.query_analyzer._get_analyzer") as mock_analyzer:
        mock_analyzer.return_value.invoke.return_value = QueryAnalysis(
            intent="search", role=None, location=None
        )
        result = query_analyzer_node({"query": "Give me AI jobs in Bengaluru", "chat_history": []})
    assert result["filters"]["role"] == "AI Engineer"
    assert result["filters"]["location"] == "Bengaluru"


def test_node_never_overrides_role_the_llm_did_extract():
    with patch("src.rag.nodes.query_analyzer._get_analyzer") as mock_analyzer:
        mock_analyzer.return_value.invoke.return_value = QueryAnalysis(
            intent="search", role="Machine Learning Engineer", location="Pune"
        )
        # Query text itself would keyword-match "AI Engineer" via the "ai"
        # fallback, but the LLM's own extraction must win.
        result = query_analyzer_node({"query": "AI/ML roles in Pune", "chat_history": []})
    assert result["filters"]["role"] == "Machine Learning Engineer"
    assert result["filters"]["location"] == "Pune"


def test_node_reclassifies_misrouted_knowledge_query():
    with patch("src.rag.nodes.query_analyzer._get_analyzer") as mock_analyzer:
        mock_analyzer.return_value.invoke.return_value = QueryAnalysis(
            intent="search", role="Data Scientist", location=None
        )
        result = query_analyzer_node({
            "query": "What skills are needed for Data Science Roles", "chat_history": []
        })
    assert result["intent"] == "knowledge"
