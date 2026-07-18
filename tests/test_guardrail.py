from unittest.mock import patch, MagicMock

from src.rag.nodes.guardrail import guardrail_node, _OFF_TOPIC_MESSAGE
from src.rag.nodes.router import route_query
from src.rag.nodes.query_analyzer import QueryAnalysis, query_analyzer_node
from src.config.constants import TARGET_JOB_ROLES


def test_router_sends_off_topic_intent_to_guardrail():
    assert route_query({"intent": "off_topic", "filters": {}}) == "guardrail"


def test_router_sends_unsupported_role_to_guardrail_regardless_of_intent():
    assert route_query({"intent": "search", "filters": {"unsupported_role": "Chef"}}) == "guardrail"


def test_router_normal_intents_unaffected():
    assert route_query({"intent": "search", "filters": {}}) == "retriever"
    assert route_query({"intent": "analytical", "filters": {}}) == "aggregator"
    assert route_query({"intent": "knowledge", "filters": {}}) == "aggregator"


def test_guardrail_node_off_topic_message():
    result = guardrail_node({"intent": "off_topic", "filters": {}})
    assert result["answer"] == _OFF_TOPIC_MESSAGE


def test_guardrail_node_unsupported_role_message_lists_supported_roles():
    result = guardrail_node({"intent": "search", "filters": {"unsupported_role": "Marketing Manager"}})
    assert "Marketing Manager" in result["answer"]
    for role in TARGET_JOB_ROLES:
        assert role in result["answer"]


def test_guardrail_node_never_returns_blank_answer():
    # Defensive fallback case: reached without a recognized reason.
    result = guardrail_node({"intent": "search", "filters": {}})
    assert result["answer"]


def test_query_analyzer_extracts_unsupported_role():
    with patch("src.rag.nodes.query_analyzer._get_analyzer") as mock_analyzer:
        mock_analyzer.return_value.invoke.return_value = QueryAnalysis(
            intent="search", unsupported_role="Marketing Manager"
        )
        result = query_analyzer_node({"query": "Give me Marketing Manager jobs", "chat_history": []})
    assert result["filters"]["unsupported_role"] == "Marketing Manager"


def test_query_analyzer_supported_role_has_no_unsupported_role_flag():
    with patch("src.rag.nodes.query_analyzer._get_analyzer") as mock_analyzer:
        mock_analyzer.return_value.invoke.return_value = QueryAnalysis(
            intent="search", role="Data Scientist"
        )
        result = query_analyzer_node({"query": "Data Scientist jobs", "chat_history": []})
    assert result["filters"]["unsupported_role"] is None
    assert result["filters"]["role"] == "Data Scientist"


def test_full_graph_includes_guardrail_node():
    from src.rag.agent import _build_graph
    graph = _build_graph()
    nodes = list(graph.get_graph().nodes.keys())
    assert "guardrail" in nodes


def test_off_topic_query_skips_retrieval_and_generation_end_to_end():
    from src.rag.agent import JobMarketAgent
    with patch("src.rag.nodes.query_analyzer._get_analyzer") as mock_analyzer, \
         patch("src.rag.nodes.retriever.hybrid_search") as mock_retriever_search, \
         patch("src.rag.nodes.aggregator.hybrid_search") as mock_aggregator_search, \
         patch("src.rag.nodes.generator._get_generator") as mock_gen:

        mock_analyzer.return_value.invoke.return_value = QueryAnalysis(intent="off_topic")
        agent = JobMarketAgent()
        result = agent.chat("How do I make coffee", chat_history=[])

    assert mock_retriever_search.call_count == 0
    assert mock_aggregator_search.call_count == 0
    assert mock_gen.call_count == 0
    assert "job-hunting assistant" in result["answer"]


def test_unsupported_role_query_skips_retrieval_and_generation_end_to_end():
    from src.rag.agent import JobMarketAgent
    with patch("src.rag.nodes.query_analyzer._get_analyzer") as mock_analyzer, \
         patch("src.rag.nodes.retriever.hybrid_search") as mock_retriever_search, \
         patch("src.rag.nodes.aggregator.hybrid_search") as mock_aggregator_search, \
         patch("src.rag.nodes.generator._get_generator") as mock_gen:

        mock_analyzer.return_value.invoke.return_value = QueryAnalysis(
            intent="search", unsupported_role="Chef"
        )
        agent = JobMarketAgent()
        result = agent.chat("Give me Chef jobs", chat_history=[])

    assert mock_retriever_search.call_count == 0
    assert mock_aggregator_search.call_count == 0
    assert mock_gen.call_count == 0
    assert "Chef" in result["answer"]
