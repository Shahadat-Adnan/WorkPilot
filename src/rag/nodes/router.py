"""
Router — conditional edge function, no LLM cost.

  "off_topic" or unsupported_role → guardrail  (fixed message, no
                                     retrieval, no generation LLM call —
                                     see guardrail.py)
  "search"     → retriever   (find specific job listings)
  "analytical" → aggregator  (count/compare patterns across dataset)
  "knowledge"  → aggregator  (skill advice uses same broad-doc path
                               but generator switches to knowledge prompt)
"""


def route_query(state: dict) -> str:
    intent  = state.get("intent", "search")
    filters = state.get("filters") or {}

    if intent == "off_topic" or filters.get("unsupported_role"):
        return "guardrail"

    if intent == "search":
        return "retriever"
    return "aggregator"
