"""
Query expander — improves recall by appending related terms before search.

Why rule-based instead of LLM-based:
  An LLM expansion call would cost money and add ~1s latency on every query.
  Rule-based expansion is instant, free, and deterministic. For a closed
  domain (15 known tech roles + common tech terms), a curated synonym map
  covers 90% of real user queries with zero overhead.

How it works:
  Checks the lowercased query against each key in _EXPANSIONS using a
  word-boundary regex that also tolerates a trailing "s" — real questions
  are overwhelmingly phrased in the plural ("what skills do Data Engineers
  need") while the map's keys are written in the singular, so matching
  must account for that or most role lookups silently miss. When a key
  is found, its synonyms are appended to the original query. The expanded
  query is passed to the hybrid search (BM25 + semantic) giving both
  systems more surface area to match against.

Example:
  "AI jobs"             → "AI jobs artificial intelligence machine learning llm deep learning"
  "Python developer"    → unchanged (specific enough already)
  "devops roles"        → "devops roles cloud infrastructure ci/cd kubernetes docker"
  "Data Engineers need" → "Data Engineers need etl pipeline spark kafka airflow dbt sql warehouse"
"""

import re

_EXPANSIONS: dict[str, str] = {
    # Common abbreviations
    "ai":            "artificial intelligence machine learning deep learning llm",
    "ml":            "machine learning deep learning artificial intelligence model training",
    "nlp":           "natural language processing text analysis transformers bert language model",
    "llm":           "large language model gpt transformers generative ai language",
    "cv":            "computer vision image recognition object detection cnn",
    "rl":            "reinforcement learning reward policy agent",

    # Role shorthand
    "sde":           "software development engineer software engineer developer coding",
    "swe":           "software engineer developer coding programming",
    "ba":            "business analyst requirements stakeholder data",
    "pm":            "product manager roadmap agile stakeholder",
    "ux":            "user experience design research usability figma prototype",
    "ui":            "user interface design frontend visual figma",
    "qa":            "quality assurance testing automation test engineer",

    # Technology families
    "devops":        "cloud infrastructure ci cd kubernetes docker deployment terraform",
    "cloud":         "aws gcp azure cloud computing infrastructure serverless",
    "blockchain":    "smart contracts ethereum solidity web3 defi cryptocurrency",
    "cybersecurity": "security penetration testing ethical hacking vapt network",
    "fullstack":     "frontend backend full stack react node django api",
    "data science":  "machine learning analytics statistics modeling python r",
    "data engineer": "etl pipeline spark kafka airflow dbt sql warehouse",
    "frontend":      "react angular vue javascript typescript html css ui",
    "backend":       "server api database microservices python java node rest",
    "mobile":        "android ios react native flutter swift kotlin app",

    # Seniority (expand so BM25 catches level-specific descriptions)
    "senior":        "lead principal experienced sr 5+ years",
    "junior":        "entry level fresher graduate trainee 0-2 years",
    "lead":          "senior lead architect principal manager",
}

# Precompiled once at import time — an expand_query() call happens on
# every single user message, so building these patterns per-call would
# waste cycles for no benefit. "s?" tolerates the plural form of a
# term (e.g. "engineer"/"engineers") without also matching unrelated
# words: \b on both ends still blocks partial matches like "engineering".
_TERM_PATTERNS: dict[str, re.Pattern] = {
    term: re.compile(rf"\b{re.escape(term)}s?\b")
    for term in _EXPANSIONS
}


def expand_query(query: str) -> str:
    """
    Returns the query with relevant synonyms appended.
    Returns the original query unchanged if no known terms are found.
    Matching is case-insensitive and plural-tolerant (see module docstring).
    """
    query_lower = query.lower()
    additions: list[str] = []

    for term, synonyms in _EXPANSIONS.items():
        if _TERM_PATTERNS[term].search(query_lower):
            additions.append(synonyms)

    if not additions:
        return query

    expanded = f"{query} {' '.join(additions)}"
    return expanded.strip()
