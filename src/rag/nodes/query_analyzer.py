"""
Query Analyzer node — extracts structured search parameters from the
user's natural-language question using a local Ollama model.
"""

import re
import difflib

from typing import Literal, Optional

from langsmith import traceable
from pydantic import BaseModel, Field
from langchain_ollama import ChatOllama
from langchain_core.messages import SystemMessage, HumanMessage

from src.rag.config import ANALYZER_MODEL, LLM_TEMPERATURE, OLLAMA_BASE_URL, OLLAMA_KEEP_ALIVE
from src.config.constants import TARGET_JOB_ROLES
from src.rag.nodes.guardrail import refine_intent
from src.logging_system import get_logger

logger = get_logger(__name__)

_ROLES_CSV = ", ".join(TARGET_JOB_ROLES)


# ═══════════════════════════════════════════════════════════════════════════
# Deterministic fallback extraction for role / location / intent.
#
# Real observed failures: "AI jobs in Bengaluru" came back from the
# analyzer LLM with role=None, so _apply_role_filter never ran and
# whatever the reranker ranked first (an unrelated "Full Stack Engineer"
# posting) got shown as job #1. "Data Analyst roles in Kolkata" came back
# with location=None, so nothing kept non-Kolkata postings out of the
# result. "What skills are needed for Data Science Roles" came back
# intent="search" instead of "knowledge", so it rendered as job cards
# instead of an actual answer.
#
# All three share one root cause: a single-shot small local model (see
# ANALYZER_MODEL) doing free-text NER/classification is not 100% reliable,
# even when the query states the field in plain, unambiguous words. Rather
# than trying to prompt-engineer that reliability up to 100% (it won't get
# there), this adds a zero-latency, zero-LLM-call second opinion — plain
# keyword/regex matching against the query text — using the exact same
# "second independent opinion" pattern guardrail.refine_intent() already
# uses for off_topic detection.
#
# Fallback-only, never override-what-the-LLM-found: these functions are
# only consulted when the LLM's own field came back empty/None, or (for
# intent) only to correct a "search" classification specifically — they
# never second-guess a role/location the LLM did extract, since the LLM has
# context (chat history, unusual phrasing) a fixed pattern list doesn't.
# ═══════════════════════════════════════════════════════════════════════════

_ROLE_KEYWORD_MAP: dict[str, str] = {
    "ai engineer":               "AI Engineer",
    "artificial intelligence":   "AI Engineer",
    "ai":                        "AI Engineer",
    "machine learning engineer": "Machine Learning Engineer",
    "ml engineer":               "Machine Learning Engineer",
    "machine learning":          "Machine Learning Engineer",
    "ml":                        "Machine Learning Engineer",
    "full stack":                "Full-Stack Software Developer",
    "full-stack":                "Full-Stack Software Developer",
    "fullstack":                 "Full-Stack Software Developer",
    "cybersecurity":             "Cybersecurity Specialist / Engineer",
    "cyber security":            "Cybersecurity Specialist / Engineer",
    "devops":                    "DevOps Engineer",
    "dev ops":                   "DevOps Engineer",
    "data engineering":          "Data Engineer",
    "data engineer":             "Data Engineer",
    "data science":              "Data Scientist",
    "data scientist":            "Data Scientist",
    "data analytics":            "Data Analyst",
    "data analysis":             "Data Analyst",
    "data analyst":              "Data Analyst",
    "business analyst":          "Business Analyst",
    "ui/ux":                     "UI/UX Designer",
    "ux designer":               "UI/UX Designer",
    "ui designer":               "UI/UX Designer",
    "ux":                        "UI/UX Designer",
    "frontend":                  "Front End Software Developer",
    "front end":                 "Front End Software Developer",
    "front-end":                 "Front End Software Developer",
    "backend":                   "Backend Software Developer",
    "back end":                  "Backend Software Developer",
    "back-end":                  "Backend Software Developer",
}

# Longest keys checked first ("ai engineer" before the bare "ai" fallback),
# so a more specific phrase always wins over a shorter one it contains.
_ROLE_KEYWORD_PATTERNS = [
    (re.compile(rf"\b{re.escape(k)}s?\b"), v)
    for k, v in sorted(_ROLE_KEYWORD_MAP.items(), key=lambda kv: -len(kv[0]))
]


def _detect_role_from_query(query: str) -> Optional[str]:
    q = query.lower()
    for pattern, canonical in _ROLE_KEYWORD_PATTERNS:
        if pattern.search(q):
            return canonical
    return None


def _detect_all_roles_from_query(query: str) -> list[str]:
    """
    Same dynamic keyword map as _detect_role_from_query above, but
    returns every distinct role mentioned instead of stopping at the
    first match. Used as a deterministic backstop for genuine multi-role
    comparison queries ("compare Data Scientist and Data Analyst jobs")
    — same "second opinion, fallback-only" reasoning as the rest of this
    module: the LLM's own `roles` field (see QueryAnalysis.roles) is the
    primary source, this just catches what it misses, using data already
    in this file rather than a new hardcoded list.
    """
    q = query.lower()
    found: list[str] = []
    for pattern, canonical in _ROLE_KEYWORD_PATTERNS:
        if pattern.search(q) and canonical not in found:
            found.append(canonical)
    return found


# Fixed reference list of Indian metros this project's postings actually
# use, plus common spelling variants. Not exhaustive by design — this is a
# fallback for the common case (city named verbatim in the query), not a
# replacement for the LLM's broader location understanding.
_CITY_CANONICAL = {
    "bangalore": "Bengaluru", "bengaluru": "Bengaluru",
    "gurgaon": "Gurugram", "gurugram": "Gurugram",
    "new delhi": "Delhi", "delhi": "Delhi",
    "kolkata": "Kolkata", "mumbai": "Mumbai", "hyderabad": "Hyderabad",
    "chennai": "Chennai", "pune": "Pune", "noida": "Noida",
    "ahmedabad": "Ahmedabad", "kochi": "Kochi", "jaipur": "Jaipur",
    "chandigarh": "Chandigarh", "indore": "Indore",
}
_CITY_PATTERNS = [
    (re.compile(rf"\b{re.escape(k)}\b"), v)
    for k, v in sorted(_CITY_CANONICAL.items(), key=lambda kv: -len(kv[0]))
]


def _detect_location_from_query(query: str) -> Optional[str]:
    q = query.lower()
    for pattern, canonical in _CITY_PATTERNS:
        if pattern.search(q):
            return canonical
    return None


_KNOWLEDGE_INTENT_PATTERNS = [
    re.compile(r"\bwhat skills\b"),
    re.compile(r"\bskills?\s*(?:needed|required|do i need)\b"),
    re.compile(r"\bhow (?:do i|to) become\b"),
    re.compile(r"\bwhat does an? .+ do\b"),
    re.compile(r"\bsalary range\b"),
    re.compile(r"\bcareer path\b"),
    re.compile(r"\bcertifications?\b"),
    re.compile(r"\btrending skills\b"),
    re.compile(r"\bhow to learn\b"),
]
_ANALYTICAL_INTENT_PATTERNS = [
    re.compile(r"\bhow many\b"),
    re.compile(r"\bwhich compan(?:y|ies)\b"),
    re.compile(r"\bwhich city\b"),
    re.compile(r"\bmost (?:in-demand|common|popular)\b"),
    re.compile(r"\bdistribution\b"),
    re.compile(r"\bcompare\b"),
]


# Typo-tolerant backstop for the two pattern lists above. Real observed
# failure: "Comapre in Detail about Data Science jobs and Data Analyst
# jobs" (user typo — "Comapre") matched neither `\bcompare\b` nor
# apparently the analyzer LLM's own classification, so the query fell
# through to "search" and rendered as job cards instead of a comparison.
#
# Deliberately narrow: same trigger vocabulary as the regex patterns
# above, just tolerant of a 1-2 character edit (transposition,
# substitution, insertion, deletion) — this does NOT add new signal
# words or loosen what counts as an analytical/knowledge query, it only
# stops a single misspelling from silently defeating an otherwise-
# correct classification. Pure stdlib string comparison (difflib), no
# LLM/embedding call, negligible cost even at high query volume (a
# handful of ratio() calls against a query's own word list).
_ANALYTICAL_TRIGGER_WORDS = ["compare", "distribution", "trending"]
_KNOWLEDGE_TRIGGER_WORDS  = ["certifications", "certification", "elaborate"]

_FUZZY_MATCH_THRESHOLD = 0.82  # tolerates ~1-2 char edits on 6-12 char words


def _fuzzy_word_match(query_words: list[str], target: str) -> bool:
    return any(
        len(w) >= 4 and difflib.SequenceMatcher(None, w, target).ratio() >= _FUZZY_MATCH_THRESHOLD
        for w in query_words
    )


def _override_search_misclassification(query: str, intent: str) -> str:
    """
    Only fires when the LLM said "search" but the query contains an
    unambiguous knowledge/analytical signal phrase. Deliberately narrow:
    this corrects the one failure mode actually observed (knowledge
    questions rendering as job-listing spam, wasting a full retrieval
    pass for nothing) — it never touches off_topic/analytical/knowledge
    decisions the LLM or refine_intent() already made.
    """
    if intent != "search":
        return intent

    q = query.lower()
    if any(p.search(q) for p in _KNOWLEDGE_INTENT_PATTERNS):
        return "knowledge"
    if any(p.search(q) for p in _ANALYTICAL_INTENT_PATTERNS):
        return "analytical"

    # Exact patterns missed — try the typo-tolerant backstop before
    # giving up and leaving it as "search".
    words = re.findall(r"[a-z]+", q)
    if any(_fuzzy_word_match(words, w) for w in _KNOWLEDGE_TRIGGER_WORDS):
        return "knowledge"
    if any(_fuzzy_word_match(words, w) for w in _ANALYTICAL_TRIGGER_WORDS):
        return "analytical"

    return intent

_SYSTEM = f"""You extract structured search parameters from job-related questions.
Return structured JSON only. No explanation.

INTENT RULES — read carefully, these are different:

"search" → user wants a LIST of actual job openings to apply to.
  Examples: "show me AI Engineer jobs", "find DevOps roles in Pune",
            "any Data Scientist openings today", "jobs in Kolkata", "all jobs"

"analytical" → user wants COUNTS, PATTERNS, or COMPARISONS across job data.
  Examples: "which companies hire the most", "how many ML roles exist",
            "which city has the most openings", "what's the distribution"

"knowledge" → user wants ADVICE, SKILL GUIDANCE, or CAREER INFORMATION
  about a tech job role covered by this system.
  Examples: "what skills do I need for X", "how do I become a Data Engineer",
            "what does a DevOps engineer do", "salary range for ML Engineer",
            "which skills are trending", "how to learn Python for data science",
            "what certifications help for cybersecurity"

"off_topic" → the question has NOTHING to do with jobs, careers, the tech
  job market, or this system's function. This includes general knowledge,
  recipes, weather, casual chit-chat, coding help unrelated to job-seeking,
  or anything else outside job-hunting assistance.
  Examples: "how do I make coffee", "what's the weather today",
            "write me a poem", "what's 5+5", "tell me a joke",
            "how do I center a div in CSS"

OTHER FIELDS:
role:      one of [{_ROLES_CSV}] or null
roles:     ONLY when the question compares or discusses MORE THAN ONE of
  the roles above (e.g. "compare Data Scientist and Data Analyst jobs"),
  list every one of them here as a JSON array using their exact names
  from the list. Otherwise an empty list — do not repeat a single role
  here that's already the sole subject of the question.
location:  Indian city name or null
freshness: "today" | "this_week" | "any"
skills:    list of specific tech skills the user explicitly mentions
source:    "linkedin" | null (only if user explicitly names a platform)
unsupported_role: if the user names a SPECIFIC job role/category that is
  NOT in the supported role list above (e.g. "Marketing Manager", "Sales
  Executive", "Chef", "Nurse"), put their requested role name here exactly
  as they said it. Otherwise null. Do NOT set this just because no role was
  mentioned at all — only when a real but unsupported role was named."""


class QueryAnalysis(BaseModel):
    intent:    Literal["search", "analytical", "knowledge", "off_topic"] = Field(description="User goal")
    role:      Optional[str]                                = Field(None)
    roles:     list[str]                                   = Field(default_factory=list)
    location:  Optional[str]                               = Field(None)
    freshness: Literal["today", "this_week", "any"]        = Field("any")
    skills:    list[str]                                   = Field(default_factory=list)
    source:    Optional[Literal["linkedin"]]               = Field(None)
    unsupported_role: Optional[str]                        = Field(None)


# Detected with plain keyword matching, not the LLM's own judgment.
# Whether the user wants a brief or detailed answer is a simple binary
# signal a substring check handles with total reliability — routing it
# through the LLM's classification would add exactly the kind of small-
# model unreliability this project has deliberately moved away from
# elsewhere (see generator.py's move to deterministic search rendering).
# Zero extra latency either way, since it's plain Python, no LLM call.
_DETAIL_TRIGGERS = (
    "detail", "elaborate", "in-depth", "in depth", "thorough",
    "comprehensive", "full breakdown", "expand on", "go deeper",
    "explain more", "deep dive", "at length",
)


def _detect_detail_level(query: str) -> str:
    q = query.lower()
    return "detailed" if any(trigger in q for trigger in _DETAIL_TRIGGERS) else "basic"


_analyzer_llm = None

def _get_analyzer():
    global _analyzer_llm
    if _analyzer_llm is None:
        _analyzer_llm = ChatOllama(
            model=ANALYZER_MODEL,
            base_url=OLLAMA_BASE_URL,
            temperature=LLM_TEMPERATURE,
            keep_alive=OLLAMA_KEEP_ALIVE,
        ).with_structured_output(QueryAnalysis)
    return _analyzer_llm


def warm_up_analyzer() -> None:
    """
    Loads the analyzer model into memory immediately, instead of waiting
    for the user's first real question to trigger it. Doesn't reduce the
    total one-time load cost, but moves *when* it's paid — at app launch,
    while the user is still looking at the UI, rather than as a silent
    delay after they've already sent their first message. Call this from
    app.py's initialize_app(). Safe to call even if Ollama isn't running
    yet — logs a warning and lets the app continue rather than crashing
    the whole startup over it.
    """
    try:
        _get_analyzer().invoke([HumanMessage(content="ping")])
        logger.info("Analyzer model warmed up.")
    except Exception:
        logger.warning("Analyzer warm-up failed — is Ollama running? Will retry on first real query.")


@traceable(name="query_analyzer_node", run_type="chain")
def query_analyzer_node(state: dict) -> dict:
    query        = state["query"]
    chat_history = state.get("chat_history", [])

    messages = [SystemMessage(content=_SYSTEM)]

    for turn in chat_history[-4:]:
        role    = turn.get("role", "user")
        content = turn.get("content", "")
        messages.append(
            HumanMessage(content=content) if role == "user"
            else SystemMessage(content=f"Previous answer summary: {content[:200]}")
        )

    messages.append(HumanMessage(content=query))

    try:
        analysis: QueryAnalysis = _get_analyzer().invoke(messages)
    except Exception:
        logger.exception("Query analysis failed — defaulting to search.")
        analysis = QueryAnalysis(intent="search", freshness="any")

    # Second, independent opinion on top of the LLM's own off_topic call —
    # see refine_intent()'s docstring in guardrail.py for the full reasoning.
    # Adds no LLM call and no new node: pure keyword check plus one
    # embedding of this single query string against a precomputed anchor
    # set, using the embedding model already resident in memory.
    refined_intent = refine_intent(query, analysis.intent)

    # Third independent opinion, narrower: corrects "search" specifically
    # when the query has an unambiguous knowledge/analytical signal phrase
    # the LLM missed (see _override_search_misclassification's docstring).
    refined_intent = _override_search_misclassification(query, refined_intent)

    # Deterministic role/location fallback — only fills in what the LLM
    # left empty, never overrides what it found. See the module-level
    # comment above _detect_role_from_query for why this exists: the LLM
    # has silently returned role=None / location=None for queries that
    # name the role/city in plain words, which skips filtering entirely
    # downstream instead of degrading gracefully.
    role     = analysis.role or _detect_role_from_query(query)
    location = analysis.location or _detect_location_from_query(query)

    if role != analysis.role:
        logger.info(f"Role fallback: LLM gave {analysis.role!r} → using {role!r}.")
    if location != analysis.location:
        logger.info(f"Location fallback: LLM gave {analysis.location!r} → using {location!r}.")

    # Multi-role comparison detection — real observed failure: "compare
    # Data Analyst jobs and Data Scientist jobs" only ever discussed Data
    # Scientist, because `role` above can only ever hold a single value,
    # so aggregator_node's role filter silently dropped every Data
    # Analyst posting. Combines the LLM's own `roles` field with the same
    # dynamic keyword map already used for the single-role fallback,
    # deduplicated — only consumed by aggregator_node for the multi-role
    # path (see aggregator.py), so filters["role"] (singular) and every
    # other existing consumer of it are completely unaffected.
    llm_roles = list(analysis.roles or [])
    if role and role not in llm_roles:
        llm_roles.append(role)
    roles = []
    for r in llm_roles + _detect_all_roles_from_query(query):
        if r and r not in roles:
            roles.append(r)
    if len(roles) > 1:
        logger.info(f"Multi-role comparison detected: {roles!r}")

    logger.info(
        f"intent={analysis.intent} (refined={refined_intent}), role={role!r}, "
        f"location={location!r}, source={analysis.source!r}, "
        f"unsupported_role={analysis.unsupported_role!r}"
    )

    detail_level = _detect_detail_level(query)
    logger.info(f"detail_level={detail_level!r} (keyword-detected, not LLM-judged)")

    return {
        "intent": refined_intent,
        "filters": {
            "role":              role,
            "roles":             roles,
            "location":          location,
            "freshness":         analysis.freshness,
            "skills":            analysis.skills,
            "source":            analysis.source,
            "detail_level":      detail_level,
            "unsupported_role":  analysis.unsupported_role,
        },
    }
