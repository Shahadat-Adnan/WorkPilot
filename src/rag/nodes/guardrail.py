"""
Guardrail node — short-circuits off-topic or out-of-scope queries
before any retrieval or LLM generation happens, so the agent doesn't
spend time/tokens searching for or generating an answer it was never
going to be able to give correctly.

Two cases, both detected by query_analyzer_node's single existing LLM
call — no extra round-trip added to classify either of these:

  1. intent == "off_topic" — the question has nothing to do with jobs
     or careers at all (e.g. "how do I make coffee"). Zero retrieval,
     zero generation — a fixed message only.

  2. filters["unsupported_role"] is set — the question IS about jobs,
     but names a role this project doesn't scrape (e.g. "Marketing
     Manager"). Also zero retrieval, since we already know in advance
     there's nothing in the index to find.

Router sends both cases here instead of to retriever/aggregator, and
this node connects straight to END in the graph (see agent.py) —
generator_node is never called for either case, so there's no LLM
generation cost on top of the one analyzer call every query already
pays regardless of outcome.
"""

from langsmith import traceable

from src.config.constants import TARGET_JOB_ROLES
from src.logging_system import get_logger

logger = get_logger(__name__)

_OFF_TOPIC_MESSAGE = (
    "I'm a job-hunting assistant for Indian tech roles — I don't have "
    "the information to help with that. Ask me about job openings, "
    "market trends, or skills for roles like Data Scientist, AI Engineer, "
    "DevOps Engineer, and similar tech positions."
)


@traceable(name="guardrail_node", run_type="chain")
def guardrail_node(state: dict) -> dict:
    intent           = state.get("intent", "")
    filters          = state.get("filters") or {}
    unsupported_role = filters.get("unsupported_role")

    if intent == "off_topic":
        logger.info("Guardrail: off-topic query — skipping retrieval and generation.")
        return {"answer": _OFF_TOPIC_MESSAGE}

    if unsupported_role:
        roles_csv = ", ".join(TARGET_JOB_ROLES)
        logger.info(f"Guardrail: unsupported role {unsupported_role!r} — skipping retrieval.")
        return {"answer": (
            f"I cannot answer that — I don't have data for **{unsupported_role}** roles. "
            f"This system currently covers these tech roles only: {roles_csv}."
        )}

    # Router only sends here for one of the two cases above, so this
    # shouldn't normally be reached — but never leave the user with a
    # blank answer if it somehow is.
    logger.warning("Guardrail node reached without a recognized reason — falling back to off-topic message.")
    return {"answer": _OFF_TOPIC_MESSAGE}


# ═══════════════════════════════════════════════════════════════════════════
# Dynamic intent refinement — a second, independent opinion layered on top
# of the analyzer LLM's own off_topic/on_topic call, called from
# query_analyzer_node right after the LLM responds (before intent is
# written into state). This does NOT add a node to the graph and does NOT
# add an LLM call — it costs a handful of milliseconds per query, using
# the embedding model that's already loaded in memory for retrieval.
#
# Why this exists: the LLM call alone is a single point of failure. A
# small local model (1B-4B) classifying "on-topic vs off-topic" in one
# shot, guided by only a handful of prompt examples, reliably misses
# off-topic phrasings it wasn't shown an example of — health questions,
# homework help, general trivia, etc. slipping through as "knowledge" or
# "search" and running the full retrieval+generation pipeline for nothing.
# A fixed keyword blacklist doesn't fix this either — you can't enumerate
# every off-topic subject in the world. Comparing the query's meaning
# against this system's actual domain (semantic similarity) generalizes
# to any off-domain topic without needing to name it in advance.
#
# Two protections specifically so a legit query is never wrongly blocked:
#   1. Keyword/skill whitelist is checked FIRST and is authoritative —
#      if it matches, off_topic can never be the final answer.
#   2. The semantic check is asymmetric: it only blocks when similarity
#      is clearly low, and separately rescues anything the LLM wrongly
#      blocked when similarity is clearly high. Both directions favour
#      letting a borderline query through untouched.
# ═══════════════════════════════════════════════════════════════════════════

import re

from src.rag.vectorstore import get_embeddings
from src.rag.skill_extractor import extract_skills

# One broad phrase per supported role, plus generic job-market vocabulary
# not tied to any single role. This is the reference set the query is
# compared against — deliberately phrased as natural sentences (not bare
# keywords) since that's what the embedding model was trained to compare.
_ROLE_ANCHORS = [
    f"{role} jobs, career path, responsibilities, and required skills"
    for role in TARGET_JOB_ROLES
]
_GENERIC_ANCHORS = [
    "job search, hiring, and recruitment in the tech industry",
    "resume, cover letter, and interview preparation for tech jobs",
    "salary, compensation, and CTC negotiation for tech roles",
    "career growth, promotions, and switching jobs in tech",
    "remote work, work from home, and hybrid tech jobs",
    "tech certifications, online courses, and upskilling",
    "internships and campus placements at tech companies",
    "layoffs, notice period, and hiring trends in the tech job market",
]
_DOMAIN_ANCHORS = _ROLE_ANCHORS + _GENERIC_ANCHORS

# Counterpart anchor set for genuinely off-domain topics — used so the
# guardrail can compare the query's similarity to "this is job-market
# content" AGAINST its similarity to "this is clearly something else",
# instead of judging the domain score against a fixed absolute number.
#
# WHY THIS EXISTS: the previous design (_OFFTOPIC_OVERRIDE_THRESHOLD /
# _ONTOPIC_RESCUE_THRESHOLD as bare cosine values) assumes a stable,
# known baseline for "how similar do two unrelated sentences typically
# score" under whatever embedding model is active. That baseline is NOT
# stable across models — bge-small-en-v1.5 (see config.py) produces a
# measurably higher similarity floor than the all-MiniLM-L6-v2 model
# those thresholds were originally set for, which is exactly what let
# "teach me how to ride a bike" score above the old 0.22 floor and slip
# through as an ordinary query. A relative MARGIN (domain_score minus
# offtopic_score) cancels out that per-model baseline shift automatically,
# since both scores are computed with the same model against the same
# query — so this survives the next embedding-model swap without the
# manual recalibration debt the old absolute thresholds required.
_OFFTOPIC_ANCHORS = [
    "cooking recipes and food preparation instructions",
    "weather forecast and climate conditions",
    "sports scores, matches, and tournament results",
    "movies, TV shows, music, and celebrity entertainment news",
    "general trivia or random facts unrelated to work or careers",
    "casual small talk, greetings, and chit-chat",
    "basic arithmetic or math problems",
    "general programming or coding help unrelated to job hunting",
    "personal health, fitness, or medical questions",
    "travel destinations and vacation planning",
    "personal relationship or dating advice",
    "jokes, riddles, and word games",
    "learning a physical skill or hobby unrelated to tech careers, like riding a bike or playing guitar",
    "philosophy, religion, or abstract non-career discussion",
    "pop culture, gossip, or celebrity news",
]

# Short-form aliases people actually type, since the full role names above
# are long compound phrases ("Cybersecurity Specialist / Engineer") that
# real users rarely type out in full — "cybersecurity" or "devops" alone
# is far more realistic input.
_ROLE_ALIASES = [
    "artificial intelligence", "machine learning", "ml engineer",
    "full stack", "full-stack", "fullstack",
    "cybersecurity", "cyber security",
    "devops", "dev ops",
    "data engineer", "data engineering",
    "data scientist", "data science",
    "data analyst", "data analytics",
    "business analyst",
    "ui/ux", "ui designer", "ux designer", "product designer",
    "frontend", "front-end", "front end",
    "backend", "back-end", "back end",
]

# "ai", "ml", "ux", "ui" are too short for plain substring matching —
# confirmed empirically that plain "ai" in query.lower() false-matches
# "explain", "pain", "email", "rain" and similar common words, including
# health-question phrasing like "chest pain" — exactly the category this
# guardrail exists to catch, so a naive substring check here would have
# silently undermined the whole feature. Word-boundary regex matches only
# these as standalone tokens (e.g. "AI Engineer", "UX designer").
_SHORT_ALIAS_PATTERN = re.compile(r"\b(ai|ml|ux|ui)\b", re.IGNORECASE)

# Generic job-market vocabulary — strong enough signal on its own that a
# match here is never treated as off_topic, even without a specific role
# or skill mentioned in the same query.
_JOB_MARKET_KEYWORDS = [
    "job", "jobs", "hire", "hiring", "career", "careers", "salary", "ctc",
    "resume", "cv ", "interview", "internship", "placement", "openings",
    "vacancy", "recruiter", "recruitment", "notice period", "layoff",
    "layoffs", "portfolio", "certification", "certifications", "upskill",
    "upskilling", "freelance", "remote job", "wfh", "work from home",
    "linkedin", "onboarding", "offer letter", "probation", "appraisal",
    "promotion", "switch job", "switching jobs", "hiring freeze",
]

_anchor_embeddings = None
_offtopic_anchor_embeddings = None


def _get_anchor_embeddings():
    """
    Lazy singleton — anchor sentences are embedded exactly once per
    process (a one-time cost of roughly 20 short sentences), not once
    per query. Every query after that only pays the cost of embedding
    its own single string plus a handful of dot products.
    """
    global _anchor_embeddings
    if _anchor_embeddings is None:
        embedder = get_embeddings()
        _anchor_embeddings = embedder.embed_documents(_DOMAIN_ANCHORS)
        logger.info(f"Guardrail: embedded {len(_DOMAIN_ANCHORS)} domain anchor sentences.")
    return _anchor_embeddings


def _get_offtopic_anchor_embeddings():
    """
    Same lazy-singleton pattern as _get_anchor_embeddings(), for the
    off-domain anchor set. Embedded once at process start (or on first
    use), not per query.
    """
    global _offtopic_anchor_embeddings
    if _offtopic_anchor_embeddings is None:
        embedder = get_embeddings()
        _offtopic_anchor_embeddings = embedder.embed_documents(_OFFTOPIC_ANCHORS)
        logger.info(f"Guardrail: embedded {len(_OFFTOPIC_ANCHORS)} off-topic anchor sentences.")
    return _offtopic_anchor_embeddings


def _cosine(vec_a: list[float], vec_b: list[float]) -> float:
    # get_embeddings() sets normalize_embeddings=True (see vectorstore.py),
    # so both vectors already have unit length — a plain dot product IS
    # the cosine similarity, no need to divide by magnitudes.
    return sum(x * y for x, y in zip(vec_a, vec_b))


def _domain_similarity(query: str) -> float:
    embedder  = get_embeddings()
    query_vec = embedder.embed_query(query)
    anchors   = _get_anchor_embeddings()
    return max(_cosine(query_vec, anchor) for anchor in anchors)


def _matches_role_or_skill(query: str) -> bool:
    q = query.lower()
    if any(role.lower() in q for role in TARGET_JOB_ROLES):
        return True
    if any(alias in q for alias in _ROLE_ALIASES):
        return True
    if _SHORT_ALIAS_PATTERN.search(query):
        return True
    if extract_skills(query):
        return True
    return False


def _matches_job_market_keyword(query: str) -> bool:
    q = query.lower()
    return any(kw in q for kw in _JOB_MARKET_KEYWORDS)


def is_domain_relevant_keyword(query: str) -> bool:
    """Authoritative whitelist check — pure string containment, zero cost."""
    return _matches_role_or_skill(query) or _matches_job_market_keyword(query)


# Relative-margin thresholds, NOT absolute cosine values — see the
# _OFFTOPIC_ANCHORS docstring above for why this replaced the old
# absolute-threshold design (it broke silently on the MiniLM→bge
# embedding model swap: bge's higher similarity floor let clearly
# off-topic queries like "teach me how to ride a bike" score above the
# old fixed 0.22 cutoff).
#
# margin = domain_score - offtopic_score, i.e. how much more the query
# resembles job-market content than it resembles a deliberately broad
# sample of "clearly something else" content, using the SAME embedding
# model for both sides. Because both scores share whatever baseline
# similarity that model happens to produce for unrelated text, the
# baseline cancels out of the subtraction — so unlike the old absolute
# thresholds, these margins don't need re-tuning if the embedding model
# changes again.
#
# Starting points, not empirically fitted (no network access to the
# embedding model in the environment these changes were made in — see
# guardrail.py's module docstring). Watch logs/application.log for
# "Guardrail override:" and "Guardrail margin:" lines after deploying
# and adjust these two constants based on the real margins observed for
# queries that get misclassified either direction.
_MARGIN_OFFTOPIC_OVERRIDE = 0.03  # LLM said on-topic; margin below this → force off_topic
_MARGIN_ONTOPIC_RESCUE    = 0.06  # LLM said off_topic; margin above this → rescue to knowledge


def refine_intent(query: str, llm_intent: str) -> str:
    """
    Called from query_analyzer_node right after the LLM returns its own
    classification — this is the single call site, nothing else needs
    to change. Returns the intent to actually use.
    """
    if is_domain_relevant_keyword(query):
        if llm_intent == "off_topic":
            logger.info(
                f"Guardrail override: keyword-whitelisted, LLM said off_topic → "
                f"knowledge. query={query!r}"
            )
            return "knowledge"
        return llm_intent

    try:
        # One embed_query() call, reused against both anchor sets below —
        # this does NOT double the embedding cost versus the old design,
        # it only adds cheap dot products against a second fixed anchor list.
        embedder       = get_embeddings()
        query_vec      = embedder.embed_query(query)
        # Cached so hybrid_search() (via retriever_node/aggregator_node)
        # can reuse this exact vector instead of embedding the same
        # string a second time for the semantic search leg — see
        # get_cached_query_embedding()'s docstring for the safety
        # reasoning and the one condition callers must check first.
        global _last_query_embedding
        _last_query_embedding = (query, query_vec)
        domain_score   = max(_cosine(query_vec, a) for a in _get_anchor_embeddings())
        offtopic_score = max(_cosine(query_vec, a) for a in _get_offtopic_anchor_embeddings())
        margin         = domain_score - offtopic_score
        logger.info(
            f"Guardrail margin: domain={domain_score:.3f} offtopic={offtopic_score:.3f} "
            f"margin={margin:.3f} query={query!r}"
        )
    except Exception:
        logger.exception("Guardrail: domain similarity check failed — trusting LLM classification.")
        return llm_intent

    if llm_intent != "off_topic" and margin < _MARGIN_OFFTOPIC_OVERRIDE:
        logger.info(
            f"Guardrail override: LLM said {llm_intent!r} but margin={margin:.3f} "
            f"is low → off_topic. query={query!r}"
        )
        return "off_topic"

    if llm_intent == "off_topic" and margin > _MARGIN_ONTOPIC_RESCUE:
        logger.info(
            f"Guardrail override: LLM said off_topic but margin={margin:.3f} "
            f"is high → knowledge. query={query!r}"
        )
        return "knowledge"

    return llm_intent


# Opportunistic single-entry cache — populated as a side effect inside
# refine_intent() above. See get_cached_query_embedding() for the safety
# reasoning (why a race on this global can only ever cause a cache miss,
# never a wrong reuse).
_last_query_embedding: tuple[str, list] | None = None


def get_cached_query_embedding(query: str):
    """
    Returns the embedding vector refine_intent() already computed for
    this EXACT query string, if any — reused by hybrid_search() (via
    retriever_node/aggregator_node) to avoid paying for a second forward
    pass through the embedding model for the same text on the same
    request.

    Returns None whenever refine_intent() hasn't computed anything for
    this exact string yet (e.g. keyword-whitelisted queries never reach
    the embedding step at all — see refine_intent above), in which case
    the caller just embeds fresh, exactly as it did before this existed.
    Purely an opportunistic speed-up, never a correctness dependency.

    IMPORTANT for callers: the cached key is the RAW query text passed
    to refine_intent (state["query"], before query_expander.expand_query()
    runs). Reusing it is only valid for a search that embeds that exact
    same string — if expand_query() changed the text before searching,
    the expanded string needs its own fresh embedding (bge would encode
    it differently), so callers must confirm
    `expanded_query == original_query` before reusing this.
    """
    if _last_query_embedding is not None and _last_query_embedding[0] == query:
        return _last_query_embedding[1]
    return None


def warm_up_guardrail() -> None:
    """
    Pre-computes the ~20 domain-anchor embeddings at app launch instead
    of on whatever query happens to be the first one that isn't caught
    by the keyword whitelist. Same reasoning as warm_up_analyzer() in
    query_analyzer.py and warm_up_generator() in generator.py — this
    doesn't reduce the one-time cost, it just moves it earlier so a
    real user's query is never the one that pays it. The embedding
    model itself is already warmed separately by get_vectorstore() in
    app.py's initialize_app() — this only warms the additional anchor
    set on top of that. Safe to call even if the embedding model isn't
    available yet for any reason.
    """
    try:
        _get_anchor_embeddings()
        _get_offtopic_anchor_embeddings()
        logger.info("Guardrail domain + off-topic anchors warmed up.")
    except Exception:
        logger.warning("Guardrail anchor warm-up failed — will retry on first real query.")
