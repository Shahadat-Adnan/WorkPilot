"""
Generator node — produces the final answer from retrieved job data.

Search intent (find me jobs) is rendered DETERMINISTICALLY in Python,
straight from each doc's metadata — no LLM call involved. This was a
deliberate change after repeated failures asking a local 4B model
(gemma3:4b) to reliably enumerate and format 10-20 structured job
listings: it would skip items, misnumber them, abandon the requested
template entirely, or pad out to a stated count by repeating jobs it
had already listed. A local model that size is good at synthesis and
short-form reasoning; it is not reliable at exact, complete, long-form
structured enumeration, and no amount of additional prompting fully
fixed that. Since search intent doesn't need reasoning — it needs an
accurate, complete listing of exactly what was retrieved — there's
nothing here an LLM does better than direct formatting.

Analytical and knowledge intents ("which companies hire the most",
"what skills do I need") still go through the LLM, because those
genuinely require synthesis across the retrieved documents rather than
just displaying them.

Each of those two intents has a "basic" and "detailed" system-prompt
variant. Default is basic — a short, concrete answer (aim for 3-6
bullets), which is both what most queries actually want and meaningfully
faster to generate than a full multi-section breakdown, since output
length is the dominant cost in local LLM decode time. "Detailed" only
kicks in when the query itself contains an explicit signal (e.g.
"detailed", "elaborate", "in-depth" — see _detect_detail_level() in
query_analyzer.py, a plain keyword check, not an LLM judgment call).
Retrieval and filtering are completely unaffected either way — this only
changes how the already-correctly-filtered docs get summarized.
"""

from langchain_openai import ChatOpenAI
from langchain_core.messages import SystemMessage, HumanMessage
from langsmith import traceable

from src.rag.config import (
    GENERATOR_MODEL, FALLBACK_MODEL, LLM_TEMPERATURE,
    OPENROUTER_API_KEY, OPENROUTER_BASE_URL,
    OPENROUTER_TIMEOUT_SECONDS, OPENROUTER_MAX_RETRIES,
)
from src.rag.job_utils import is_remote
from src.logging_system import get_logger

logger = get_logger(__name__)


_ANALYTICAL_SYSTEM_BASIC = """You are a job market analyst for India tech roles.
Analyse the job data in the <jobs> block and answer the question briefly.

Give a direct, concise answer: the specific names, skills, or counts that
actually answer the question, as a short bullet list (aim for 3-6 bullets)
or one short paragraph. Skip background context, caveats, and elaboration
beyond what's needed to answer accurately — but stay specific and grounded
in the actual data, not vague or generic.

If the <jobs> data doesn't contain enough information to answer, say so plainly instead of guessing.

Never copy XML tags or raw job data into your answer."""


_ANALYTICAL_SYSTEM_DETAILED = """You are a job market analyst for India tech roles.
Analyse the job data in the <jobs> block and answer the question.
Format your response in clean Markdown with headers (##) and bullet points.
Be specific — cite actual company names, skill names, and counts from the data.
If you reference what a specific job actually involves, summarize its
description in 20-30 words of your own — never reproduce it at length or
copy it verbatim, no matter how long the original is.

If the <jobs> data doesn't contain enough information to fully answer some
part of the question, say so plainly (e.g. "the current data doesn't show
X") instead of guessing or inferring an answer that isn't actually
supported by what's there. An honest partial answer is always better than
a confident-sounding fabricated one.

Never copy XML tags or raw job data into your answer."""


_KNOWLEDGE_SYSTEM_BASIC = """You are a tech career advisor for the Indian job market.
Use the job listings in the <jobs> block as evidence. Answer briefly and directly.

Give a short, concrete answer: the key skills, facts, or takeaways that
actually answer the question, as a compact bullet list (aim for 3-6
bullets). Skip step-by-step recommendations, multi-section structure, and
lengthy explanation unless essential — but stay specific and grounded in
the actual job listings, not generic career advice.

If the <jobs> data doesn't contain enough information to answer, say so plainly instead of guessing.

Never copy XML tags or raw job data into your answer."""


_KNOWLEDGE_SYSTEM_DETAILED = """You are a tech career advisor for the Indian job market.
Use the job listings in the <jobs> block as real-world evidence to answer.
Format in clean Markdown with ## headers, bullet points, and **bold** key terms.

Structure:
1. Direct answer to the question
2. Evidence from actual job listings (cite companies and role titles)
3. Practical next steps or recommendations

If you reference what a specific job actually involves, summarize its
description in 20-30 words of your own — never reproduce it at
length or copy it verbatim, no matter how long the original is.

If the <jobs> data doesn't contain enough information to fully answer some
part of the question, say so plainly instead of guessing or inferring an
answer that isn't actually supported by what's there. An honest partial
answer is always better than a confident-sounding fabricated one.

Never copy XML tags or raw job data into your answer."""


_generator_llm = None
_fallback_llm  = None


def _get_generator():
    """Primary generator client — OpenRouter, GENERATOR_MODEL (see src/rag/config.py)."""
    global _generator_llm
    if _generator_llm is None:
        _generator_llm = ChatOpenAI(
            model=GENERATOR_MODEL,
            base_url=OPENROUTER_BASE_URL,
            api_key=OPENROUTER_API_KEY,
            temperature=LLM_TEMPERATURE,
            timeout=OPENROUTER_TIMEOUT_SECONDS,
            max_retries=OPENROUTER_MAX_RETRIES,
        )
    return _generator_llm


def _get_fallback_generator():
    """
    Fallback generator client — OpenRouter, FALLBACK_MODEL (see
    src/rag/config.py). Only
    invoked when the primary model call raises (timeout, rate limit,
    provider-side error, etc.) — see generator_node/stream_generator_answer
    below. Never used as a first choice. Same timeout/retry budget as
    the primary client (see OPENROUTER_TIMEOUT_SECONDS/MAX_RETRIES).
    """
    global _fallback_llm
    if _fallback_llm is None:
        _fallback_llm = ChatOpenAI(
            model=FALLBACK_MODEL,
            base_url=OPENROUTER_BASE_URL,
            api_key=OPENROUTER_API_KEY,
            temperature=LLM_TEMPERATURE,
            timeout=OPENROUTER_TIMEOUT_SECONDS,
            max_retries=OPENROUTER_MAX_RETRIES,
        )
    return _fallback_llm


def warm_up_generator() -> None:
    """
    Was: preload the local Ollama model into RAM at app launch. Now the
    generator is a remote OpenRouter API call, so there's no model to
    preload — this instead does a cheap connectivity/auth check at
    startup, so a bad/missing OPENROUTER_API_KEY surfaces immediately in
    the startup logs instead of silently on the user's first analytical
    question. Kept the same name/signature so api.py's call site doesn't
    need to change.
    """
    try:
        _get_generator().invoke([HumanMessage(content="ping")])
        logger.info("Generator (OpenRouter) reachable.")
    except Exception:
        logger.warning("Generator warm-up failed — check OPENROUTER_API_KEY. Will retry on first real query.")


@traceable(name="generator_node", run_type="chain")
def generator_node(state: dict) -> dict:
    query   = state["query"]
    intent  = state.get("intent", "search")
    docs    = state.get("retrieved_docs", [])
    filters = state.get("filters", {})

    if not docs:
        return {"answer": _no_results_message(filters)}

    if intent == "search":
        answer = _render_search_results(docs, filters)
        logger.info(f"Generator [search]: {len(docs)} jobs rendered directly, no LLM call.")
        return {"answer": answer}

    messages = _build_llm_messages(query, intent, docs, filters)

    try:
        response = _get_generator().invoke(messages)
        answer   = response.content.strip()
    except Exception:
        logger.exception(f"Primary generator ({GENERATOR_MODEL}) call failed — trying fallback.")
        try:
            response = _get_fallback_generator().invoke(messages)
            answer   = response.content.strip()
            logger.warning(f"Fallback generator ({FALLBACK_MODEL}) served this request.")
        except Exception:
            logger.exception(f"Fallback generator ({FALLBACK_MODEL}) also failed.")
            answer = "Something went wrong generating an answer. Please try again in a moment."

    detail_level = filters.get("detail_level", "basic")
    logger.info(f"Generator [{intent}/{detail_level}]: {len(answer)} chars.")
    return {"answer": answer}


def _build_llm_messages(query: str, intent: str, docs: list[dict], filters: dict) -> list:
    """
    Shared by generator_node (synchronous, used by the compiled graph)
    and stream_generator_answer (used by JobMarketAgent.chat_stream) —
    both need the identical prompt-variant selection and context
    formatting, just invoked differently (.invoke() vs .stream()).
    """
    detail_level = filters.get("detail_level", "basic")
    variant_map = {
        "analytical": {"basic": _ANALYTICAL_SYSTEM_BASIC, "detailed": _ANALYTICAL_SYSTEM_DETAILED},
        "knowledge":  {"basic": _KNOWLEDGE_SYSTEM_BASIC,  "detailed": _KNOWLEDGE_SYSTEM_DETAILED},
    }
    variants      = variant_map.get(intent, variant_map["knowledge"])
    system_prompt = variants.get(detail_level, variants["basic"])

    # CHANGED: basic answers only need enough per-doc signal to produce
    # 3-6 bullets from, not full-length descriptions — this compounds
    # with the AGGREGATOR_K_BASIC reduction (see aggregator.py) instead
    # of fighting against it. Detailed answers keep the original 50-word
    # cap since they explicitly ask for more depth.
    max_desc_words = 25 if detail_level == "basic" else 50
    context_block  = _format_context(docs, max_desc_words=max_desc_words)
    user_msg       = _build_user_message(query, context_block, filters)

    return [
        SystemMessage(content=system_prompt),
        HumanMessage(content=user_msg),
    ]


@traceable(name="stream_generator_answer", run_type="chain")
def stream_generator_answer(query: str, intent: str, docs: list[dict], filters: dict):
    """
    Streaming counterpart to generator_node's LLM-calling branch — used
    only by JobMarketAgent.chat_stream(), only for analytical/knowledge
    intent (search intent and guardrail responses are already instant,
    with no LLM call at all, so there's nothing to stream for them —
    callers should route those cases to generator_node instead).

    Yields plain text chunks as they arrive from OpenRouter, so a caller
    can display them incrementally (e.g. Streamlit's st.write_stream())
    instead of waiting for the complete answer before showing anything.
    This doesn't reduce total generation time — it changes when the
    user sees output start appearing, which is a real but different
    kind of latency improvement from everything else in this file.

    Falls back to FALLBACK_MODEL only if the primary stream fails before
    yielding any content (i.e. the failure is a clean connection/auth/
    rate-limit error, not a mid-stream drop). Once real content has
    already been yielded, switching models mid-answer would produce a
    visibly broken/inconsistent response, so at that point we just
    surface the error instead of silently splicing in a different model.
    """
    messages    = _build_llm_messages(query, intent, docs, filters)
    yielded_any = False

    try:
        for chunk in _get_generator().stream(messages):
            if chunk.content:
                yielded_any = True
                yield chunk.content
    except Exception:
        if yielded_any:
            logger.exception(f"Primary generator ({GENERATOR_MODEL}) stream failed mid-answer.")
            yield "\n\n*(connection interrupted — please try again)*"
            return
        logger.exception(f"Primary generator ({GENERATOR_MODEL}) stream failed — trying fallback.")
        try:
            for chunk in _get_fallback_generator().stream(messages):
                if chunk.content:
                    yield chunk.content
            logger.warning(f"Fallback generator ({FALLBACK_MODEL}) served this streamed request.")
        except Exception:
            logger.exception(f"Fallback generator ({FALLBACK_MODEL}) also failed.")
            yield "Something went wrong generating an answer. Please try again in a moment."


def _no_results_message(filters: dict) -> str:
    location = filters.get("location")
    role     = filters.get("role")
    parts    = []
    if role:
        parts.append(f"**{role}**")
    if location:
        parts.append(f"in **{location}**")
    what = " ".join(parts) if parts else "your query"
    return (
        f"No job listings found for {what} in the current index."
    )


# ── Search intent: deterministic rendering, no LLM ──────────────────────────

def _render_search_results(docs: list[dict], filters: dict) -> str:
    """
    Renders every doc in `docs` directly from its metadata. `docs` is
    already ordered by retriever_node's priority merge (city-specific
    matches first, then remote fills the remaining slots), so this
    function's only job is to label that ordering clearly and never
    drop, reorder, or duplicate anything — since it's a straight
    enumerate() over the actual list, all three are structurally
    guaranteed rather than dependent on model behavior.
    """
    location = (filters.get("location") or "").strip()

    total  = len(docs)
    city_n = sum(1 for d in docs if _matches_location(d, location)) if location else 0
    rem_n  = sum(1 for d in docs if is_remote(d.get("metadata", {}).get("location") or ""))

    lines = []
    if location:
        lines.append(
            f"Found **{total}** job(s) — **{city_n}** in **{location.title()}**, "
            f"**{rem_n}** remote/WFH.\n"
        )
    else:
        lines.append(f"Found **{total}** job(s):\n")

    current_section = None
    n = 0

    for doc in docs:
        n += 1
        meta = doc.get("metadata", {})
        section = _section_for(doc, location) if location else None

        if section is not None and section != current_section:
            lines.append(f"\n### {_section_header(section, location)}\n")
            current_section = section

        lines.append(_render_job_card(n, meta))

    if total < 10:
        lines.append(
            f"Only {total} matching job(s) found in the current index — "
        )

    return "\n".join(lines)


def _matches_location(doc: dict, location: str) -> bool:
    loc = (doc.get("metadata", {}).get("location") or "").lower()
    return location.lower() in loc


def _section_for(doc: dict, location: str) -> str:
    meta    = doc.get("metadata", {})
    doc_loc = (meta.get("location") or "").lower()
    if location and location.lower() in doc_loc:
        return "city"
    if is_remote(doc_loc):
        return "remote"
    return "other"


def _section_header(section: str, location: str) -> str:
    return {
        "city":   f"📍 Jobs in {location.title()}",
        "remote": "🌐 Remote / WFH Jobs",
        "other":  "📋 Other Locations",
    }[section]


def _render_job_card(n: int, meta: dict) -> str:
    title    = meta.get("title") or "N/A"
    company  = meta.get("company") or "N/A"
    location = meta.get("location") or "N/A"
    posted   = meta.get("posted_at") or ""
    salary   = meta.get("salary") or ""
    url      = meta.get("url") or "N/A"
    skills   = meta.get("skills") or "Not listed"

    lines = [f"**{n}.**", f"Title: {title}", f"Company: {company}", f"Location: {location}"]

    if posted:
        lines.append(f"Posted: {posted}")
    if salary:
        lines.append(f"Salary: {salary}")

    lines.append(f"URL: {url}")
    lines.append(f"Skills: {skills}")

    # Plain "\n" is only a soft break in standard Markdown — most
    # renderers collapse it into a single space within the same
    # paragraph, which would run Title/Company/Location/etc together
    # on one line. Two trailing spaces before the newline forces a
    # real hard line break per the CommonMark spec, so each field is
    # guaranteed its own line regardless of which renderer displays it.
    card = "  \n".join(lines)
    return f"{card}\n\n---"


# ── Analytical / knowledge intents: still LLM-based ─────────────────────────

def _build_user_message(query: str, context_block: str, filters: dict) -> str:
    return f"<jobs>\n{context_block}\n</jobs>\n\nQuestion: {query}"


def _format_context(docs: list[dict], max_desc_words: int = 50) -> str:
    """
    One compact line per job instead of a full open/close XML tag per
    field. Same information as before (title/company/location/remote/
    posted/salary/skills/url/description), just without the pure
    formatting overhead of e.g. "<title>...</title>" repeated per field
    per doc — that overhead multiplies by doc count (up to AGGREGATOR_K),
    so trimming it here compounds with the earlier context-size work
    (AGGREGATOR_K reduction, 50-word description cap) instead of
    fighting against it.

    Empty/absent fields (no salary, no posted date) are omitted per job,
    same pattern already used in the search-intent card renderer.
    """
    lines = []

    for i, doc in enumerate(docs, 1):
        meta     = doc.get("metadata", {})
        title    = meta.get("title", "N/A")
        company  = meta.get("company", "N/A")
        location = meta.get("location", "N/A")
        posted   = meta.get("posted_at") or ""
        url      = meta.get("url", "N/A")
        skills   = meta.get("skills") or "Not listed"
        salary   = meta.get("salary") or ""
        remote   = is_remote(location)

        # The clean, standalone description field (not the concatenated
        # page_content blob) — word-truncated rather than char-truncated
        # so the model gets whole sentences of real content to reason
        # from and summarize, instead of an arbitrary mid-word cut.
        #
        # 50 words/doc rather than the full description: the model is
        # already instructed to summarize any specific job down to
        # 20-30 words in its OUTPUT, so 50 words of input is enough
        # signal for that without paying for hundreds of words per doc
        # across up to AGGREGATOR_K docs, most of which never gets used.
        description = meta.get("description") or ""
        words = description.split()
        desc = " ".join(words[:max_desc_words])
        if len(words) > max_desc_words:
            desc += "…"

        parts = [f"[{i}] {title} | {company} | {location}"]
        if remote:
            parts.append("Remote")
        if posted:
            parts.append(f"Posted:{posted}")
        if salary:
            parts.append(f"Salary:{salary}")
        parts.append(f"Skills:{skills}")
        parts.append(f"URL:{url}")
        if desc:
            parts.append(f"Description:{desc}")

        lines.append(" | ".join(parts))

    return "\n".join(lines)
