"""
Shared helpers used across retriever_node, aggregator_node, and
generator_node — kept in one place so "what counts as remote", "what
counts as a duplicate posting", "does this title match the requested
role", and "how recent is this posting" can't drift out of sync
between nodes that each need the same answer.
"""

import math
import re

REMOTE_KEYWORDS = {"remote", "work from home", "wfh", "pan india", "anywhere", "hybrid"}


def is_remote(location_str: str) -> bool:
    return any(kw in (location_str or "").lower() for kw in REMOTE_KEYWORDS)


def deduplicate_docs(candidates):
    """
    Two-pass dedup to catch both exact and cross-platform duplicates.

    Pass 1 — URL (exact): catches the same job scraped twice under
             different role queries.

    Pass 2 — Signature (title+company+location, lowercased, stripped):
             catches the same job listed under different URLs. This
             matters a lot in practice: LinkedIn appends per-request
             tracking params (?position=&trackingId=&refId=...) to job
             URLs, so the exact-URL pass alone misses reposts and the
             same listing scraped across multiple pages/sessions —
             the signature pass catches those by content instead.

    Works on both langchain Document objects (with .metadata) and
    plain serialized dicts (with ["metadata"]) so retriever_node and
    aggregator_node can share this without extra conversion.
    """
    seen_urls:       set[str] = set()
    seen_signatures: set[str] = set()
    unique = []

    for doc in candidates:
        meta = doc.metadata if hasattr(doc, "metadata") else doc.get("metadata", {})

        url = (meta.get("url") or "").strip()

        title    = (meta.get("title")    or "").lower().strip()
        company  = (meta.get("company")  or "").lower().strip()
        location = (meta.get("location") or "").lower().strip()
        signature = f"{title}|{company}|{location}"

        if url and url in seen_urls:
            continue
        if signature in seen_signatures:
            continue

        seen_urls.add(url)
        seen_signatures.add(signature)
        unique.append(doc)

    return unique


# ═══════════════════════════════════════════════════════════════════════════
# Role matching — used by retriever_node's strict role filter and
# aggregator_node's role filter.
#
# The strict filter (retriever_node's _apply_role_filter) is correct to
# exist — before it, semantically-similar-but-wrong-role jobs (Data
# Engineer ranking for a "Data Scientist" query) got padded into results
# just to hit FINAL_K. But this used to be a hand-maintained system: a
# literal phrase match first ("ai engineer" in title.lower(), which broke
# on any punctuation), then a hardcoded table of "builder word" synonyms
# (engineer/developer/specialist/architect), filler words, and regex
# canonicalization patterns for known compounds (full-stack, devops,
# cybersecurity, etc.) — all of which had to be manually extended any
# time a new title convention showed up (e.g. "MLOps Engineer", "Site
# Reliability Engineer").
#
# This replaces that with a dynamic, corpus-driven BM25 gate instead:
# build a tiny BM25 index from just the current candidates' titles, score
# them against the role's own terms, and keep only candidates scoring at
# least _ROLE_MATCH_RELATIVE_THRESHOLD of the top score in that set.
#
# The relative threshold is what makes this work as a real gate rather
# than a soft signal — BM25's IDF math already down-weights ubiquitous
# words like "engineer" and up-weights rare ones like "scientist" or
# "cybersecurity" (that's exactly what the old hardcoded builder/filler
# word lists were hand-approximating), but a job that shares only the
# common word still scores above zero. A plain "score > 0" gate would
# still let "Data Engineer" leak into "Data Scientist" results, since
# they share "data" — the relative threshold is what actually excludes
# it, confirmed against real listings: "Data Scientist" scores roughly
# 4x higher than "Data Engineer" against a "data scientist" query, and
# the 0.45 threshold cleanly separates them.
#
# One real trade-off versus the old hardcoded approach: with a tiny
# candidate set (a handful of titles), BM25's IDF statistics are noisier
# than with a large corpus — this is a reasonable default for this
# dataset's size, but if you significantly grow the scraped corpus and
# results feel inconsistent, that's the first thing to revisit.
# ═══════════════════════════════════════════════════════════════════════════

_ROLE_TOKEN_PATTERN = re.compile(r"[a-z0-9]+")

# How high a candidate's title-BM25 score must be, relative to the top
# score among the current candidates, to count as a real role match.
# Tuned against real scraped titles (see retriever tests) — lower this
# if legitimate matches start getting dropped, raise it if wrong-role
# jobs start reappearing.
_ROLE_MATCH_RELATIVE_THRESHOLD = 0.45


def _tokenize_for_bm25(text: str) -> list[str]:
    return _ROLE_TOKEN_PATTERN.findall((text or "").lower())


def _bm25_title_scores(tokenized_titles: list, query_tokens: list, k1: float = 1.5, b: float = 0.75) -> list:
    """
    Minimal BM25 scoring implemented directly here rather than via
    rank_bm25.BM25Okapi, using a "+1 smoothed" IDF —
    log(1 + (N - df + 0.5) / (df + 0.5)) — that is always >= 0.

    This matters specifically because of HOW this is called: a fresh,
    tiny index built from just the current candidate set (as few as a
    handful of titles), not the whole corpus. Classic BM25 IDF goes
    negative when a term appears in more than half the documents (e.g.
    "data" appearing in every title of a small "Data Scientist" vs
    "Data Engineer" candidate set) — rank_bm25.BM25Okapi floors that at
    `epsilon * average_idf`, but with a small enough/common enough
    vocabulary the *average* idf across the set can itself be negative,
    making that floor negative too and pulling every score below zero.
    That was verified directly: a 3-title test corpus produced negative
    scores for every candidate, collapsing the max-score-relative
    threshold below to a meaningless comparison. The "+1 smoothed"
    variant can't go negative regardless of corpus size, so a term
    shared by everything just contributes ~nothing instead of actively
    penalizing every score.
    """
    n_docs = len(tokenized_titles)
    if n_docs == 0:
        return []

    doc_freq: dict = {}
    doc_lens = [len(toks) for toks in tokenized_titles]
    avg_len = sum(doc_lens) / n_docs if n_docs else 0.0

    for toks in tokenized_titles:
        for term in set(toks):
            doc_freq[term] = doc_freq.get(term, 0) + 1

    idf = {
        term: math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
        for term, df in doc_freq.items()
    }

    scores = []
    for toks, doc_len in zip(tokenized_titles, doc_lens):
        term_counts: dict = {}
        for t in toks:
            term_counts[t] = term_counts.get(t, 0) + 1

        score = 0.0
        for term in query_tokens:
            if term not in term_counts:
                continue
            tf = term_counts[term]
            denom = tf + k1 * (1 - b + b * doc_len / avg_len) if avg_len else tf
            score += idf.get(term, 0.0) * (tf * (k1 + 1)) / denom
        scores.append(score)

    return scores


def filter_candidates_by_role(candidates: list, role: str) -> list:
    """
    Dynamically scores each candidate's title against `role` using a
    fresh, tiny BM25 index built from just this candidate set, and keeps
    only those scoring within _ROLE_MATCH_RELATIVE_THRESHOLD of the top
    score. See the module comment above for why this replaced a
    hardcoded synonym/canonicalization approach, and _bm25_title_scores'
    docstring for why the scoring is implemented directly rather than
    via rank_bm25.

    Deliberately does NOT run `role` through query_expander.expand_query
    first, even though that module is already available — that function
    exists to broaden a free-text search query for recall (e.g. adding
    "machine learning" as a synonym for "ai" is exactly what you want
    when searching), but broadening is the wrong move for a strict
    identity gate: TARGET_JOB_ROLES treats "AI Engineer" and "Machine
    Learning Engineer" as distinct roles, and expanding "AI Engineer"
    with "machine learning" as literal extra query terms measurably
    made "Machine Learning Engineer" postings outscore genuine "AI/ML
    Engineer" ones in testing, since the expansion shares more literal
    words with the sibling role's title than with the target role's own
    compound title. Scoring on the role's own terms and letting BM25's
    IDF (computed from THIS candidate set) do the discrimination is what
    keeps sibling roles apart.
    """
    if not role or not candidates:
        return candidates

    titles_tokenized = [_tokenize_for_bm25(d.metadata.get("title") or "") for d in candidates]
    if not any(titles_tokenized):
        return []

    query_tokens = _tokenize_for_bm25(role)
    scores = _bm25_title_scores(titles_tokenized, query_tokens)

    max_score = max(scores) if scores else 0.0
    if max_score <= 0:
        return []

    threshold = _ROLE_MATCH_RELATIVE_THRESHOLD * max_score
    return [doc for doc, score in zip(candidates, scores) if score >= threshold]


# ═══════════════════════════════════════════════════════════════════════════
# Recency scoring — used by retriever_node's ranking so newer postings
# are favoured over older ones with the same relevance score, instead of
# ranking purely on semantic/keyword similarity and letting posting age
# be invisible to the ordering.
# ═══════════════════════════════════════════════════════════════════════════

_RECENCY_UNIT_HOURS = {
    "minute": 1 / 60, "min": 1 / 60,
    "hour": 1,
    "day": 24,
    "week": 24 * 7,
    "month": 24 * 30,
    "year": 24 * 365,
}

_RECENCY_PATTERN = re.compile(
    r"(\d+)\s*(minute|min|hour|day|week|month|year)s?\s*ago", re.IGNORECASE
)

# Used when posted_at is missing or in a format this doesn't recognise.
# Treated as "about a month old" — a neutral middle value so a posting
# with a real, recent timestamp always outranks it, but it isn't
# punished as harshly as something explicitly posted months ago.
_UNKNOWN_POSTED_HOURS = 24 * 30


def parse_posted_hours_ago(posted_at: str | None) -> float:
    """Converts a relative timestamp string ("2 days ago") into hours."""
    if not posted_at:
        return _UNKNOWN_POSTED_HOURS

    text = posted_at.strip().lower()

    if text in ("just now", "today"):
        return 0.0
    if text == "yesterday":
        return 24.0

    match = _RECENCY_PATTERN.search(text)
    if not match:
        return _UNKNOWN_POSTED_HOURS

    amount, unit = int(match.group(1)), match.group(2)
    return amount * _RECENCY_UNIT_HOURS[unit]


def recency_score(posted_at: str | None) -> float:
    """
    Normalized recency score in (0, 1] — 1.0 for "just posted", decaying
    smoothly as the posting ages. Scaled so ~1 day ago sits around 0.5,
    which keeps the decay gentle enough that a much more relevant older
    posting can still outrank a barely-relevant brand-new one once
    blended with the relevance score (see retriever.py).
    """
    hours = parse_posted_hours_ago(posted_at)
    return 1.0 / (1.0 + hours / 24.0)
