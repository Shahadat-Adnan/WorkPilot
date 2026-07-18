from unittest.mock import patch

from langchain_core.documents import Document
from src.rag.nodes.retriever import retriever_node, _apply_role_filter


def _doc(title, location, url, company="Acme"):
    return Document(page_content="x", metadata={
        "title": title, "company": company, "location": location, "url": url,
    })


# ── The exact reported bug ───────────────────────────────────────────────────

def test_wrong_role_jobs_never_pad_results_to_final_k():
    candidates = [
        _doc("Data Scientist", "Kolkata, WB", "https://x.com/1"),
        _doc("Senior Data Scientist", "Kolkata, WB", "https://x.com/2"),
        _doc("Data Scientist II", "Kolkata, WB", "https://x.com/3"),
        _doc("Data Scientist", "Remote", "https://x.com/4"),
        # CHANGED: a same-role job in a DIFFERENT, non-remote city (e.g.
        # Mumbai when the user asked for Kolkata) is now excluded too —
        # see test_wrong_location_jobs_never_pad_results_to_final_k below
        # for the dedicated test covering that behavior. Kept here only
        # as a city-match/remote candidate, not an "other" one.
        _doc("Data Scientist", "Kolkata, WB", "https://x.com/5", company="Beta"),
        # These must NEVER appear, regardless of how few genuine matches exist
        _doc("Software Engineer", "Remote", "https://x.com/6"),
        _doc("Data Engineer", "Remote", "https://x.com/7"),
        _doc("AI/ML Engineer", "Bangalore, KA", "https://x.com/8"),
    ]
    with patch("src.rag.nodes.retriever.hybrid_search", return_value=candidates):
        result = retriever_node({
            "query": "Data Science jobs in Kolkata",
            "filters": {"role": "Data Scientist", "location": "Kolkata",
                        "freshness": "any", "skills": [], "source": None},
        })
    titles = [d["metadata"]["title"] for d in result["retrieved_docs"]]
    assert len(titles) == 5
    assert all("data scientist" in t.lower() for t in titles)
    assert "Software Engineer" not in titles
    assert "Data Engineer" not in titles
    assert "AI/ML Engineer" not in titles


def test_wrong_location_jobs_never_pad_results_to_final_k():
    # The exact reported bug: asking for "Data Analyst jobs in Kolkata"
    # returned jobs in Mumbai and other unrelated cities, because the old
    # _priority_merge backfilled the "other" bucket (neither city-match
    # nor remote) up to FINAL_K whenever city+remote didn't reach the
    # quota. Correct role but wrong, non-remote city must be excluded
    # just as strictly as wrong role is — showing 2 genuine matches is
    # correct, not something to "fix" by padding in a Mumbai posting.
    candidates = [
        _doc("Data Scientist", "Kolkata, WB", "https://x.com/1"),
        _doc("Data Scientist", "Remote", "https://x.com/2"),
        # Correct role, but neither Kolkata nor remote — must NEVER appear
        # when a location was explicitly requested.
        _doc("Data Scientist", "Mumbai, MH", "https://x.com/3"),
        _doc("Data Scientist", "Hyderabad, TS", "https://x.com/4"),
    ]
    with patch("src.rag.nodes.retriever.hybrid_search", return_value=candidates):
        result = retriever_node({
            "query": "Data Scientist jobs in Kolkata",
            "filters": {"role": "Data Scientist", "location": "Kolkata",
                        "freshness": "any", "skills": [], "source": None},
        })
    locations = [d["metadata"]["location"] for d in result["retrieved_docs"]]
    assert len(locations) == 2
    assert "Mumbai, MH" not in locations
    assert "Hyderabad, TS" not in locations


def test_generic_query_without_location_still_gets_other_bucket_backfill():
    # A fully generic query has no city to be "other" relative to, so the
    # exclusion above must NOT apply when filters["location"] is empty —
    # this is a location-scoped behavior change, not a blanket removal of
    # the "other" bucket.
    candidates = [
        _doc("Data Scientist", "Remote", "https://x.com/1"),
        _doc("Data Scientist", "Mumbai, MH", "https://x.com/2"),
        _doc("Data Scientist", "Hyderabad, TS", "https://x.com/3"),
    ]
    with patch("src.rag.nodes.retriever.hybrid_search", return_value=candidates):
        result = retriever_node({
            "query": "Data Scientist jobs",
            "filters": {"role": "Data Scientist", "location": "",
                        "freshness": "any", "skills": [], "source": None},
        })
    assert len(result["retrieved_docs"]) == 3


def test_city_priority_ordering_preserved_after_role_filtering():
    candidates = [
        _doc("Data Scientist", "Kolkata, WB", "https://x.com/1", company="Acme"),
        _doc("Data Scientist", "Kolkata, WB", "https://x.com/2", company="Beta"),
        _doc("Data Scientist", "Remote", "https://x.com/3", company="Gamma"),
        _doc("Software Engineer", "Kolkata, WB", "https://x.com/4", company="Delta"),  # wrong role, same city
    ]
    with patch("src.rag.nodes.retriever.hybrid_search", return_value=candidates):
        result = retriever_node({
            "query": "Data Science jobs in Kolkata",
            "filters": {"role": "Data Scientist", "location": "Kolkata",
                        "freshness": "any", "skills": [], "source": None},
        })
    docs = result["retrieved_docs"]
    assert len(docs) == 3
    assert docs[0]["metadata"]["location"] == "Kolkata, WB"
    assert docs[1]["metadata"]["location"] == "Kolkata, WB"
    assert docs[2]["metadata"]["location"] == "Remote"


def test_zero_matching_role_returns_empty_not_a_crash():
    candidates = [_doc("Data Scientist", "Kolkata, WB", "https://x.com/1")]
    with patch("src.rag.nodes.retriever.hybrid_search", return_value=candidates):
        result = retriever_node({
            "query": "Nurse jobs",
            "filters": {"role": "Nurse Practitioner", "location": "",
                        "freshness": "any", "skills": [], "source": None},
        })
    assert result["retrieved_docs"] == []


def test_no_role_specified_skips_filter_entirely():
    # A generic query with no specific role must not be affected at all —
    # the role filter should be a no-op when filters["role"] is empty.
    candidates = [
        _doc("Data Scientist", "Kolkata, WB", "https://x.com/1"),
        _doc("Software Engineer", "Kolkata, WB", "https://x.com/2"),
    ]
    result = _apply_role_filter(candidates, {"role": None})
    assert len(result) == 2
    result2 = _apply_role_filter(candidates, {})
    assert len(result2) == 2


# ── Unit-level checks on _apply_role_filter directly ────────────────────────

def test_apply_role_filter_matches_case_insensitively_and_substring():
    candidates = [
        _doc("Senior DATA SCIENTIST", "X", "https://x.com/1"),
        _doc("Data Scientist II", "X", "https://x.com/2"),
        _doc("Data Engineer", "X", "https://x.com/3"),
    ]
    result = _apply_role_filter(candidates, {"role": "Data Scientist"})
    assert len(result) == 2
    titles = [d.metadata["title"] for d in result]
    assert "Data Engineer" not in titles


def test_apply_role_filter_does_not_gracefully_degrade():
    # Unlike _apply_source_filter/_apply_freshness_filter/_apply_skills_filter,
    # this one must return an EMPTY list when nothing matches, not fall
    # back to the unfiltered candidates.
    candidates = [_doc("Software Engineer", "X", "https://x.com/1")]
    result = _apply_role_filter(candidates, {"role": "Data Scientist"})
    assert result == []


# ── Dynamic BM25 gate (replaced the earlier hardcoded synonym approach) ─────

def test_compound_punctuated_titles_now_match():
    # The original bug this whole filter exists to fix: a literal phrase
    # match ("ai engineer" in title.lower()) fails against nearly every
    # real compound title, since punctuation breaks the phrase.
    candidates = [
        _doc("AI / ML Engineer", "X", "https://x.com/1"),
        _doc("AI/ML Engineer", "X", "https://x.com/2"),
        _doc("AI/ML Engineer(s)-61060", "X", "https://x.com/3"),
        _doc("Software Engineer", "X", "https://x.com/4"),  # must stay excluded
    ]
    result = _apply_role_filter(candidates, {"role": "AI Engineer"})
    titles = {d.metadata["title"] for d in result}
    assert "AI / ML Engineer" in titles
    assert "AI/ML Engineer" in titles
    assert "AI/ML Engineer(s)-61060" in titles
    assert "Software Engineer" not in titles


def test_sibling_roles_stay_separated_without_query_expansion():
    # An earlier version of this fix ran `role` through the project's
    # general-purpose query_expander before scoring, reasoning that
    # "AI Engineer" -> "machine learning" synonyms would help recall.
    # That measurably backfired: TARGET_JOB_ROLES treats "AI Engineer"
    # and "Machine Learning Engineer" as distinct roles, and the
    # expansion's extra literal words ("machine", "learning") made
    # "Machine Learning Engineer" postings outscore genuine "AI/ML
    # Engineer" ones. This guards against that regression coming back.
    candidates = [
        _doc("AI/ML Engineer", "X", "https://x.com/1"),
        _doc("Machine Learning Engineer", "X", "https://x.com/2"),
    ]
    result = _apply_role_filter(candidates, {"role": "AI Engineer"})
    titles = {d.metadata["title"] for d in result}
    assert "AI/ML Engineer" in titles
    assert "Machine Learning Engineer" not in titles


def test_tiny_candidate_set_does_not_collapse_to_negative_scores():
    # With very few titles, a shared common word (e.g. "data" appearing
    # in every candidate) can drive classic BM25's IDF negative — and
    # rank_bm25's own epsilon-floor for that case can itself go negative
    # when the small corpus's average IDF is negative, silently breaking
    # the relative-threshold comparison. This is why scoring is done
    # with a "+1 smoothed" IDF instead of rank_bm25 directly.
    candidates = [
        _doc("Senior Data Scientist", "X", "https://x.com/1"),
        _doc("Data Scientist II", "X", "https://x.com/2"),
        _doc("Data Engineer", "X", "https://x.com/3"),
    ]
    result = _apply_role_filter(candidates, {"role": "Data Scientist"})
    titles = {d.metadata["title"] for d in result}
    assert titles == {"Senior Data Scientist", "Data Scientist II"}
