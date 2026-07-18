from src.rag.query_expander import expand_query


def test_singular_term_expands():
    result = expand_query("Data Engineer roles in Kolkata")
    assert "etl" in result.lower()
    assert "pipeline" in result.lower()


def test_plural_term_still_expands():
    # Regression test: "Data Engineers" (plural) previously failed to
    # match the "data engineer" key because the old word-boundary check
    # required an exact space-padded match. Real questions are almost
    # always phrased in the plural ("what skills do X need").
    result = expand_query("What skills do Data Engineers need?")
    assert "etl" in result.lower()
    assert "spark" in result.lower()


def test_unrelated_plural_word_does_not_partial_match():
    # "engineering" contains "engineer" as a substring but must not
    # match "data engineer" — there's no "data" adjacent to it here,
    # and no other key should fire either.
    result = expand_query("General engineering principles")
    assert result == "General engineering principles"


def test_short_acronym_does_not_match_inside_longer_word():
    # "ai" must not match inside "rain", "claim", "again", etc.
    result = expand_query("It might rain again in Chennai")
    assert result == "It might rain again in Chennai"


def test_short_acronym_matches_as_standalone_word():
    result = expand_query("AI jobs in Bangalore")
    assert "artificial intelligence" in result.lower()


def test_short_acronym_plural_still_matches():
    result = expand_query("Looking for UI roles")
    assert "user interface" in result.lower()


def test_no_known_terms_returns_query_unchanged():
    query = "Python developer with 3 years experience"
    assert expand_query(query) == query


def test_case_insensitive_matching():
    result = expand_query("DEVOPS engineer wanted")
    assert "kubernetes" in result.lower()


def test_multiple_terms_all_expand():
    result = expand_query("AI and ML roles in Pune")
    lowered = result.lower()
    assert "artificial intelligence" in lowered
    assert "deep learning" in lowered


def test_original_query_text_is_preserved():
    query = "What skills do Data Engineers need?"
    result = expand_query(query)
    assert result.startswith(query)
