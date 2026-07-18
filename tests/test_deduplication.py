from src.pipeline import deduplicate_jobs


def test_exact_duplicate_url_keeps_only_first_occurrence():
    jobs = [
        {"title": "Junior Data Analyst", "company": "Heat and control south asia pvt ltd", "url": "https://www.linkedin.com/jobs/view/abc123"},
        {"title": "Junior Data Analyst", "company": "Heat and control south asia pvt ltd", "url": "https://www.linkedin.com/jobs/view/abc123"},
    ]

    result = deduplicate_jobs(jobs)

    assert len(result) == 1
    assert result[0]["title"] == "Junior Data Analyst"


def test_distinct_urls_are_both_kept():
    jobs = [
        {"title": "Data Analyst", "company": "Acme", "url": "https://www.linkedin.com/jobs/view/aaa"},
        {"title": "Data Analyst", "company": "Acme", "url": "https://www.linkedin.com/jobs/view/bbb"},
    ]

    result = deduplicate_jobs(jobs)

    assert len(result) == 2


def test_same_role_different_companies_or_cities_not_treated_as_duplicates():
    # title+company repeating legitimately (same company hiring for the
    # same role in two cities) must NOT collapse into one, only the URL
    # decides duplication
    jobs = [
        {"title": "Data Analyst", "company": "Acme", "location": "Kolkata", "url": "https://www.linkedin.com/jobs/view/city1"},
        {"title": "Data Analyst", "company": "Acme", "location": "Mumbai", "url": "https://www.linkedin.com/jobs/view/city2"},
    ]

    result = deduplicate_jobs(jobs)

    assert len(result) == 2


def test_url_matching_is_case_and_whitespace_insensitive():
    jobs = [
        {"title": "Data Analyst", "company": "Acme", "url": "https://www.linkedin.com/jobs/view/ABC"},
        {"title": "Data Analyst", "company": "Acme", "url": "  https://www.linkedin.com/jobs/view/abc  "},
    ]

    result = deduplicate_jobs(jobs)

    assert len(result) == 1


def test_empty_list_returns_empty_list():
    assert deduplicate_jobs([]) == []


def test_job_with_missing_url_is_dropped():
    jobs = [{"title": "Data Analyst", "company": "Acme", "url": ""}]

    result = deduplicate_jobs(jobs)

    assert result == []
