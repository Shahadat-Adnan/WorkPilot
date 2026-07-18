from langchain_core.documents import Document

from src.rag.job_utils import is_remote, deduplicate_docs


def test_is_remote_matches_common_keywords():
    assert is_remote("Remote")
    assert is_remote("Work From Home")
    assert is_remote("WFH")
    assert is_remote("Pan India")
    assert is_remote("Hybrid - Bangalore")


def test_is_remote_false_for_city_location():
    assert not is_remote("Kolkata, West Bengal")
    assert not is_remote("")
    assert not is_remote(None)


def test_dedup_exact_url_match():
    docs = [
        Document(page_content="a", metadata={"title": "X", "company": "Y", "location": "Z",
                                              "url": "https://a.com/1"}),
        Document(page_content="a", metadata={"title": "X", "company": "Y", "location": "Z",
                                              "url": "https://a.com/1"}),
    ]
    result = deduplicate_docs(docs)
    assert len(result) == 1


def test_dedup_signature_match_with_different_tracking_urls():
    # The real-world LinkedIn scenario: same posting, different
    # tracking-param URL each time it's scraped.
    docs = [
        Document(page_content="a", metadata={"title": "Data Analyst", "company": "hackajob",
                                              "location": "Bengaluru, India",
                                              "url": "https://x.com/job?trackingId=aaa"}),
        Document(page_content="a", metadata={"title": "Data Analyst", "company": "hackajob",
                                              "location": "Bengaluru, India",
                                              "url": "https://x.com/job?trackingId=bbb"}),
    ]
    result = deduplicate_docs(docs)
    assert len(result) == 1


def test_dedup_keeps_genuinely_different_jobs():
    docs = [
        Document(page_content="a", metadata={"title": "Data Analyst", "company": "Acme",
                                              "location": "Mumbai", "url": "https://x.com/1"}),
        Document(page_content="a", metadata={"title": "Data Analyst", "company": "Acme",
                                              "location": "Chennai", "url": "https://x.com/2"}),
    ]
    result = deduplicate_docs(docs)
    assert len(result) == 2


def test_dedup_works_on_serialized_dicts_not_just_documents():
    docs = [
        {"page_content": "a", "metadata": {"title": "X", "company": "Y", "location": "Z",
                                            "url": "https://a.com/1"}},
        {"page_content": "a", "metadata": {"title": "X", "company": "Y", "location": "Z",
                                            "url": "https://a.com/1"}},
    ]
    result = deduplicate_docs(docs)
    assert len(result) == 1
