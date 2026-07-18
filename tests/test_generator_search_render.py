from unittest.mock import patch

from src.rag.nodes.generator import generator_node


def _doc(title, company, location, url, **extra):
    meta = {
        "title": title, "company": company, "location": location, "url": url,
        "source": "linkedin", "posted_at": "2 days ago",
        "scraped_at": "2026-07-03T19:48:03", "skills": "Python", "salary": "",
    }
    meta.update(extra)
    return {"page_content": "x", "metadata": meta}


def test_search_intent_never_calls_the_llm():
    docs = [_doc("Data Scientist", "Acme", "Kolkata, WB", "https://x.com/1")]
    with patch("src.rag.nodes.generator._get_generator") as mock_gen:
        generator_node({"query": "q", "intent": "search", "retrieved_docs": docs, "filters": {}})
        assert not mock_gen.called


def test_all_docs_appear_numbered_sequentially():
    docs = [_doc(f"Role {i}", f"Co{i}", "Kolkata, WB", f"https://x.com/{i}") for i in range(1, 21)]
    result = generator_node({"query": "q", "intent": "search", "retrieved_docs": docs,
                              "filters": {"location": "Kolkata"}})
    answer = result["answer"]
    for i in range(1, 21):
        assert f"**{i}.**" in answer
    for i in range(1, 21):
        assert f"https://x.com/{i}" in answer


def test_city_jobs_grouped_before_remote_jobs():
    docs = [
        _doc("Data Engineer", "MumbaiCo", "Mumbai, MH", "https://x.com/1"),
        _doc("Data Engineer", "RemoteCo", "Remote", "https://x.com/2"),
    ]
    result = generator_node({"query": "q", "intent": "search", "retrieved_docs": docs,
                              "filters": {"location": "Mumbai"}})
    answer = result["answer"]
    assert answer.find("Jobs in Mumbai") < answer.find("Remote / WFH")
    assert answer.find("https://x.com/1") < answer.find("https://x.com/2")


def test_search_card_has_all_seven_requested_fields():
    docs = [_doc("SB-1456-AI Engineer", "Softobiz", "Kochi, Kerala, India",
                  "https://in.linkedin.com/jobs/view/sb-1456-ai-engineer-at-softobiz-4436933700",
                  skills="AWS, Algorithms, Azure, LangGraph, Python",
                  posted_at="2 days ago", salary="12-18 LPA")]
    result = generator_node({"query": "q", "intent": "search", "retrieved_docs": docs, "filters": {}})
    answer = result["answer"]

    assert "Title: SB-1456-AI Engineer" in answer
    assert "Company: Softobiz" in answer
    assert "Location: Kochi, Kerala, India" in answer
    assert "Posted: 2 days ago" in answer
    assert "Salary: 12-18 LPA" in answer
    assert "URL: https://in.linkedin.com/jobs/view/sb-1456-ai-engineer-at-softobiz-4436933700" in answer
    assert "Skills: AWS, Algorithms, Azure, LangGraph, Python" in answer


def test_search_card_omits_posted_and_salary_when_not_available():
    docs = [_doc("Data Scientist", "Acme", "Kolkata, WB", "https://x.com/1",
                  posted_at="", salary="")]
    result = generator_node({"query": "q", "intent": "search", "retrieved_docs": docs, "filters": {}})
    answer = result["answer"]
    assert "Posted:" not in answer
    assert "Salary:" not in answer


def test_search_card_excludes_fields_not_in_the_requested_format():
    # Source, Scraped At, and Description must NOT appear in the
    # search-intent card — only Title/Company/Location/Posted/Salary/URL/Skills.
    docs = [_doc("Data Scientist", "Acme", "Kolkata, WB", "https://x.com/1",
                  description="Some real description text.")]
    result = generator_node({"query": "q", "intent": "search", "retrieved_docs": docs, "filters": {}})
    answer = result["answer"]

    assert "Source:" not in answer
    assert "Scraped At:" not in answer
    assert "Some real description text." not in answer


def test_fields_use_markdown_hard_breaks_not_soft_breaks():
    # Plain "\n" is only a soft break in standard Markdown and can
    # collapse into a single space in some renderers, running fields
    # together on one line. Each field line must end with two trailing
    # spaces (the CommonMark hard-break convention) so Title/Company/
    # Location/etc are guaranteed to render as separate lines.
    docs = [_doc("AI Engineer", "Softobiz", "Kochi, Kerala, India", "https://x.com/1")]
    result = generator_node({"query": "q", "intent": "search", "retrieved_docs": docs, "filters": {}})
    answer = result["answer"]

    assert "Title: AI Engineer  \nCompany: Softobiz  \nLocation: Kochi, Kerala, India  \n" in answer


def test_no_docs_returns_no_results_message_not_a_crash():
    result = generator_node({"query": "q", "intent": "search", "retrieved_docs": [],
                              "filters": {"role": "Data Engineer", "location": "Pune"}})
    assert "No job listings found" in result["answer"]


def test_analytical_intent_still_uses_the_llm():
    docs = [_doc("Data Scientist", "Acme", "Kolkata, WB", "https://x.com/1")]
    with patch("src.rag.nodes.generator._get_generator") as mock_gen:
        mock_gen.return_value.invoke.return_value.content = "## Analysis\n- Acme hires the most."
        result = generator_node({"query": "which companies hire the most", "intent": "analytical",
                                  "retrieved_docs": docs, "filters": {}})
        assert mock_gen.return_value.invoke.called
        assert "Analysis" in result["answer"]


def test_analytical_context_uses_clean_description_field_not_page_content():
    from src.rag.nodes.generator import _format_context
    docs = [{
        "page_content": "Data Scientist at Acme in Kolkata. Skills: Python. "
                         "This prefix would eat the character budget in the old approach.",
        "metadata": {
            "title": "Data Scientist", "company": "Acme", "location": "Kolkata, WB",
            "posted_at": "2 days ago", "url": "https://x.com/1", "skills": "Python",
            "salary": "", "description": "A clean real description with real detail.",
        },
    }]
    xml = _format_context(docs)
    assert "A clean real description with real detail." in xml
    assert "This prefix would eat the character budget" not in xml


def test_analytical_context_truncates_long_description_by_words():
    from src.rag.nodes.generator import _format_context
    long_description = " ".join(f"word{i}" for i in range(300))
    docs = [{
        "page_content": "x",
        "metadata": {
            "title": "X", "company": "Y", "location": "Z", "posted_at": "N/A",
            "url": "https://x.com/1", "skills": "Python", "salary": "",
            "description": long_description,
        },
    }]
    xml = _format_context(docs, max_desc_words=200)
    assert "word199" in xml     # within the 200-word budget
    assert "word250" not in xml  # beyond the budget, correctly cut
    assert "…" in xml           # truncation marker present


def test_analytical_system_prompt_instructs_20_to_30_word_summaries():
    from src.rag.nodes.generator import _ANALYTICAL_SYSTEM_DETAILED, _KNOWLEDGE_SYSTEM_DETAILED
    assert "20-30 words" in _ANALYTICAL_SYSTEM_DETAILED
    assert "20-30 words" in _KNOWLEDGE_SYSTEM_DETAILED
