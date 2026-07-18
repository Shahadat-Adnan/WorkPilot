def job_to_text_block(job: dict) -> str:
    """
    Renders one job as a self-contained plain-text block for the RAG
    memory file. Every field that matters for retrieval and answering
    is emitted inline — no JSON structure, no labels that add noise
    to embeddings.
    """

    location  = job.get("location") or "Not specified"
    posted_at = job.get("posted_at")
    skills    = job.get("skills")
    salary    = job.get("salary")

    lines = [
        f"Title: {job['title']}",
        f"Company: {job['company']}",
        f"Location: {location}",
        f"Source: {job['source']}",
        f"URL: {job['url']}",
        f"Scraped At: {job['scraped_at']}",
    ]

    if posted_at:
        lines.append(f"Posted: {posted_at}")

    if salary:
        lines.append(f"Salary/CTC: {salary}")

    # Skills line only emitted when skills were actually detected.
    if skills:
        lines.append(f"Skills: {', '.join(skills)}")

    lines.append("")
    lines.append(job.get("description", ""))

    return "\n".join(lines)
