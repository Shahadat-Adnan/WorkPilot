def deduplicate_jobs(jobs: list[dict]) -> list[dict]:
    """
    Drops jobs that share the same URL, keeping the first occurrence.

    URL is the only field guaranteed unique per posting, title+company
    can legitimately repeat (a company running the same opening across
    two cities is two different jobs, not a duplicate). This only
    catches exact repeats within the jobs passed in, it has no idea
    about what got persisted on a previous run, that's intentional,
    every run replaces the last one rather than merging with it.

    Expects already-validated job dicts, so "url" should always be
    present, the empty-string guard is just defensive.
    """

    seen_urls: set[str] = set()
    deduplicated: list[dict] = []

    for job in jobs:
        url = str(job.get("url", "")).strip().lower()

        if not url or url in seen_urls:
            continue

        seen_urls.add(url)
        deduplicated.append(job)

    return deduplicated
