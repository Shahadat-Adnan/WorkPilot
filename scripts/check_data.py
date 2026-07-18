"""
Quick sanity check on whatever's currently in data/current/jobs.json.

Usage:
    python scripts/check_data.py
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config.constants import CURRENT_DATA_DIR

jobs_path = CURRENT_DATA_DIR / "jobs.json"
text_path = CURRENT_DATA_DIR / "scraped_jobs.txt"


def main() -> None:
    if not jobs_path.exists():
        print(f"No jobs.json found at {jobs_path}")
        return

    jobs = json.loads(jobs_path.read_text(encoding="utf-8"))

    if not jobs:
        print("jobs.json is empty — run main.py first.")
        return

    print(f"Total jobs stored : {len(jobs)}")
    print(f"Text file size    : {text_path.stat().st_size / 1024:.1f} KB\n")

    missing_location = [j for j in jobs if not j.get("location")]
    fallback_desc    = [j for j in jobs if "Full details available" in j.get("description", "")]
    avg_desc_len     = sum(len(j.get("description", "")) for j in jobs) // len(jobs)

    print(f"No location       : {len(missing_location)}/{len(jobs)}")
    print(f"Fallback desc     : {len(fallback_desc)}/{len(jobs)}  (means detail page fetch missed)")
    print(f"Avg desc length   : {avg_desc_len} chars\n")

    print("--- First 5 jobs ---")
    for job in jobs[:5]:
        desc_preview = job.get("description", "")[:100].replace("\n", " ")
        print(f"\n  Title    : {job['title']}")
        print(f"  Company  : {job['company']}")
        print(f"  Location : {job.get('location', 'N/A')}")
        print(f"  Source   : {job.get('source')}")
        print(f"  Desc     : {desc_preview}...")


if __name__ == "__main__":
    main()
