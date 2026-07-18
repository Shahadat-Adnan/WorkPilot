"""
When the configured `card` selector matches zero elements, this finds
where some known text (a job title, a company name, the search city)
actually sits in the raw HTML, and prints its parent chain so we can
spot the real repeating container class.

Usage:
    python scripts/find_element.py linkedin "Data Analyst"
    python scripts/find_element.py linkedin "Kolkata" --page 1
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bs4 import BeautifulSoup

from src.config.constants import RAW_DATA_DIR


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Locate known text inside a raw HTML dump and show its ancestor chain.")
    parser.add_argument("site")
    parser.add_argument("search_text", help="Some text you expect to be on the page, e.g. a job title or the city you searched")
    parser.add_argument("--page", type=int, default=1)
    parser.add_argument("--max-matches", type=int, default=3)
    return parser.parse_args()


def describe_ancestors(node, levels: int = 5) -> str:
    chain = []
    current = node

    for _ in range(levels):
        if current is None or getattr(current, "name", None) is None:
            break

        classes = current.get("class", [])
        chain.append(f"<{current.name} class={classes!r}>")
        current = current.parent

    return " -> ".join(chain)


def main() -> None:
    args = parse_args()
    dump_path = RAW_DATA_DIR / f"{args.site}_page{args.page}.html"

    if not dump_path.exists():
        print(f"No dump at {dump_path}. Run main.py first.")
        return

    html = dump_path.read_text(encoding="utf-8")
    print(f"Raw HTML length: {len(html)} characters")

    soup = BeautifulSoup(html, "lxml")

    page_title = soup.title.string.strip() if soup.title and soup.title.string else "(no <title> found)"
    print(f"Page <title>: {page_title!r}\n")

    matches = [
        node for node in soup.find_all(string=lambda s: s and args.search_text.lower() in s.lower())
    ]

    print(f"Found {len(matches)} text node(s) containing {args.search_text!r}\n")

    if not matches:
        print("Zero matches for this text at all. Either the page didn't actually load real")
        print("results (check the <title> above, and whether the raw file even looks like a")
        print("results page if you open it), or try a different, more generic search_text.")
        return

    for index, text_node in enumerate(matches[: args.max_matches]):
        print(f"--- match {index + 1} ---")
        print(f"text: {text_node.strip()[:120]!r}")
        print("ancestor chain (innermost -> outward):")
        print(describe_ancestors(text_node.parent))
        print()


if __name__ == "__main__":
    main()
