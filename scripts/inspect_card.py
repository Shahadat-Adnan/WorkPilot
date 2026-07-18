"""
Quick selector diagnosis tool.

Run this after main.py to inspect what a site's selectors are
actually matching against the raw HTML it served. Doesn't touch the
network at all — it just reads the dump main.py already saved.

Usage:
    python scripts/inspect_card.py linkedin
    python scripts/inspect_card.py linkedin --page 2
    python scripts/inspect_card.py linkedin --field location
    python scripts/inspect_card.py linkedin --find-text "Data Analyst"
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from bs4 import BeautifulSoup

from src.config.sites import SITE_REGISTRY
from src.config.constants import RAW_DATA_DIR

MAX_OUTPUT_CHARS = 2500

# A real job-listing card repeats roughly once per job on the page.
# Anything outside this range is either a one-off wrapper or some
# generic utility div that happens to repeat for unrelated reasons.
CANDIDATE_MIN_COUNT = 3
CANDIDATE_MAX_COUNT = 60


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Inspect what a site's selectors match in its raw HTML dump.")
    parser.add_argument("site", choices=list(SITE_REGISTRY.keys()))
    parser.add_argument("--page", type=int, default=1)
    parser.add_argument("--detail", action="store_true", help="Inspect the detail page dump instead of the listing page")
    parser.add_argument("--field", default=None, help="Only show this one field's selector result (title, company, location, link, snippet, posted_at)")
    parser.add_argument("--find-text", default=None, help="Search the page for this text and print the chain of containers wrapping it")
    parser.add_argument("--count", type=int, default=3, help="How many matched cards to inspect, in case the first one is a sponsored/ad outlier")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    site_config = SITE_REGISTRY[args.site]

    if args.detail:
        dump_path = RAW_DATA_DIR / f"{args.site}_detail0.html"
    else:
        dump_path = RAW_DATA_DIR / f"{args.site}_page{args.page}.html"

    if not dump_path.exists():
        print(f"No dump at {dump_path}.")
        print("Run `python main.py` first (SAVE_RAW_HTML defaults to on), then re-run this.")
        return

    html = dump_path.read_text(encoding="utf-8")
    soup = BeautifulSoup(html, "lxml")

    _print_page_health(soup)

    if args.find_text:
        _ancestor_chain_for_text(soup, args.find_text)
        return

    selectors = site_config.selectors
    cards = soup.select(selectors.card)

    print(f"Card selector: {selectors.card!r} -> matched {len(cards)} elements\n")

    if not cards:
        print("The card selector itself is matching nothing. That's the first thing to fix,")
        print("everything downstream (title, company, location...) depends on this matching first.\n")
        _suggest_candidate_containers(soup)
        return

    first_card = cards[0]

    if args.field:
        _show_single_field(first_card, selectors, args.field)
        return

    cards_to_show = cards[: args.count]

    for index, card in enumerate(cards_to_show):
        print(f"=================== CARD {index + 1} of {len(cards)} matched ===================\n")

        for field_name in ("title", "company", "location", "link", "snippet", "posted_at"):
            _show_single_field(card, selectors, field_name)
        print()

        _strip_noise(card)
        print("--- prettified, style/script stripped (capped) ---\n")
        print(card.prettify()[:MAX_OUTPUT_CHARS])
        print()


def _strip_noise(card) -> None:
    for tag in card.find_all(["style", "script"]):
        tag.decompose()


def _print_page_health(soup: BeautifulSoup) -> None:
    visible_text = soup.get_text(" ", strip=True)

    print(f"Page health check: {len(visible_text)} characters of visible text on the page.")

    if len(visible_text) < 500:
        print("That's suspiciously small for a results page — this might be a loading shell")
        print("captured before the page finished rendering, not a selector mismatch.")

    print(f"First 300 characters of visible text:\n{visible_text[:300]}\n")


def _suggest_candidate_containers(soup: BeautifulSoup) -> None:
    counts: Counter = Counter()
    examples = {}

    for tag in soup.find_all(["div", "li", "article", "section"]):
        classes = tag.get("class")

        if not classes:
            continue

        key = (tag.name, tuple(classes))
        counts[key] += 1

        if key not in examples:
            examples[key] = tag

    candidates = [
        (key, count) for key, count in counts.items()
        if CANDIDATE_MIN_COUNT <= count <= CANDIDATE_MAX_COUNT
    ]
    candidates.sort(key=lambda item: item[1], reverse=True)

    if not candidates:
        print("No repeated element found in the typical job-count range either.")
        print("Try --find-text with a job title or company name you saw in the terminal output.")
        return

    print("Repeated elements that could be the real job card (sorted by how often they repeat):\n")

    for (tag_name, classes), count in candidates[:10]:
        selector = f"{tag_name}.{'.'.join(classes)}"
        snippet = examples[(tag_name, classes)].get_text(" ", strip=True)[:80]
        print(f"  {count:>3}x  {selector}")
        print(f"        text preview: {snippet!r}")


def _ancestor_chain_for_text(soup: BeautifulSoup, text_fragment: str) -> None:
    node = soup.find(string=lambda s: s and text_fragment.lower() in s.lower())

    if not node:
        print(f"No text containing {text_fragment!r} found anywhere on this page.")
        print("Either the page didn't load real results, or the text doesn't match exactly —")
        print("try a shorter fragment.")
        return

    print(f"Found matching text: {str(node).strip()[:100]!r}\n")
    print("Containers wrapping it, innermost first:\n")

    element = node.parent
    depth = 0

    while element is not None and depth < 8:
        classes = element.get("class")
        element_id = element.get("id")
        print(f"  <{element.name} class={classes} id={element_id}>")
        element = element.parent
        depth += 1


def _show_single_field(card, selectors, field_name: str) -> None:
    candidates = selectors.candidates(field_name)

    if not candidates:
        print(f"{field_name}: no selector configured for this site")
        return

    for selector in candidates:
        node = card.select_one(selector)

        if node:
            text = node.get_text(" ", strip=True)
            print(f"{field_name} (matched on {selector!r}): {text[:150]!r}")
            return

    print(f"{field_name}: NO MATCH on any of {candidates!r}")


if __name__ == "__main__":
    main()
