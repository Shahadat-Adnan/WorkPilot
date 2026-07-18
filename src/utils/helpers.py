#Purpose Text cleaning,String normalization,Common helper functions

import re


def clean_text(text: str) -> str:
    """
    Remove unnecessary whitespace.
    """

    if not text:
        return ""

    text = re.sub(r"\s+"," ",text)

    return text.strip()


def normalize_skill(skill: str) -> str:
    """
    Normalize skill names.
    """

    return clean_text(skill).title()