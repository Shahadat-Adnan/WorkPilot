"""
Salary/CTC extractor for Indian job descriptions.

Indian job boards use several formats for compensation:
  ₹10-15 LPA  |  10-15 Lakhs per annum  |  CTC: 12 LPA  |  8L - 12L PA

All patterns are tried in priority order — most specific first.
Returns the raw matched string so the LLM can display it as-is.
Returns None when no salary information is found (very common —
many Indian postings say "Not Disclosed" or omit it entirely).
"""

import re
from typing import Optional

# Ordered from most specific to most general to avoid partial matches.
_PATTERNS = [
    # ₹10 - ₹15 LPA  or  ₹10L - ₹15L per annum
    r'₹\s*[\d,.]+\s*(?:L|Lakhs?|Lacs?)?\s*[-–to]+\s*₹?\s*[\d,.]+\s*'
    r'(?:LPA|L\.P\.A\.?|Lakhs?\s*(?:per\s*annum)?|Lacs?\s*(?:per\s*annum)?|PA|P\.A\.?)?',

    # 10 - 15 LPA  /  8L - 12L per annum  /  10-15 Lakhs
    r'[\d,.]+\s*(?:L|Lakhs?|Lacs?)?\s*[-–to]+\s*[\d,.]+\s*'
    r'(?:LPA|L\.P\.A\.?|Lakhs?\s*(?:per\s*annum)?|Lacs?\s*(?:per\s*annum)?)',

    # CTC: 12 LPA  /  Salary: 8-15 LPA  /  Package: 10L
    r'(?:CTC|Salary|Compensation|Package|Stipend)[:\s]+[\d,.]+\s*'
    r'(?:[-–to]+\s*[\d,.]+\s*)?(?:LPA|L\.P\.A\.?|Lakhs?|Lacs?|PA|P\.A\.?)',

    # Up to 20 LPA  /  upto 15 Lakhs
    r'(?:up\s*to|upto)\s*[\d,.]+\s*(?:LPA|L\.P\.A\.?|Lakhs?|Lacs?)',

    # Not Disclosed / Competitive (store as-is so it surfaces in output)
    r'(?:salary\s*)?(?:not\s*disclosed|competitive\s*salary|as\s*per\s*industry)',
]

_COMPILED = [re.compile(p, re.IGNORECASE) for p in _PATTERNS]


def extract_salary(text: str) -> Optional[str]:
    """
    Scans job description text and returns the first salary/CTC match found.
    Returns None if no compensation information is detected.
    """
    if not text:
        return None

    for pattern in _COMPILED:
        match = pattern.search(text)
        if match:
            return match.group(0).strip()

    return None
