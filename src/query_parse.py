"""Extract date constraints from a free-text query.

Embeddings can't enforce structured constraints like "in 2024" - the
chunk text never contains a publication date, so a year mentioned in
the query has almost no effect on similarity ranking. This module
detects common temporal phrasing, converts it into an explicit
year_from/year_to range, and strips the matched phrase out of the
text that actually gets embedded (so "2024" doesn't sit in the query
as noise that dilutes the semantic signal either).

Supported phrasing (case-insensitive):
    "in 2024" / "during 2024" / "filed in 2024" / "registered in 2024" /
    "published in 2024"        -> year_from=2024, year_to=2024
    "since 2024" / "after 2024" -> year_from=2024, year_to=None
    "before 2024"                -> year_from=None, year_to=2023
    "from 2024 to 2025"           -> year_from=2024, year_to=2025
"""

import re

YEAR = r"(20\d{2})"

_RANGE_RE = re.compile(rf"\bfrom\s+{YEAR}\s+to\s+{YEAR}\b", re.IGNORECASE)
_SINCE_RE = re.compile(rf"\b(?:since|after)\s+{YEAR}\b", re.IGNORECASE)
_BEFORE_RE = re.compile(rf"\bbefore\s+{YEAR}\b", re.IGNORECASE)
_EXACT_RE = re.compile(
    rf"\b(?:in|during|filed in|registered in|published in)\s+{YEAR}\b", re.IGNORECASE
)


def extract_temporal_filter(query):
    """Return (cleaned_query, year_from, year_to).

    Only the first matching pattern is applied - patterns are checked
    from most to least specific so "from 2024 to 2025" isn't partially
    consumed by the plainer "in/during" pattern, etc.
    """
    for pattern, to_range in (
        (_RANGE_RE, lambda m: (int(m.group(1)), int(m.group(2)))),
        (_SINCE_RE, lambda m: (int(m.group(1)), None)),
        (_BEFORE_RE, lambda m: (None, int(m.group(1)) - 1)),
        (_EXACT_RE, lambda m: (int(m.group(1)), int(m.group(1)))),
    ):
        match = pattern.search(query)
        if match:
            year_from, year_to = to_range(match)
            cleaned = (query[:match.start()] + " " + query[match.end():]).strip()
            cleaned = re.sub(r"\s+", " ", cleaned)
            return cleaned, year_from, year_to

    return query, None, None


if __name__ == "__main__":
    import sys

    query = " ".join(sys.argv[1:])
    print(extract_temporal_filter(query))
