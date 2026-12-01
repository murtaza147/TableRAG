"""Answer normalization and scoring.

An answer is correct when its canonical form equals the gold answer's canonical form:

* number    parse one number from the text ("500", "500 passengers", "72.7%", "1,309"), then round
            both sides to the number of decimals the question asks for (4 when it names none)
* boolean   the first word must be yes or no (case-insensitive)
* category  lowercase, collapse whitespace, drop matching outer quotes and a trailing period
* list      split on commas / semicolons / "and", canonicalize each item, compare as sets

Answers that cannot be parsed (canonical form None) are wrong.
"""

import re
from collections import Counter

DEFAULT_DECIMALS = 4

_NUMBER = re.compile(r"[-+]?(?:\d+\.?\d*|\.\d+)(?:[eE][-+]?\d+)?")
_THOUSANDS = re.compile(r"(?<=\d),(?=\d{3}(?!\d))")


def _text(value) -> str:
    return " ".join(str(value).split())


def canonical_number(value, decimals: int | None):
    d = DEFAULT_DECIMALS if decimals is None else decimals
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        number = float(value)
    else:
        found = _NUMBER.findall(_THOUSANDS.sub("", _text(value)))
        if len(found) != 1:  # none, or several numbers: not a single numeric answer
            return None
        number = float(found[0])
    return f"{round(number, d):.{d}f}"


def canonical_boolean(value):
    match = re.match(r"\W*(yes|no)\b", _text(value).lower())
    return match.group(1) if match else None


def canonical_category(value):
    text = _text(value).casefold()
    if len(text) >= 2 and text[0] == text[-1] and text[0] in "\"'`":
        text = text[1:-1].strip()
    text = text.rstrip(".").strip()
    return text or None


def canonical_list(value):
    items = value if isinstance(value, list) else re.split(r",|;|\band\b", _text(value))
    cleaned = {canonical_category(i) for i in items}
    cleaned.discard(None)
    return tuple(sorted(cleaned)) or None


def canonical(value, answer_type: str, decimals: int | None = None):
    """Hashable canonical form of an answer, or None when it cannot be parsed."""
    if value is None:
        return None
    if answer_type == "number":
        return canonical_number(value, decimals)
    if answer_type == "boolean":
        return canonical_boolean(value)
    if answer_type == "list":
        return canonical_list(value)
    return canonical_category(value)


def is_correct(predicted, gold, answer_type: str, decimals: int | None = None) -> bool:
    pred = canonical(predicted, answer_type, decimals)
    return pred is not None and pred == canonical(gold, answer_type, decimals)


def majority_vote(predictions: list, answer_type: str, decimals: int | None = None):
    """Most common canonical answer over runs, ignoring failed runs. Ties go to the earliest run."""
    votes = [c for c in (canonical(p, answer_type, decimals) for p in predictions) if c is not None]
    return Counter(votes).most_common(1)[0][0] if votes else None
