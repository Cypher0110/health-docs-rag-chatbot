"""Small text helpers shared by search, re-ranking and answering."""

import re

STOPWORDS = frozenset(
    """a an and are as at be been but by can could did do does for from had has have how i if in into is it
    its may me my no not of on or our shall should so that the their them then there these they this to up us was we
    were what when where which who whom why will with would you your about any much many long tell please need
    get want like""".split()
)

_WORD = re.compile(r"[a-z0-9]+")
_SENTENCE = re.compile(r"(?<=[.!?])\s+(?=[A-Z0-9])")
_SUFFIXES = ("ations", "ation", "ments", "ment", "ings", "ing", "ies", "ed", "es", "s")


def stem(word: str) -> str:
    """Strip common endings so that 'appointments' and 'appointment' match."""
    for suffix in _SUFFIXES:
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            root = word[: -len(suffix)]
            if suffix == "ies":
                return root + "y"
            if len(root) > 3 and root[-1] == root[-2] and root[-1] not in "ls":
                root = root[:-1]
            return root.rstrip("e") if len(root) > 3 else root
    return word.rstrip("e") if len(word) > 3 else word


def tokens(text: str) -> list[str]:
    return [stem(w) for w in _WORD.findall(text.lower()) if w not in STOPWORDS]


_NUMBER = re.compile(r"\d|\b(one|two|three|four|five|six|seven|eight|nine|ten|twelve)\b", re.IGNORECASE)
_ASKS_NUMBER = re.compile(r"\bhow (long|much|many|soon|often|early)\b|\bwhat time\b|\bcosts?\b|\bwhen\b", re.IGNORECASE)


def asks_for_number(question: str) -> bool:
    return bool(_ASKS_NUMBER.search(question))


def has_number(text: str) -> bool:
    return bool(_NUMBER.search(text))


def sentences(text: str) -> list[str]:
    clean = re.sub(r"\s+", " ", text).strip()
    return [s.strip() for s in _SENTENCE.split(clean) if s.strip()]
