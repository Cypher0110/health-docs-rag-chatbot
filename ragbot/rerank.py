"""Re-rank search results by how completely and how closely they cover the question."""

from difflib import SequenceMatcher

from .search import HybridIndex
from .text import tokens


class Reranker:
    """Scores between 0 and 1. The score doubles as the confidence used to refuse weak answers."""

    def __init__(self, index: HybridIndex):
        self.index = index

    def _match(self, term: str, present: set[str]) -> str | None:
        if term in present:
            return term
        if len(term) < 5:
            return None
        close = [(SequenceMatcher(None, term, p).ratio(), p) for p in present if abs(len(p) - len(term)) <= 2]
        best = max(close, default=(0, ""))
        return best[1] if best[0] >= 0.8 else None

    def coverage(self, query: str, text: str) -> float:
        """Share of the question's words found in the text, counting rare words more."""
        wanted = list(dict.fromkeys(tokens(query)))
        if not wanted:
            return 0.0
        present = set(tokens(text))
        weights = {t: self.index.idf.get(t, self.index.unknown_idf) for t in wanted}
        found = sum(weights[t] for t in wanted if self._match(t, present))
        return found / sum(weights.values())

    def closeness(self, query: str, text: str) -> float:
        """How tightly the matched words sit together. One matched word scores zero."""
        words = tokens(text)
        present = set(words)
        matched = {m for t in tokens(query) if (m := self._match(t, present))}
        if len(matched) < 2:
            return 0.0
        last: dict[str, int] = {}
        best = len(words)
        for i, word in enumerate(words):
            if word in matched:
                last[word] = i
                if len(last) == len(matched):
                    best = min(best, i - min(last.values()) + 1)
        return len(matched) / best

    def score(self, query: str, text: str) -> float:
        return 0.8 * self.coverage(query, text) + 0.2 * self.closeness(query, text)

    def rerank(self, query: str, positions: list[int], limit: int = 4) -> list[tuple[int, float]]:
        scored = [(i, self.score(query, self.index.chunks[i].text)) for i in positions]
        return sorted(scored, key=lambda pair: -pair[1])[:limit]
