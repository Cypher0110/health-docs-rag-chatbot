"""The full pipeline: read, chunk, search, re-rank, answer."""

from .answer import EMERGENCY, NOT_FOUND, Answer, extractive, generate, is_urgent, llm_enabled
from .chunking import chunk_pages
from .ingest import Page, read_document
from .rerank import Reranker
from .search import HybridIndex


class RagBot:
    def __init__(self, min_confidence: float = 0.45):
        self.min_confidence = min_confidence
        self.pages: dict[str, list[Page]] = {}
        self.index: HybridIndex | None = None
        self.reranker: Reranker | None = None

    def add(self, name: str, data: bytes) -> int:
        """Add or replace a document and return its number of pages with text."""
        self.pages[name] = read_document(name, data)
        self._rebuild()
        return len(self.pages[name])

    def remove(self, name: str) -> None:
        del self.pages[name]
        self._rebuild()

    def _rebuild(self) -> None:
        chunks = chunk_pages([page for pages in self.pages.values() for page in pages])
        self.index = HybridIndex(chunks) if chunks else None
        self.reranker = Reranker(self.index) if self.index else None

    def ask(self, question: str) -> Answer:
        if is_urgent(question):
            return Answer(EMERGENCY, False, mode="safety")
        if self.index is None or self.reranker is None:
            return Answer("Please upload a document first.", False)

        ranked = self.reranker.rerank(question, self.index.search(question))
        if not ranked or ranked[0][1] < self.min_confidence:
            return Answer(NOT_FOUND, False, round(ranked[0][1], 3) if ranked else 0.0)

        passages = [(self.index.chunks[i], score) for i, score in ranked]
        if llm_enabled() and (answer := generate(question, passages)):
            return answer
        return extractive(question, passages, self.reranker)
