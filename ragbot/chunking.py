"""Split pages into overlapping chunks without cutting sentences in half."""

from dataclasses import dataclass

from .ingest import Page
from .text import sentences


@dataclass(frozen=True)
class Chunk:
    id: int
    source: str
    page: int
    text: str


def chunk_pages(pages: list[Page], max_words: int = 90, overlap_sentences: int = 1) -> list[Chunk]:
    """Pack whole sentences up to max_words and repeat the last ones in the next chunk.

    Chunks never cross a page, so every answer can cite an exact page number.
    """
    if max_words < 1 or overlap_sentences < 0:
        raise ValueError("max_words must be positive and overlap_sentences cannot be negative")

    chunks: list[Chunk] = []
    for page in pages:
        current: list[str] = []
        fresh = 0  # sentences in `current` that no earlier chunk holds
        for sentence in sentences(page.text):
            size = sum(len(s.split()) for s in current) + len(sentence.split())
            if fresh and size > max_words:
                chunks.append(Chunk(len(chunks), page.source, page.number, " ".join(current)))
                current = current[-overlap_sentences:] if overlap_sentences else []
                fresh = 0
            current.append(sentence)
            fresh += 1
        if fresh:
            chunks.append(Chunk(len(chunks), page.source, page.number, " ".join(current)))
    return chunks
