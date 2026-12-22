"""Hybrid search: BM25 for exact words, character n-grams for typos and word forms."""

import math
from collections import Counter

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from .chunking import Chunk
from .text import tokens


class HybridIndex:
    def __init__(self, chunks: list[Chunk], k1: float = 1.5, b: float = 0.75):
        if not chunks:
            raise ValueError("cannot build an index without chunks")
        self.chunks = chunks
        self.k1, self.b = k1, b
        self.terms = [Counter(tokens(c.text)) for c in chunks]
        self.lengths = np.array([sum(t.values()) for t in self.terms], dtype=float)
        self.average = float(self.lengths.mean()) or 1.0
        documents = Counter(term for t in self.terms for term in t)
        total = len(chunks)
        self.idf = {t: math.log(1 + (total - n + 0.5) / (n + 0.5)) for t, n in documents.items()}
        self.unknown_idf = math.log(1 + (total + 0.5) / 0.5)
        self.vectorizer = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)
        self.matrix = self.vectorizer.fit_transform(c.text for c in chunks)

    def bm25(self, query: str) -> np.ndarray:
        scores = np.zeros(len(self.chunks))
        for term in set(tokens(query)):
            if term not in self.idf:
                continue
            for i, counts in enumerate(self.terms):
                if freq := counts.get(term, 0):
                    norm = self.k1 * (1 - self.b + self.b * self.lengths[i] / self.average)
                    scores[i] += self.idf[term] * freq * (self.k1 + 1) / (freq + norm)
        return scores

    def ngram(self, query: str) -> np.ndarray:
        return (self.matrix @ self.vectorizer.transform([query]).T).toarray().ravel()

    def search(self, query: str, limit: int = 12) -> list[int]:
        """Merge both rankings with reciprocal rank fusion and return chunk positions."""
        fused: Counter[int] = Counter()
        for scores in (self.bm25(query), self.ngram(query)):
            for rank, i in enumerate(np.argsort(-scores, kind="stable")[: limit * 2]):
                if scores[i] > 0:
                    fused[int(i)] += 1 / (60 + rank)
        return [i for i, _ in fused.most_common(limit)]
