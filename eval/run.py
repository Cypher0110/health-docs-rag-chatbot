"""Measure retrieval, answers and refusals on the sample documents. Run: python -m eval.run"""

import json
from pathlib import Path

from ragbot.bot import RagBot

HERE = Path(__file__).parent


def evaluate(questions_file: str = "questions.jsonl") -> dict:
    bot = RagBot()
    for path in sorted((HERE.parent / "sample_docs").glob("*.pdf")):
        bot.add(path.name, path.read_bytes())
    assert bot.index and bot.reranker

    questions = [json.loads(line) for line in (HERE / questions_file).read_text().splitlines()]
    known = [q for q in questions if q["source"]]
    unknown = [q for q in questions if not q["source"]]
    first = {"BM25 only": 0, "Hybrid search": 0, "Hybrid search + re-ranking": 0}
    correct, misses = 0, []

    def right_page(position: int, q: dict) -> bool:
        chunk = bot.index.chunks[position]
        return (chunk.source, chunk.page) == (q["source"], q["page"])

    for q in known:
        fused = bot.index.search(q["q"])
        first["BM25 only"] += right_page(int(bot.index.bm25(q["q"]).argmax()), q)
        first["Hybrid search"] += right_page(fused[0], q)
        first["Hybrid search + re-ranking"] += right_page(bot.reranker.rerank(q["q"], fused)[0][0], q)
        answer = bot.ask(q["q"])
        if answer.found and q["must"] in answer.text:
            correct += 1
        else:
            misses.append((q["q"], answer.text))
    refused = sum(not bot.ask(q["q"]).found for q in unknown)
    return {
        "first": first,
        "correct": correct,
        "known": len(known),
        "refused": refused,
        "unknown": len(unknown),
        "misses": misses,
    }


def report(title: str, r: dict) -> None:
    print(title)
    for name, hits in r["first"].items():
        print(f"  {name:<28} right page first: {hits}/{r['known']}")
    print(f"  {'Answers with the right fact':<28} {r['correct']}/{r['known']}")
    print(f"  {'Refused unknown questions':<28} {r['refused']}/{r['unknown']}")
    for question, text in r["misses"]:
        print(f"  MISS  {question}\n        {text}")


if __name__ == "__main__":
    report("Development questions", evaluate())
    report("Held-out questions (never used for tuning)", evaluate("holdout.jsonl"))
