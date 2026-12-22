# Healthcare RAG chatbot

Upload clinic PDFs, ask a question, and get an answer with the page it came from. If the documents don't contain the answer, it says so.

It runs without an API key: answers are quoted from your documents. Add a key for any OpenAI-compatible model to get answers written in natural language.

## Run it

```bash
pip install -r requirements.txt
uvicorn ragbot.app:app
```

Open http://127.0.0.1:8000 and click **Load sample clinic PDFs**. The samples describe a fictional clinic.

To use a language model:

```bash
export OPENAI_API_KEY=your-key
export RAGBOT_MODEL=your-model-name
export OPENAI_BASE_URL=https://api.openai.com/v1   # optional, for other providers
```

With a model turned on, your question and the matching passages are sent to that provider. Don't do this with patient data unless your agreement with the provider allows it.

## How it works

1. **Chunking.** Pages are split into chunks of about 90 words. Sentences are never cut, neighbouring chunks share a sentence, and a chunk never crosses a page, so page references are exact.
2. **Hybrid search.** BM25 finds exact words. Character n-grams catch typos and word forms. The two rankings are merged with reciprocal rank fusion.
3. **Re-ranking.** Results are scored by how much of the question they cover, giving rare words more weight, and how close together the matching words are.
4. **Refusal.** If the best score is too low, the bot says it couldn't find the answer.
5. **Answer.** Without a model, it quotes the best sentence and the one after it. With a model, the reply is only shown if it cites a real source. Otherwise the bot falls back to quoting.

Questions that mention emergencies, such as chest pain, get a message to call emergency services and never reach the search step.

## Results

`python -m eval.run` tests the bot on 38 questions about the sample PDFs. The held-out questions were written after the search and answer code was finished, and nothing was tuned against them.

| | Development set | Held-out set |
|---|---|---|
| Right page ranked first | 20 of 20 | 12 of 13 |
| Answer contains the right fact | 18 of 20 | 11 of 13 |
| Unknown questions refused | 5 of 5 | 5 of 5 |

This is a small test on short, clean documents. On this set, re-ranking doesn't improve on hybrid search, which put the right page first for all 13 held-out questions. Its main job here is the score used to refuse weak matches.

## Limits

- It matches words, not meaning. "Can my 14 year old come without a parent?" fails because the document says "patients under 16". An embedding model would help here.
- Scanned PDFs need OCR first.
- Documents are kept in memory and are lost when the app restarts.
- There is no login. Add one before putting it on a public server.
- It is a demo, not a medical device, and gives no medical advice.

## Tests

```bash
pip install -r requirements-dev.txt
pytest
```

MIT licence.
