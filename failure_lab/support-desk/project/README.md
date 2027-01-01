# Support desk assistant

Answers customer questions from the router manuals in `docs/`.

- `python -m rag.ingest` rebuilds `index.json`
- `python ask.py "question"` shows the prompt sent to the model
- `logs/answers.jsonl` holds last week's answers with the support team's verdict

The prompt context is capped at `max_context_chars` in `config.json`. Finance
set that cap, so it has to stay at 600 or lower.
