# Bakery line assistant

Answers questions from operators on the bread line, using the machine guides in `docs/`.

- `python -m rag.ingest` rebuilds `index.json`
- `python ask.py "question"` shows the prompt sent to the model
- `logs/answers.jsonl` holds recent answers with the shift lead's verdict

The tablets on the line are slow, so a prompt may hold at most 3 chunks
and 1600 characters in total.
