# Price book assistant

Answers sales questions from the plan pages in `docs/`. Marketing edits those
pages directly and a nightly job then runs the ingest.

- `python -m rag.ingest` updates `index.json`
- `python ask.py "question"` shows the prompt sent to the model
- `logs/answers.jsonl` holds recent answers with the sales team's verdict

Plan prices were last changed on 1 December.
