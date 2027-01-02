# Clinic FAQ assistant

Answers patient questions from the pages in `docs/`.

- `python -m rag.ingest` rebuilds `index.json`
- `python ask.py "question"` shows the prompt sent to the model
- `python evaluate.py` scores retrieval against `eval/questions.jsonl`

The question set was written in early 2026. The pages were revised for 2027 and
the front desk confirms that the pages are right.
