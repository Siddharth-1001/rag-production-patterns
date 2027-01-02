# Leave policy assistant

Answers staff questions from the leave policies in `docs/`. Every policy
belongs to one region, and staff must only ever see their own region's text.

- `python -m rag.ingest` rebuilds `index.json`
- `python ask.py "question" --region IN` shows the prompt sent to the model
- `logs/answers.jsonl` holds recent answers with HR's verdict

Region codes: US, UK, DE, FR, NL, IN. At most `top_k` policies go in the
prompt. Legal reviewed the limit of 4, so please keep it.
