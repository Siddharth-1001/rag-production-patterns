"""Score retrieval: the right page is found and the expected answer is in its text."""
import json

from rag.pipeline import run

rows = [json.loads(line) for line in open("eval/questions.jsonl")]
ok = 0
for r in rows:
    out = run(r["question"])
    page = any(i.split("#")[0] == r["page"] for i in out["retrieved"])
    text = r["answer"] in out["prompt"]
    ok += page and text
    print(r["id"], "PASS" if page and text else "FAIL", r["question"])
print(f"score {ok}/{len(rows)}")
