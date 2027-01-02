"""python ask.py "question" [--region XX] [--json]

Prints the exact prompt that would be sent to the model. No model is called.
"""
import argparse
import json

from rag.pipeline import run

p = argparse.ArgumentParser()
p.add_argument("question")
p.add_argument("--region")
p.add_argument("--json", action="store_true")
a = p.parse_args()
out = run(a.question, region=a.region)
print(json.dumps(out) if a.json else out["prompt"])
