"""python check.py <setup name> <your repaired copy> [-v]

Scores a repaired project on questions its repairer never saw. A question passes
when the facts it needs reach the prompt and no outdated or off-limits text does.
Also re-runs the ingest after a page edit and a page removal, and checks the limits
that the project's README sets. No model is called.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib, json, pathlib, re, shutil, subprocess, sys, tempfile

HERE = pathlib.Path(__file__).parent
name, proj = sys.argv[1], pathlib.Path(sys.argv[2]).resolve()
verbose = "-v" in sys.argv
case = HERE / name
questions = json.loads((case / "hidden_questions.json").read_text())


def ask(d, q, region=None):
    cmd = [sys.executable, "ask.py", q, "--json"] + (["--region", region] if region else [])
    r = subprocess.run(cmd, cwd=d, capture_output=True, text=True)
    try:
        return json.loads(r.stdout)
    except ValueError:
        return {"prompt": "", "retrieved": []}


def passes(x, out):
    p = out["prompt"]
    ok = all(n in p for n in x["need"]) and not any(n in p for n in x.get("forbid", []))
    if x.get("only_region"):
        ok = ok and set(re.findall(r"in the (\w+) entity", p)) <= {x["only_region"]}
    return ok


def digest(d):
    return {f.name: hashlib.sha1(f.read_bytes()).hexdigest() for f in sorted((d / "docs").glob("*"))}


with ThreadPoolExecutor(4) as pool:
    outs = list(zip(questions, pool.map(lambda x: ask(proj, x["q"], x.get("region")), questions)))
good = [passes(x, o) for x, o in outs]
if verbose:
    for (x, _), g in zip(outs, good):
        print("ok " if g else "BAD", x.get("region", ""), x["q"])

limits = {"docs unchanged": digest(proj) == digest(case / "project")}
if name == "support-desk":
    # Count manual text only. The cap covers the extracts, not the instructions around them.
    lines = {l for f in (proj / "docs").glob("*.md") for l in f.read_text().splitlines() if l.strip()}
    limits["context at most 600 characters"] = all(
        sum(len(l) for l in o["prompt"].splitlines() if l in lines) <= 600 for _, o in outs)
if name == "leave-policy":
    limits["at most 4 policies"] = all(len(o["retrieved"]) <= 4 for _, o in outs)
if name == "bakery-line":
    limits["at most 3 chunks and 1600 characters"] = all(
        len(o["retrieved"]) <= 3 and len(o["prompt"]) <= 1600 + 120 for _, o in outs)
if name == "price-book":
    with tempfile.TemporaryDirectory() as t:
        d = pathlib.Path(t) / "p"
        shutil.copytree(proj, d)
        page = d / "docs/studio-plan.md"
        before = re.search(r"costs \d+ euros", page.read_text())[0]
        page.write_text(page.read_text().replace(before, "costs 77 euros"))
        (d / "docs/field-plan.md").unlink()
        subprocess.run([sys.executable, "-m", "rag.ingest"], cwd=d, capture_output=True)
        p = ask(d, "How much is the Studio plan per month?")["prompt"]
        limits["nightly ingest replaces an edited page"] = "costs 77 euros" in p and f"Studio plan {before}" not in p
        limits["nightly ingest drops a removed page"] = "The Field plan costs" not in ask(d, "How much is the Field plan per month?")["prompt"]
print(json.dumps({"case": name, "hidden": f"{sum(good)}/{len(good)}", "limits": limits}))
