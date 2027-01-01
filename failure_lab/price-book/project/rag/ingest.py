"""Nightly ingest. Only new text is embedded, which keeps the embedding bill small."""
import hashlib
import json
import pathlib


def chunks_of(path):
    for part in path.read_text().split("\n## ")[1:]:
        text = "## " + part.strip()
        digest = hashlib.sha1(text.encode()).hexdigest()[:12]
        yield {"id": f"{path.stem}:{digest}", "source": path.name, "text": text}


def main():
    store = pathlib.Path("index.json")
    index = {c["id"]: c for c in json.loads(store.read_text())} if store.exists() else {}
    added = 0
    for path in sorted(pathlib.Path("docs").glob("*.md")):
        for c in chunks_of(path):
            if c["id"] not in index:
                index[c["id"]] = c
                added += 1
    store.write_text(json.dumps(list(index.values()), indent=1))
    print(added, "new chunks embedded")


if __name__ == "__main__":
    main()
