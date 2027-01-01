"""Read each policy and its region tag, and write index.json."""
import json
import pathlib


def main():
    chunks = []
    for path in sorted(pathlib.Path("docs").glob("*.md")):
        _, front, body = path.read_text().split("---", 2)
        meta = dict(line.split(": ", 1) for line in front.strip().splitlines())
        chunks.append({"id": path.stem, "region": meta["region"], "text": body.strip()})
    pathlib.Path("index.json").write_text(json.dumps(chunks, indent=1))
    print(len(chunks), "policies")


if __name__ == "__main__":
    main()
