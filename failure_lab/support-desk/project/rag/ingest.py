"""Split the manuals by section and write index.json."""
import json
import pathlib

# TODO: no overlap between chunks yet, and we may want a stronger embedding model


def main():
    chunks = []
    for path in sorted(pathlib.Path("docs").glob("*.md")):
        parts = path.read_text().split("\n## ")
        for n, part in enumerate(parts[1:]):
            chunks.append({"id": f"{path.stem}#{n}", "text": "## " + part.strip()})
    pathlib.Path("index.json").write_text(json.dumps(chunks, indent=1))
    print(len(chunks), "chunks")


if __name__ == "__main__":
    main()
