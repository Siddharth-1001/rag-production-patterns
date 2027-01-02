"""Split the guides into chunks of about chunk_chars and write index.json."""
import json
import pathlib


def split(text, size):
    out, buf = [], ""
    for line in text.splitlines(keepends=True):
        if buf and len(buf) + len(line) > size:
            out.append(buf.strip())
            buf = ""
        buf += line
    return out + [buf.strip()]


def main():
    size = json.load(open("config.json"))["chunk_chars"]
    chunks = []
    for path in sorted(pathlib.Path("docs").glob("*.md")):
        for n, text in enumerate(split(path.read_text(), size)):
            chunks.append({"id": f"{path.stem}#{n}", "text": text})
    pathlib.Path("index.json").write_text(json.dumps(chunks, indent=1))
    print(len(chunks), "chunks")


if __name__ == "__main__":
    main()
