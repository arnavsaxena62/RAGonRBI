from pathlib import Path

FILEPATH = "ingestion/files"

def chunker(text, size=1200, overlap=200):
    text = " ".join(text.split())
    start = 0
    while start < len(text):
        end = start + size
        if end < len(text):
            cut = text.rfind(" ", start + overlap + 1, end)
            if cut != -1:
                end = cut
        yield text[start:end]
        if end >= len(text):
            break
        start = end - overlap
        space = text.find(" ", start, end)
        if space != -1:
            start = space + 1

def chunk_dir(path):
    for file in sorted(Path(path).glob("*.txt")):
        for i, piece in enumerate(chunker(file.read_text(encoding="utf-8"))):
            yield {"id": f"{file.stem}_{i}", "source": file.name, "text": piece}

for chunk in chunk_dir(FILEPATH):
    print(chunk)
    