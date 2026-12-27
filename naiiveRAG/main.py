import sqlite3 as sq
from pathlib import Path

from sentence_transformers import SentenceTransformer

FILEPATH = "ingestion/files"


def chunker(text, size=800, overlap=200):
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


conn = sq.connect("./naiiveRAG/db.db")
curr = conn.cursor()
curr.execute("""
            create table if not exists vectors(
            id text primary key,
            source text,
            text text,
            embedding blob
        )
             """)

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
for chunk in chunk_dir(FILEPATH):
    print(chunk["id"])
    embeddings = model.encode(chunk["text"])
    curr.execute(
        "insert or replace into vectors values (?, ?, ?, ?)",
        (chunk["id"], chunk["source"], chunk["text"], embeddings.astype("float32").tobytes()),
    )

conn.commit()
