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
        raw = file.read_text(encoding="utf-8-sig")
        title = raw.strip().split("\n", 1)[0].strip()
        for i, piece in enumerate(chunker(raw)):
            to_embed = piece if i == 0 else f"{title}\n{piece}"
            yield {
                "id": f"{file.stem}_{i}",
                "source": file.name,
                "title": title,
                "text": piece,
                "to_embed": to_embed,
            }


conn = sq.connect("./naiiveRAG/db.db")
curr = conn.cursor()
curr.execute("""
            create table if not exists vectors(
            id text primary key,
            source text,
            title text,
            text text,
            status bool default false,
            embedding blob
        )
             """)

columns = [row[1] for row in curr.execute("pragma table_info(vectors)")]
if "title" not in columns:
    curr.execute("alter table vectors add column title text")
if "status" not in columns:
    curr.execute("alter table vectors add column status bool default false")

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
for chunk in chunk_dir(FILEPATH):
    print(chunk["id"])
    embeddings = model.encode(chunk["to_embed"])
    curr.execute(
        "insert or replace into vectors (id, source, title, text,status, embedding) values (?, ?, ?,?, ?, ?)",
        (
            chunk["id"],
            chunk["source"],
            chunk["title"],
            chunk["text"],
            False,
            embeddings.astype("float32").tobytes(),
        ),
    )

conn.commit()
conn.close()
