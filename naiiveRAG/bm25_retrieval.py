import re
import sqlite3 as sq

conn = sq.connect("./naiiveRAG/db.db")
conn.execute("drop table if exists fts")
conn.execute(
    "create virtual table fts using fts5(id unindexed, source unindexed, text)"
)
conn.execute("insert into fts select id, source, text from vectors")
conn.commit()


def query(question, k=5):
    words = re.findall(r"\w+", question)
    if not words:
        return []
    match = " OR ".join(f'"{w}"' for w in words)
    rows = conn.execute(
        "select bm25(fts), id, source, text from fts where fts match ? order by bm25(fts) limit ?",
        (match, k),
    ).fetchall()
    return [{"score": -s, "id": i, "source": src, "text": t} for s, i, src, t in rows]


if __name__ == "__main__":
    print(query(input()))
