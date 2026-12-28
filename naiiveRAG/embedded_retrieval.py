import sqlite3 as sq

import numpy as np
from sentence_transformers import SentenceTransformer

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
conn = sq.connect("./naiiveRAG/db.db")
cur = conn.cursor()
cur.execute("select id, embedding from vectors")
sqlVectors = cur.fetchall()
ids = [x[0] for x in sqlVectors]
vectors = np.array([np.frombuffer(x[1], dtype=np.float32) for x in sqlVectors])


def query(question, k=5):
    embeddedq = model.encode(question)

    scores = vectors @ embeddedq
    output = []
    for i in np.argsort(scores)[::-1][:k]:
        cur.execute("select id, source, text from vectors where id = ?", (ids[i],))
        id, source, text = cur.fetchone()
        output.append({"score": scores[i], "id": id, "source": source, "text": text})
    return output
