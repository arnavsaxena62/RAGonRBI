import sqlite3 as sq
import numpy as np
from sentence_transformers import SentenceTransformer

conn = sq.connect("./naiiveRAG/db.db")
cur = conn.cursor()
cur.execute("select id, embedding from vectors")
sqlVectors = cur.fetchall()
ids = [x[0] for x in sqlVectors]
vectors = np.array([np.frombuffer(x[1], dtype=np.float32) for x in sqlVectors])

model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")

question = input()
embeddedq = model.encode(question)

scores = vectors @ embeddedq

for i in np.argsort(scores)[::-1][:5]:
    cur.execute("select source, text from vectors where id = ?", (ids[i],))
    source, text = cur.fetchone()
    print(scores[i], source, text, sep="\n", end="\n\n")