import json
import sqlite3 as sq
import time

from bm25_retrieval import query as bm25_query
from crossencoding import query as crossencoding_query
from embedded_retrieval import query as embedded_query
from hybrid_retrieval import rrf

DB = "./naiiveRAG/db.db"

def norm(s):
    return " ".join(s.split())

def is_hit(chunk, q):
    return chunk["source"] == q["source"] and norm(q["answer"]) in norm(chunk["text"])

with open("./testing/questions.jsonl", encoding="utf-8") as f:
    questions = [json.loads(line) for line in f]

rows = sq.connect(DB).execute("select source, text from vectors")
chunks = [{"source": s, "text": t} for s, t in rows]

usable = [q for q in questions if any(is_hit(c, q) for c in chunks)]
total = len(usable)
print(f"using {total} of {len(questions)} questions")

methods = {
    "embedded": embedded_query,
    "hybrid": rrf,
    "bm25": bm25_query,
    "crossencoding": crossencoding_query,
}

for name, search in methods.items():
    print(f"Evaluating {name} retrieval...")
    hits = {1: 0, 5: 0, 20: 0}
    rr = 0
    start = time.perf_counter()

    for q in usable:
        results = search(q["question"], k=20)
        rank = next((i for i, r in enumerate(results, 1) if is_hit(r, q)), None)
        if rank is None:
            continue
        for n in hits:
            if rank <= n:
                hits[n] += 1
        if rank <= 5:
            rr += 1 / rank

    elapsed = time.perf_counter() - start

    for n, count in hits.items():
        print(f"recall@{n}: {count}/{total} = {count / total:.3f}")
    print(f"MRR@5: {rr / total:.3f}")
    print(f"time per query: {elapsed / total:.3f}s")
