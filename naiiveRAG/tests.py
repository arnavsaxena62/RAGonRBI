import json

from bm25_retrieval import query as bm25_query
from crossencoding import query as crossencoding_query
from embedded_retrieval import query as embedded_query
from hybrid_retrieval import rrf

with open("./testing/questions.jsonl", encoding="utf-8") as f:
    questions = [json.loads(line) for line in f]

methods = {
    "embedded": embedded_query,
    "hybrid": rrf,
    "bm25": bm25_query,
    "crossencoding": crossencoding_query,
} 
total = len(questions)

for name, search in methods.items():
    print(f"Evaluating {name} retrieval...")
    hits = {1: 0, 5: 0, 20: 0}

    for q in questions:
        ids = [r["id"] for r in search(q["question"], k=20)]
        for n in hits:
            if q["chunk_id"] in ids[:n]:
                hits[n] += 1

    for n, count in hits.items():
        print(f"recall@{n}: {count}/{total} = {count / total:.3f}")
