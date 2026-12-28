import json
from embedded_retrieval import query as embedded_query
from bm25 import query as bm25_query

with open("./testing/questions.jsonl", encoding="utf-8") as f:
    questions = [json.loads(line) for line in f]

hits = 0
for q in questions:
    results = bm25_query(q["question"])[:5]
    if any(r["id"] == q["chunk_id"] for r in results):
        print("PASS", q["chunk_id"])
        hits += 1
    else:
        print("MISS", q["chunk_id"], q["question"])

print(f"recall@5: {hits}/{len(questions)} = {hits / len(questions):.3f}")