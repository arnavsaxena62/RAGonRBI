import json
import sqlite3 as sq
import statistics
import time

from bm25_retrieval import query as bm25_query
from crossencoding import VARIANTS, load, rerank
from embedded_retrieval import query as embedded_query
from hybrid_retrieval import rrf

DB = "./naiiveRAG/db.db"
CANDIDATES = [10, 20]
ROUNDS = 3


def norm(s):
    return " ".join(s.split())


def is_hit(chunk, q):
    return chunk["source"] == q["source"] and norm(q["answer"]) in norm(chunk["text"])


def first_rank(results, q):
    return next((i for i, r in enumerate(results, 1) if is_hit(r, q)), None)


def report(ranks, cutoffs):
    total = len(ranks)
    for n in cutoffs:
        count = sum(1 for r in ranks if r and r <= n)
        print(f"recall@{n}: {count}/{total} = {count / total:.3f}")
    print(f"MRR@5: {sum(1 / r for r in ranks if r and r <= 5) / total:.3f}")


with open("./testing/questions.jsonl", encoding="utf-8") as f:
    questions = [json.loads(line) for line in f]

rows = sq.connect(DB).execute("select source, text from vectors")
chunks = [{"source": s, "text": t} for s, t in rows]
usable = [q for q in questions if any(is_hit(c, q) for c in chunks)]
print(f"using {len(usable)} of {len(questions)} questions")

for name, search in {
    "embedded": embedded_query,
    "bm25": bm25_query,
    "hybrid": rrf,
}.items():
    print(f"\n{name}")
    start = time.perf_counter()
    ranks = [first_rank(search(q["question"], k=20), q) for q in usable]
    elapsed = time.perf_counter() - start
    report(ranks, [1, 5, 20])
    print(f"time per query: {elapsed / len(usable):.3f}s")

pools = [rrf(q["question"], k=20) for q in usable]

for variant in VARIANTS:
    rerank(usable[0]["question"], pools[0], variant)

for n in CANDIDATES:
    times = {v: [] for v in VARIANTS}
    ranks = {}
    for i in range(ROUNDS):
        for variant in VARIANTS:
            print(f"round {i + 1}/{ROUNDS}, {variant}, {n} candidates", flush=True)
            current = []
            for q, pool in zip(usable, pools):
                start = time.perf_counter()
                results = rerank(q["question"], pool[:n], variant)
                times[variant].append(time.perf_counter() - start)
                current.append(first_rank(results, q))
            ranks[variant] = current

    for variant in VARIANTS:
        print(f"\nrerank {variant}, {n} candidates")
        report(ranks[variant], [1, 5])
        p95 = statistics.quantiles(times[variant], n=20)[-1]
        print(
            f"rerank time: median {statistics.median(times[variant]):.3f}s, p95 {p95:.3f}s"
        )
