from bm25_retrieval import query as bm25_query
from embedded_retrieval import query as embedded_query


def rrf(question, k=20, rrf_k=60):
    embedded_results = embedded_query(question, k=k)
    bm25_results = bm25_query(question, k=k)

    scores = {}
    for i, query in enumerate([embedded_results, bm25_results]):
        for j, result in enumerate(query):
            score = 1 / (rrf_k + j)
            if result["id"] not in scores:
                scores[result["id"]] = {
                    "score": 0,
                    "source": result["source"],
                    "text": result["text"],
                }
            scores[result["id"]]["score"] += score
    sorted_results = sorted(scores.items(), key=lambda x: x[1]["score"], reverse=True)
    return [
        {
            "id": r[0],
            "score": r[1]["score"],
            "source": r[1]["source"],
            "text": r[1]["text"],
        }
        for r in sorted_results[:k]
    ]
