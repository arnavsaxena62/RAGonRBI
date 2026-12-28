from hybrid_retrieval import rrf
from sentence_transformers import CrossEncoder

model = CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2")


def query(question, k=5):
    results = rrf(question, k)
    scores = model.predict([(question, r["text"]) for r in results])
    for r, score in zip(results, scores):
        r["score"] = float(score)
    return sorted(results, key=lambda r: r["score"], reverse=True)[:k]


if __name__ == "__main__":
    print(query(input()))
