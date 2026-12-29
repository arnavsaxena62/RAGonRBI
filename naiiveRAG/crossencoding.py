from functools import lru_cache

from hybrid_retrieval import rrf
from sentence_transformers import CrossEncoder

VARIANTS = {
    "pytorch": None,
    "onnx": "onnx/model.onnx",
    "quantized": "onnx/model_quint8_avx2.onnx",
}


@lru_cache
def load(variant):
    if variant == "pytorch":
        return CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2", device="cpu")
    return CrossEncoder(
        "./models/reranker",
        device="cpu",
        backend="onnx",
        model_kwargs={"file_name": VARIANTS[variant]},
    )


def rerank(question, results, variant):
    scores = load(variant).predict(
        [(question, r["text"]) for r in results], show_progress_bar=False
    )
    scored = [{**r, "score": float(s)} for r, s in zip(results, scores)]
    return sorted(scored, key=lambda r: r["score"], reverse=True)


def query(question, k=5, candidates=20, variant="quantized"):
    return rerank(question, rrf(question, max(k, candidates)), variant)[:k]


if __name__ == "__main__":
    print(query(input()))
