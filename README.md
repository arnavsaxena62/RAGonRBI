# RBI Circulars RAG

A RAG system over Reserve Bank of India circulars, built from scratch. It compares keyword, vector and hybrid search, then answers from the retrieved text with source citations.

## Pipeline

1. **Ingestion:** circulars saved as one `.txt` file each.
2. **Chunking:** character-based, about 800 characters with overlap, breaking between words.
3. **Titles:** each circular's title is included with the chunk text when embedding.
4. **Embedding:** `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions), on CPU.
5. **Storage:** SQLite, with the chunk id, source file, title, text and embedding (float32 BLOB).

## Retrieval methods

| Method | How it works |
|---|---|
| Embedded | Dot product between question and chunk vectors |
| BM25 | SQLite FTS5 keyword search, question words joined with OR |
| Hybrid | Reciprocal rank fusion of the two |
| Reranked | Cross-encoder reorders the hybrid top 20 |

## Answer generation

An LLM answers using only the retrieved chunks and cites its sources. If the answer is not in them, it declines. Answer quality and refusals have not yet been measured on a test set.

## Evaluation

An LLM wrote 150 questions, each from a random chunk, with the sentence that answers it. MRR@5 and time are per-question averages.

### Latest: titles added to chunks

A hit is a chunk from the source file that contains the answer sentence.

| Method | recall@1 | recall@5 | recall@20 | MRR@5 | Time per query |
|---|---|---|---|---|---|
| Embedded | 0.447 (67) | 0.740 (111) | 0.893 (134) | 0.561 | 0.062 s |
| Hybrid | 0.533 (80) | 0.853 (128) | 0.960 (144) | 0.664 | 0.079 s |
| BM25 | 0.607 (91) | 0.860 (129) | 0.933 (140) | 0.714 | 0.008 s |
| Hybrid + cross-encoder | **0.693 (104)** | **0.920 (138)** | **0.960 (144)** | **0.784** | 0.921 s |

### Earlier: without titles

A hit was only the exact source chunk, so these are not directly comparable with the table above.

| Method | recall@1 | recall@5 | recall@20 |
|---|---|---|---|
| Embedded | 0.433 (65) | 0.707 (106) | 0.867 (130) |
| Hybrid | 0.487 (73) | 0.807 (121) | 0.947 (142) |
| BM25 | 0.513 (77) | 0.820 (123) | 0.927 (139) |
| Hybrid + cross-encoder | 0.600 (90) | 0.893 (134) | 0.947 (142) |

## Reranker benchmark

PyTorch, ONNX and int8 dynamically quantised ONNX (AVX2), all on CPU with the same hybrid candidates. Times cover reranking only, over 150 questions and 3 rounds, so they are not comparable with the full-query times above.

| Version | Candidates | recall@1 | recall@5 | MRR@5 | Median | p95 |
|---|---|---|---|---|---|---|
| PyTorch | 10 | 0.707 (106) | 0.887 (133) | 0.780 | **0.345 s** | 0.495 s |
| ONNX | 10 | 0.707 (106) | 0.887 (133) | 0.780 | 0.385 s | 0.618 s |
| ONNX int8 | 10 | 0.707 (106) | 0.880 (132) | 0.776 | 0.370 s | 0.588 s |
| PyTorch | 20 | 0.693 (104) | **0.920 (138)** | 0.784 | 0.798 s | 1.085 s |
| ONNX | 20 | 0.693 (104) | **0.920 (138)** | 0.784 | 0.967 s | 1.353 s |
| ONNX int8 | 20 | 0.707 (106) | 0.913 (137) | **0.787** | 0.887 s | 1.251 s |

- PyTorch was the fastest at both candidate counts. ONNX and int8 did not speed up reranking on this CPU.
- int8 was slightly faster than unquantised ONNX, with almost no change in accuracy.
- With PyTorch, 10 candidates instead of 20 cut median time by 57%, and recall@5 fell from 0.920 to 0.887.

## Findings

- The cross-encoder is the most accurate method but is over 10 times slower than hybrid alone.
- BM25 beats vector search and is the fastest method.
- Hybrid and BM25 are close at recall@5 (128 and 129).
- Scores rose after adding titles, but the scoring rule changed at the same time, so the effect of titles alone is not yet measured.

## Limitations

- Questions were generated from the chunks, so they may reuse their wording and favour BM25.
- Superseded circulars are not filtered.

## Next steps

- [ ] Rerun the old index with the new scoring to isolate the effect of titles
- [ ] Build a harder, handwritten test set
- [ ] Measure citation accuracy and refusals, including unanswerable questions
- [ ] Try `bge-small-en-v1.5`
- [x] Rerank fewer candidates and compare speed and accuracy

reference: https://arxiv.org/pdf/2312.10997v3