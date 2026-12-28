# RBI Circulars Retrieval

Retrieval over Reserve Bank of India circulars, built from scratch as the base of a RAG system. It compares keyword, vector and hybrid search. Answer generation is not built yet.

## Pipeline

1. **Ingestion:** circulars saved as one `.txt` file each.
2. **Chunking:** character-based, about 800 characters with overlap, breaking between words.
3. **Embedding:** `sentence-transformers/all-MiniLM-L6-v2` (384 dimensions), on CPU.
4. **Storage:** SQLite, with the chunk id, source file, text and embedding (float32 BLOB).

## Retrieval methods

| Method | How it works |
|---|---|
| Embedded | Dot product between question and chunk vectors |
| BM25 | SQLite FTS5 keyword search, question words joined with OR |
| Hybrid | Reciprocal rank fusion of the two |
| Reranked | Cross-encoder reorders the hybrid top 20 |

## Evaluation

An LLM wrote one question from each of a random sample of chunks, with the sentence that answers it. A hit means the source chunk appears in the top k results.

### Results (150 generated questions)

| Method | recall@1 | recall@5 | recall@20 |
|---|---|---|---|
| Embedded | 0.433 (65) | 0.707 (106) | 0.867 (130) |
| Hybrid | 0.487 (73) | 0.807 (121) | 0.947 (142) |
| BM25 | 0.513 (77) | 0.820 (123) | 0.927 (139) |
| Hybrid + cross-encoder | **0.600 (90)** | **0.893 (134)** | **0.947 (142)** |

An earlier check on 20 questions, with 150 circulars, gave embedded 60% and BM25 85%.

## Findings

- BM25 beat vector search at every cutoff, by 17 questions at recall@5.
- Hybrid and BM25 are effectively tied. The differences of 2 to 4 questions are too small to rank them.
- Hybrid finds the right chunk in its top 20 for 142 of 150 questions but in its top 5 for only 121, so there was room for a reranker.
- Reranking raised hybrid recall@1 from 73 to 90 questions and recall@5 from 121 to 134. recall@20 is unchanged because it only reorders the same 20 chunks.

## Limitations

- Questions were generated from the chunks, so they may reuse their wording and favour BM25.
- Only the source chunk counts as correct, even if another chunk also answers the question.
- Superseded circulars are not filtered.

## Next steps

- [ ] Try `bge-small-en-v1.5`
- [ ] Add the document title to each chunk
- [ ] Test on handwritten questions
- [ ] Measure MRR and time per query
- [ ] Add answer generation with citations