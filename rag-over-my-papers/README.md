# Retrieval-augmented QA over my research papers

Hybrid retrieval (BM25 + BGE-small dense embeddings, reciprocal-rank fusion) over 4 of my open-access arXiv papers, with a **measured evaluation** of retrieval and of retrieval-augmented answering with Qwen2.5-3B-Instruct. The retrieval half also runs live in the browser (int8 ONNX embedder + JavaScript BM25).

**Live demo (runs in your browser):** https://usmancic.github.io/efficient-llm-projects/#ask-papers

## Data
4 papers (arXiv 2506.08147, 2504.12355, 2508.10046, 2504.00027) → 237 passages of 170 words (references removed). 144 test questions were generated from sampled passages by Qwen2.5-3B-Instruct and kept only when the answer appears verbatim in the source passage.

## Retrieval: is the source passage returned?

| Retriever | R@1 | R@5 | R@10 | MRR |
|---|---:|---:|---:|---:|
| BM25 | 38.9% | 66.7% | 79.2% | 0.521 |
| Dense, BGE-small (fp32) | 30.6% | 54.2% | 68.1% | 0.425 |
| Dense, BGE-small int8 (browser model) | 28.5% | 54.9% | 68.8% | 0.417 |
| **Hybrid (RRF, k = 60)** | 36.1% | **69.4%** | 77.8% | 0.502 |

## Generation: does retrieval fix the answer?

| Setting (Qwen2.5-3B-Instruct) | Answer found | Token F1 |
|---|---:|---:|
| Closed-book (no retrieval) | 4.2% | 0.074 |
| **RAG, hybrid top-4 passages** | **53.5%** | **0.420** |

The RAG answer cites the exact source passage in 30.6% of questions (the right content often appears in a neighbouring passage too).

Observations: on technical text full of numbers and named datasets, keyword retrieval beats a small dense model; fusion gives the best top-5 recall. int8 quantization of the embedder costs nothing measurable.

## Files
- `p2.py` — PDF ingestion, chunking, question generation, retrieval and generation evaluation, int8 ONNX export (Kaggle, T4).
- `p2_results.json` — all metrics and 25 example answers.
- Passage index with embeddings (`p2_index.json`) and the int8 embedder (`p2_model.onnx`) are in [`../docs/`](../docs/), served by GitHub Pages.

