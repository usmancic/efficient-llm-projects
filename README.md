# Efficient LLM projects

Two end-to-end NLP/LLM projects, both with a live demo that runs **entirely in your browser** (ONNX Runtime Web, int8 models, no server, no API key).

**▶ Live demo:** https://usmancic.github.io/efficient-llm-projects/

| Project | What it shows | Key result |
|---|---|---|
| [Hate-speech detection distilled from a 7B LLM](browser-hate-speech-distillation/) | QLoRA teacher (Qwen2.5-7B) → small students via knowledge distillation; int8 ONNX export; in-browser inference | 125M student matches/edges the 7B teacher (0.695 vs 0.692 macro-F1); deployed 23 MB model keeps 98% of teacher F1 at ~6 ms/post on one CPU thread |
| [Retrieval-augmented QA over my research papers](rag-over-my-papers/) | PDF ingestion, BM25 + dense (BGE-small) hybrid retrieval with RRF, RAG with Qwen2.5-3B, measured evaluation | Hybrid R@5 69.4%; RAG raises answer accuracy from 4.2% (closed-book) to 53.5% |

## Run locally
```bash
git clone https://github.com/usmancic/efficient-llm-projects
cd efficient-llm-projects/docs
python3 -m http.server 8000   # then open http://localhost:8000
```
Training and evaluation scripts (`p1.py`, `p2.py`) run on a Kaggle GPU notebook; all reported metrics are in the `*_results.json` files.

## Repository layout
- `docs/` — the static demo site (GitHub Pages): page, ONNX Runtime Web, int8 models, vocabularies, passage index.
- `browser-hate-speech-distillation/` — training/distillation/export script, results, demo source.
- `rag-over-my-papers/` — ingestion, retrieval and generation evaluation script, results.

Muhammad Usman · [Google Scholar](https://scholar.google.com/citations?user=eBbFE-gAAAAJ) · [LinkedIn](https://www.linkedin.com/in/muhammad-usman-cic)
