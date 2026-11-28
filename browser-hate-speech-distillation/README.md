# In-browser hate-speech detection distilled from a 7B LLM

A 23M-parameter MiniLM classifier trained on the soft labels of a QLoRA-tuned **Qwen2.5-7B** teacher (the HLED recipe), quantized to **int8 ONNX (23 MB)** and served **entirely in the browser** with ONNX Runtime Web. No server, no API: text never leaves the user's device.

**Live demo (runs in your browser):** https://usmancic.github.io/efficient-llm-projects/

## Results (HateXplain test set, 1,917 posts; normal / offensive / hate)

| Model | Params | Macro-F1 |
|---|---:|---:|
| Qwen2.5-7B QLoRA teacher | 7.6B | 0.692 |
| RoBERTa-base, HLED (3 seeds) | 125M | 0.695 |
| MiniLM-L12, distilled from 7B (2 seeds) | 33M | 0.681 |
| MiniLM-L12, gold labels only | 33M | 0.676 |
| MiniLM-L6, gold labels only | 23M | 0.679 |
| **MiniLM-L6, distilled from 7B (deployed)** | **23M** | **0.674** |

Deployed model after export: int8 ONNX **0.675 macro-F1** (fp32: 0.676), **6.0 ms per post on one CPU thread** (Kaggle CPU), 23 MB. It keeps **98% of the 7B teacher's macro-F1 with about 1/335 of the parameters**. With the same WebAssembly runtime the page uses (tested under Node, single thread), a short post takes about 16 ms after warm-up.

Honest note: on this dataset, distillation gave a small gain for the 12-layer student (+0.005 F1) and none for the 6-layer student (−0.005, within seed noise). The deployed model was chosen for size; its value is the cost/accuracy trade-off, not a distillation gain.

## How it works
1. Teacher: Qwen2.5-7B with a classification head, 4-bit QLoRA; trained on out-of-fold splits so every training post has an unbiased teacher probability (from the HLED study).
2. Student: MiniLM trained with temperature-scaled KL to the teacher (T = 2, α = 0.7) plus cross-entropy to gold labels; 4 epochs, max length 128.
3. Export: `torch.onnx.export` → `onnxruntime.quantization.quantize_dynamic` (int8 weights).
4. Browser: ONNX Runtime Web (WASM), a hand-written WordPiece tokenizer verified token-for-token against the Hugging Face tokenizer (251/252 test passages identical; the one difference is literal "[CLS]" text).

## Files
- `p1.py` — training, evaluation, ONNX export and CPU benchmark (runs on Kaggle, 2×T4).
- `p1_results.json` — all metrics.
- `web/` — demo page source (template, app.js, build script).
- The deployed model (`p1_model.onnx`, 23 MB int8) and vocabulary are in [`../docs/`](../docs/), served by GitHub Pages.

Muhammad Usman · usmancic21@gmail.com
