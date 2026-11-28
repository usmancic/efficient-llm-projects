"""Fill index.tpl.html from Kaggle results and lay out the artifact folder."""
import json, os, sys, base64, shutil, math
SRC = sys.argv[1]          # unzipped projects_out folder
OUTD = "/mnt/user-data/outputs/demos"
os.makedirs(OUTD, exist_ok=True)
R1 = json.load(open(f"{SRC}/p1_out/p1_results.json")); R2 = json.load(open(f"{SRC}/p2_out/p2_results.json"))
LABELS = json.loads(os.environ.get("P1_LABELS", '["Hate speech","Normal","Offensive"]'))

def pct(x): return f"{100*x:.1f}%"
def f2(x): return f"{x:.3f}"
# ---- project 1
on8 = R1["onnx"]["model_int8.onnx"]; dep = R1["deployed"]
rows = []
names = {"MiniLM-L6-H384-uncased": "MiniLM-L6", "MiniLM-L12-H384-uncased": "MiniLM-L12"}
for k, v in R1["students"].items():
    b, mode = k.split("__")
    rows.append({"name": f"{names.get(b,b)}, {'distilled from 7B' if mode=='kd' else 'gold labels only'}",
                 "params": f"{v['params_M']:.0f}M", "f1": f2(v["mean"]), "hl": mode == "kd" and dep["model"].endswith(b), "_s": v["mean"]})
if R1.get("hled_roberta_test_f1"):
    import statistics
    rows.append({"name": "RoBERTa-base, HLED (paper)", "params": "125M", "f1": f2(statistics.mean(R1["hled_roberta_test_f1"])), "hl": False, "_s": 0})
if "teacher_test_macro_f1" in R1:
    rows.insert(0, {"name": "Qwen2.5-7B QLoRA teacher", "params": "7,600M", "f1": f2(R1["teacher_test_macro_f1"]), "hl": False, "_s": 9})
for r in rows: r.pop("_s", None)
ex = ["Had a great time at the community picnic today, thanks everyone who came!", "My Muslim and Jewish neighbors organized the street cleanup together.", "What a pathetic loser, go cry somewhere else.", "Shut up, you are such an idiot, nobody cares about your stupid opinion."]
# ---- project 2
RET = R2["retrieval"]; G = R2["generation"]
rn = {"bm25": "BM25 (keywords)", "dense_bge_small": "Dense, BGE-small", "hybrid_rrf": "Hybrid (RRF fusion)", "dense_int8_browser_model": "Dense, int8 browser model"}
ret = [{"name": rn[k], "r1": pct(v["recall@1"]), "r5": pct(v["recall@5"]), "mrr": f2(v["mrr"]), "hl": k == "hybrid_rrf"} for k, v in RET.items() if k in rn]
gen = [{"name": "Closed-book (no retrieval)", "found": pct(G["closed_book"]["answer_contained"]), "f1": f2(G["closed_book"]["token_f1"]), "hl": False},
       {"name": "RAG, hybrid top-4", "found": pct(G["rag_hybrid_top4"]["answer_contained"]), "f1": f2(G["rag_hybrid_top4"]["token_f1"]), "hl": True}]
sampleQ = [e["q"] for e in R2["examples"][:4]]

def split_b64(src, prefix, cap=15_000_000):
    b = base64.b64encode(open(src, "rb").read()).decode()
    n = math.ceil(len(b) / cap)
    for i in range(n): open(f"{OUTD}/{prefix}.part{i}.txt", "w").write(b[i*cap:(i+1)*cap])
    return n
n1 = split_b64(f"{SRC}/p1_out/onnx/model_int8.onnx", "p1_model")
n2 = split_b64(f"{SRC}/p2_out/onnx/emb_int8.onnx", "p2_model")
shutil.copy(f"{SRC}/p1_out/onnx/tok/vocab.txt", f"{OUTD}/p1_vocab.txt")
shutil.copy(f"{SRC}/p2_out/onnx/tok/vocab.txt", f"{OUTD}/p2_vocab.txt")
shutil.copy(f"{SRC}/p2_out/index.json", f"{OUTD}/p2_index.json")
P1 = {"rows": rows, "labels": LABELS, "examples": ex, "parts": n1, "mb": f"{on8['mb']:.0f}"}
P2 = {"ret": ret, "gen": gen, "examples": R2["examples"][:12], "sampleQ": sampleQ, "parts": n2, "embmb": f"{R2['emb_int8_mb']:.0f}"}
s = open("index.tpl.html").read()
rep = {"__P1_PARAMS__": f"{dep['params_M']:.0f}", "__P1_MB__": f"{on8['mb']:.0f}", "__P1_F1__": f2(on8["test_macro_f1"]),
       "__P1_TF1__": f2(R1.get("teacher_test_macro_f1", float("nan"))), "__P1_MS__": f"{on8['cpu_1thread_ms_mean']:.0f}",
       "__P1_RATIO__": f"{7600/dep['params_M']:.0f}", "__P2_NDOC__": str(len(R2["papers_loaded"])), "__P2_NCH__": str(R2["n_chunks"]),
       "__P2_EMB_MB__": f"{R2['emb_int8_mb']:.0f}", "__P2_R5__": pct(RET["hybrid_rrf"]["recall@5"]), "__P2_NQ__": str(R2["n_qa"]),
       "__P2_LIFT__": f"{pct(G['closed_book']['answer_contained'])} → {pct(G['rag_hybrid_top4']['answer_contained'])}",
       "__RUNDATE__": os.environ.get("RUNDATE", "November 2026"),
       "__P1_JSON__": json.dumps(P1), "__P2_JSON__": json.dumps(P2)}
for k, v in rep.items(): s = s.replace(k, v)
assert "__P" not in s, [x for x in rep if x in s]
open(f"{OUTD}/index.html", "w").write(s)
shutil.copy("app.js", f"{OUTD}/app.js")
for f in ["ort.wasm.min.js", "ort-wasm-simd-threaded.mjs", "ort-wasm-simd-threaded.wasm"]:
    shutil.copy(f"/home/claude/proj/ortest/package/dist/{f}", f"{OUTD}/{f}")
print(sorted(os.listdir(OUTD)), {k: rep[k] for k in rep if not k.endswith("JSON__")})
