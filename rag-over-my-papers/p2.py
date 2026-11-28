"""Project 2: retrieval-augmented QA over Muhammad Usman's public papers, with a measured evaluation.
Writes to $OUT (default /kaggle/working/p2_out)."""
import os, re, json, time, random, subprocess, gc
import numpy as np

OUT = os.environ.get("OUT", "/kaggle/working/p2_out"); os.makedirs(OUT, exist_ok=True)
def log(*a): print(time.strftime("%H:%M:%S"), *a, flush=True)
R = {}
def save(): json.dump(R, open(f"{OUT}/p2_results.json", "w"), indent=1, default=float)

PAPERS = [
 ("A Large Language Model-Based Approach for Multilingual Hate Speech Detection on Social Media (Computers, 2025)", ["https://www.mdpi.com/2073-431X/14/7/279/pdf", "https://arxiv.org/pdf/2506.08147"]),
 ("Fine-Tuned RoBERTa Model for Bug Detection in Mobile Games (Computers, 2025)", ["https://www.mdpi.com/2073-431X/14/4/113/pdf"]),
 ("Multilingual Hate Speech Detection in Social Media Using Translation-Based Approaches with LLMs (arXiv 2506.08147)", ["https://arxiv.org/pdf/2506.08147"]),
 ("Leveraging LLMs for Multi-Class and Multi-Label Detection of Drug Use and Overdose Symptoms (arXiv 2504.12355)", ["https://arxiv.org/pdf/2504.12355"]),
 ("SABIA: An AI-Powered Tool for Detecting Opioid-Related Behaviors on Social Media (arXiv 2508.10046)", ["https://arxiv.org/pdf/2508.10046"]),
 ("Opioid Named Entity Recognition (ONER-2025) from Reddit (arXiv 2504.00027)", ["https://arxiv.org/pdf/2504.00027"]),
]
# the Computers 2025 hate-speech paper and arXiv 2506.08147 are different papers; keep the first URL only for it
PAPERS[0] = (PAPERS[0][0], PAPERS[0][1][:1])

import fitz, requests
UA = {"User-Agent": "Mozilla/5.0 (research crawler; contact usmancic21@gmail.com)"}
docs = []
for title, urls in PAPERS:
    text = None
    for u in urls:
        try:
            r = requests.get(u, headers=UA, timeout=60)
            if r.status_code == 200 and r.content[:4] == b"%PDF":
                pdf = fitz.open(stream=r.content, filetype="pdf")
                text = [(i + 1, pg.get_text()) for i, pg in enumerate(pdf)]; break
            log("bad", u, r.status_code, r.content[:20])
        except Exception as e:
            log("err", u, e)
    if text: docs.append({"title": title, "url": urls[0], "pages": text})
R["papers_loaded"] = [d["title"] for d in docs]; log("loaded", len(docs)); save()

# ---------------------------------------------------------------- chunking (drop references)
chunks = []
for di, d in enumerate(docs):
    words = []
    for pno, t in d["pages"]:
        t = re.sub(r"-\n(\w)", r"\1", t); t = re.sub(r"\s+", " ", t)
        if re.search(r"\b(References|REFERENCES|Bibliography)\b", t) and pno > 3:
            t = re.split(r"\b(?:References|REFERENCES|Bibliography)\b", t)[0]
            words += [(w, pno) for w in t.split()]; break
        words += [(w, pno) for w in t.split()]
    W, S = 170, 130
    for s in range(0, max(1, len(words) - 40), S):
        seg = words[s:s + W]
        if len(seg) < 40: continue
        chunks.append({"id": len(chunks), "doc": di, "page": seg[0][1], "text": " ".join(w for w, _ in seg)})
R["n_chunks"] = len(chunks); log("chunks", len(chunks)); save()

# ---------------------------------------------------------------- generator LLM
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
GEN = "Qwen/Qwen2.5-3B-Instruct"
gtok = AutoTokenizer.from_pretrained(GEN); gtok.padding_side = "left"
glm = AutoModelForCausalLM.from_pretrained(GEN, torch_dtype=torch.float16, device_map={"": 0}).eval()
def chat(prompts, max_new=160, bs=12):
    outs = []
    for i in range(0, len(prompts), bs):
        msgs = [gtok.apply_chat_template([{"role": "user", "content": p}], tokenize=False, add_generation_prompt=True) for p in prompts[i:i + bs]]
        enc = gtok(msgs, return_tensors="pt", padding=True, truncation=True, max_length=2048).to(0)
        with torch.no_grad():
            g = glm.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=gtok.eos_token_id)
        outs += gtok.batch_decode(g[:, enc["input_ids"].shape[1]:], skip_special_tokens=True)
    return outs

# ---------------------------------------------------------------- synthetic QA set
random.seed(0)
cand = [c for c in chunks if len(re.findall(r"\d", c["text"])) >= 2 or "propos" in c["text"]]
sample = random.sample(cand, min(160, len(cand)))
qp = [("Read this passage from a research paper and write ONE specific factual question that the passage answers, "
       "and its short answer (a few words, copied from the passage). Do not mention 'the passage'. "
       'Reply only as JSON: {"question": "...", "answer": "..."}\n\nPassage: ' + c["text"]) for c in sample]
qa = []
for c, o in zip(sample, chat(qp, 120)):
    m = re.search(r"\{.*\}", o, re.S)
    try:
        j = json.loads(m.group(0)); q, a = j["question"].strip(), str(j["answer"]).strip()
        if 12 < len(q) < 250 and 0 < len(a) < 120 and a.lower()[:20] in c["text"].lower():
            qa.append({"q": q, "a": a, "gold": c["id"], "doc": c["doc"]})
    except Exception: pass
R["n_qa"] = len(qa); log("qa", len(qa)); save()

# ---------------------------------------------------------------- retrieval: BM25, dense, hybrid
from rank_bm25 import BM25Okapi
tokz = lambda s: re.findall(r"[a-z0-9]+", s.lower())
bm = BM25Okapi([tokz(c["text"]) for c in chunks])
from sentence_transformers import SentenceTransformer
EMB = "BAAI/bge-small-en-v1.5"; QPFX = "Represent this sentence for searching relevant passages: "
emb = SentenceTransformer(EMB, device="cuda:0")
CE = emb.encode([c["text"] for c in chunks], normalize_embeddings=True, batch_size=64)
def rank_bm(q): return np.argsort(-bm.get_scores(tokz(q)))
def rank_dense(q): return np.argsort(-(CE @ emb.encode([QPFX + q], normalize_embeddings=True)[0]))
def rank_hybrid(q, k=60):
    sc = {}
    for r in (rank_bm(q)[:100], rank_dense(q)[:100]):
        for i, c in enumerate(r): sc[c] = sc.get(c, 0) + 1 / (k + i + 1)
    return np.array(sorted(sc, key=lambda c: -sc[c]))
ret = {}
for name, fn in [("bm25", rank_bm), ("dense_bge_small", rank_dense), ("hybrid_rrf", rank_hybrid)]:
    ranks = []
    for x in qa:
        r = list(fn(x["q"])); ranks.append(r.index(x["gold"]) + 1 if x["gold"] in r else 10 ** 6)
    ranks = np.array(ranks)
    ret[name] = {f"recall@{k}": float((ranks <= k).mean()) for k in (1, 3, 5, 10)} | {"mrr": float((1 / ranks).mean())}
R["retrieval"] = ret; log("retrieval", ret); save()

# ---------------------------------------------------------------- generation: closed-book vs RAG
def norm(s): return re.findall(r"[a-z0-9]+", s.lower())
def f1(p, g):
    p, g = norm(p), norm(g)
    if not p or not g: return 0.0
    from collections import Counter
    c = sum((Counter(p) & Counter(g)).values())
    if c == 0: return 0.0
    pr, rc = c / len(p), c / len(g); return 2 * pr * rc / (pr + rc)
def contains(p, g):
    g = norm(g); p = set(norm(p)); return float(len(g) > 0 and sum(t in p for t in g) / len(g) >= 0.8)
cb = chat([f"Answer in a few words.\nQuestion: {x['q']}" for x in qa], 48)
K = 4
ctxs = [[chunks[i] for i in rank_hybrid(x["q"])[:K]] for x in qa]
rp = [("Answer the question using only the numbered sources. Answer in a few words, then cite the source number like [2]. "
       "If the sources do not contain the answer, say 'not found'.\n\n" +
       "\n\n".join(f"[{j+1}] ({docs[c['doc']]['title']}, p.{c['page']}) {c['text']}" for j, c in enumerate(cx)) +
       f"\n\nQuestion: {x['q']}") for x, cx in zip(qa, ctxs)]
rag = chat(rp, 64, bs=6)
def cite_ok(o, cx, gold):
    m = re.findall(r"\[(\d)\]", o); return float(any(0 < int(k) <= len(cx) and cx[int(k) - 1]["id"] == gold for k in m))
R["generation"] = {
    "closed_book": {"token_f1": float(np.mean([f1(o, x["a"]) for o, x in zip(cb, qa)])), "answer_contained": float(np.mean([contains(o, x["a"]) for o, x in zip(cb, qa)]))},
    "rag_hybrid_top4": {"token_f1": float(np.mean([f1(o, x["a"]) for o, x in zip(rag, qa)])), "answer_contained": float(np.mean([contains(o, x["a"]) for o, x in zip(rag, qa)])),
                        "cites_gold_passage": float(np.mean([cite_ok(o, cx, x["gold"]) for o, cx, x in zip(rag, ctxs, qa)]))},
    "generator": GEN, "embedder": EMB, "n_questions": len(qa)}
log("generation", R["generation"]); save()
R["examples"] = [{"q": x["q"], "ref": x["a"], "closed_book": c.strip(), "rag": r.strip(),
                  "sources": [{"title": docs[cc["doc"]]["title"], "page": cc["page"]} for cc in cx]}
                 for x, c, r, cx in list(zip(qa, cb, rag, ctxs))[:25]]
save()

# ---------------------------------------------------------------- browser export: chunks + embeddings + int8 ONNX embedder
json.dump({"docs": [{"title": d["title"], "url": d["url"]} for d in docs],
           "chunks": [{"d": c["doc"], "p": c["page"], "t": c["text"]} for c in chunks],
           "emb": np.round(CE, 4).tolist()}, open(f"{OUT}/index.json", "w"))
del glm; gc.collect(); torch.cuda.empty_cache()
from transformers import AutoModel
etok = AutoTokenizer.from_pretrained(EMB); em = AutoModel.from_pretrained(EMB).eval().float()
class Pool(torch.nn.Module):
    def __init__(s, m): super().__init__(); s.m = m
    def forward(s, ids, mask, tt):
        h = s.m(input_ids=ids, attention_mask=mask, token_type_ids=tt).last_hidden_state[:, 0]
        return torch.nn.functional.normalize(h, dim=-1)
d = f"{OUT}/onnx"; os.makedirs(d, exist_ok=True)
e = etok(["hello"], return_tensors="pt")
torch.onnx.export(Pool(em), (e["input_ids"], e["attention_mask"], e["token_type_ids"]), f"{d}/emb.onnx",
                  input_names=["input_ids", "attention_mask", "token_type_ids"], output_names=["emb"],
                  dynamic_axes={k: {0: "b", 1: "s"} for k in ["input_ids", "attention_mask", "token_type_ids"]} | {"emb": {0: "b"}},
                  opset_version=14, dynamo=False)
from onnxruntime.quantization import quantize_dynamic, QuantType
quantize_dynamic(f"{d}/emb.onnx", f"{d}/emb_int8.onnx", weight_type=QuantType.QInt8)
etok.save_pretrained(f"{d}/tok")
import onnxruntime as ort
s = ort.InferenceSession(f"{d}/emb_int8.onnx", providers=["CPUExecutionProvider"])
def q8(q):
    x = etok([QPFX + q], return_tensors="np"); return s.run(None, {"input_ids": x["input_ids"], "attention_mask": x["attention_mask"], "token_type_ids": x["token_type_ids"]})[0][0]
ranks = []
for x in qa:
    r = list(np.argsort(-(CE @ q8(x["q"])))); ranks.append(r.index(x["gold"]) + 1)
ranks = np.array(ranks)
R["retrieval"]["dense_int8_browser_model"] = {f"recall@{k}": float((ranks <= k).mean()) for k in (1, 3, 5, 10)} | {"mrr": float((1 / ranks).mean())}
R["emb_int8_mb"] = os.path.getsize(f"{d}/emb_int8.onnx") / 1e6
save(); log("P2_DONE", json.dumps({k: v for k, v in R.items() if k != "examples"}, default=float)[:3000])
