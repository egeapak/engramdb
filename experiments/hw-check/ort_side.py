"""ONNX Runtime side of the cross-hardware check.

Reads the JSON the engram-burn examples wrote, runs the same inputs on ONNX
Runtime with the same model files, and prints agreement and speed.

    python ort_side.py <model cache dir> <burn output dir> <threads>
"""
import json, os, sys, time
import numpy as np
import onnxruntime as ort
from tokenizers import Tokenizer

CACHE, OUT, THREADS = sys.argv[1], sys.argv[2], int(sys.argv[3])
REPO = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def snap(repo):
    return f"{CACHE}/models--{repo.replace('/', '--')}/snapshots/main/"


def opts():
    o = ort.SessionOptions()
    o.intra_op_num_threads = THREADS
    return o


def p50(v):
    return sorted(v)[len(v) // 2]


def timed(f):
    t = time.perf_counter()
    r = f()
    return r, (time.perf_counter() - t) * 1e3


print("onnxruntime", ort.__version__, "threads", THREADS)

# ── Embeddings (all-MiniLM-L12 uint8), same texts as burn_bench ──
d = snap("Xenova/all-MiniLM-L12-v2")
s = ort.InferenceSession(d + "onnx/model_uint8.onnx", opts())
tok = Tokenizer.from_file(d + "tokenizer.json")
tok.no_padding()
tok.enable_truncation(256)
names = [i.name for i in s.get_inputs()]
data = json.load(open(f"{REPO}/examples/data/embed_eval.json"))
docs = [f"{m.get('title','')}. {m.get('summary','')} {m.get('content','')}" for m in data["memories"]]
queries = [q["text"] for q in data["queries"]]


def embed(texts):
    enc = [tok.encode(t) for t in texts]
    L = max(len(e.ids) for e in enc)
    ids = np.zeros((len(enc), L), np.int64)
    mask = np.zeros_like(ids)
    for i, e in enumerate(enc):
        ids[i, : len(e.ids)] = e.ids
        mask[i, : len(e.ids)] = 1
    feed = {"input_ids": ids, "attention_mask": mask}
    if "token_type_ids" in names:
        feed["token_type_ids"] = np.zeros_like(ids)
    h = s.run(None, feed)[0]
    m = mask[..., None].astype(np.float32)
    v = (h * m).sum(1) / m.sum(1)
    return v / np.linalg.norm(v, axis=1, keepdims=True)


for q in queries[:5]:
    embed([q])
qt = [timed(lambda: embed([q]))[1] for _ in range(3) for q in queries]
dt = [timed(lambda: embed([x]))[1] for _ in range(3) for x in docs]
bt = [timed(lambda: embed(docs[:16]))[1] for _ in range(12)]
print(f"embed ORT: query p50 {p50(qt):.2f} ms, doc p50 {p50(dt):.2f} ms, batch16 p50 {p50(bt):.2f} ms")
burn = json.load(open(f"{OUT}/burn_vectors.json"))
ov = np.concatenate([embed(docs[i : i + 16]) for i in range(0, len(docs), 16)])
oq = np.concatenate([embed([q]) for q in queries])
oa = np.concatenate([embed([x]) for x in docs])
for name, b, o in [("docs", burn["doc_vecs"], ov), ("queries", burn["query_vecs"], oq)]:
    b = np.array(b, np.float32)
    c = (b * o).sum(1) / np.linalg.norm(b, axis=1)
    print(f"embed {name}: Burn vs ORT cosine mean {c.mean():.6f} min {c.min():.6f}")
c = (ov * oa).sum(1)
print(f"embed docs: ORT batch-16 vs ORT alone cosine mean {c.mean():.6f} min {c.min():.6f}")

# ── NLI ──
s = ort.InferenceSession(snap("Xenova/nli-deberta-v3-xsmall") + "onnx/model_quantized.onnx", opts())
nd = json.load(open(f"{OUT}/nli.json"))


def nli(ids):
    a = np.array([ids], np.int64)
    return s.run(None, {"input_ids": a, "attention_mask": np.ones_like(a)})[0][0]


nli(nd["ids"][0])
_, ms = timed(lambda: [nli(i) for i in nd["ids"]])
A = np.array([nli(i) for i in nd["ids"]])
B = np.array(nd["logits"])
print(f"nli ORT: {len(nd['ids'])} pairs one by one in {ms:.0f} ms")
print(f"nli: Burn vs ORT logit max {np.abs(A-B).max():.3f} mean {np.abs(A-B).mean():.3f}, argmax agree {(A.argmax(1)==B.argmax(1)).sum()}/{len(A)}")

# ── Reranker ──
s = ort.InferenceSession(snap("jinaai/jina-reranker-v1-turbo-en") + "onnx/model_uint8.onnx", opts())
rd = json.load(open(f"{OUT}/rerank.json"))


def rr(batch):
    L = max(map(len, batch))
    x = np.zeros((len(batch), L), np.int64)
    m = np.zeros_like(x)
    for i, b in enumerate(batch):
        x[i, : len(b)] = b
        m[i, : len(b)] = 1
    return s.run(None, {"input_ids": x, "attention_mask": m})[0][:, 0]


def spearman(a, b):
    return np.corrcoef(np.argsort(np.argsort(a)), np.argsort(np.argsort(b)))[0, 1]


rr(rd[0]["ids"][:1])
for q in rd:
    ids = q["ids"]
    alone, ms = timed(lambda: np.array([rr([i])[0] for i in ids]))
    _, msb = timed(lambda: rr(ids))
    b = np.array(q["scores"])
    top = lambda v: set(np.argsort(-v)[:5])
    print(f"rerank {q['query'][:28]!r}: ORT {len(ids)} pairs one by one {ms:.0f} ms, one batch {msb:.0f} ms;"
          f" Burn vs ORT max {np.abs(b-alone).max():.3f} spearman {spearman(b, alone):.3f} top5 {len(top(b)&top(alone))}/5")

# ── T5 titles (greedy, no past, as EngramDB 0.10 ran it) ──
d = snap("Xenova/t5-small") + "onnx/"
enc = ort.InferenceSession(d + "encoder_model_quantized.onnx", opts())
dec = ort.InferenceSession(d + "decoder_model_quantized.onnx", opts())
td = json.load(open(f"{OUT}/t5.json"))


def gen(r):
    ids = np.array([r["ids"]], np.int64)
    m = np.ones_like(ids)
    h = enc.run(None, {"input_ids": ids, "attention_mask": m})[0]
    g = [0]
    for _ in range(16):
        lo = dec.run(["logits"], {"input_ids": np.array([g], np.int64), "encoder_hidden_states": h, "encoder_attention_mask": m})[0][0, -1]
        nx = int(len(lo) - 1 - np.argmax(lo[::-1]))
        if nx == 1:
            break
        g.append(nx)
    return g[1:]


gen(td[0])
res, ms = timed(lambda: [gen(r) for r in td])
same = sum(a == r["gen"] for a, r in zip(res, td))
print(f"t5 ORT: {len(td)} titles in {ms:.0f} ms ({ms/len(td):.0f} ms each); Burn titles identical to ORT {same}/{len(td)}")
