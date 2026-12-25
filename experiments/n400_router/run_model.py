"""One model stage under the shared GPU lock.
  python run_model.py phi|qwen|llama [--smoke]   -> out[_smoke]/raw_<model>.jsonl, and states_<model>.npz for phi and qwen"""
import json, os, sys, time
from pathlib import Path
os.environ["HF_HUB_OFFLINE"] = "1"      # no downloads
import mlx.core as mx, numpy as np
from mlx_lm import batch_generate, load
from mlx_lm.models.base import create_attention_mask
from common import H, NUM, Q, QCTX, YN, acceptable, load_data, match, parse_conf

WHO = sys.argv[1]; SMOKE = "--smoke" in sys.argv
OUT = H / ("out_smoke" if SMOKE else "out"); OUT.mkdir(exist_ok=True)
MODEL = dict(phi="microsoft/Phi-4-mini-instruct", qwen="Qwen/Qwen3-4B-Instruct-2507", llama="/Users/guyma/code/curiosities/uor/vendor/meta-llama-3.1-8b-instruct")[WHO]
LAYERS = dict(phi=[0, 8, 12, 16, 20, 24, 28], qwen=[0, 9, 14, 18, 22, 27, 31], llama=[])[WHO]     # 0 = word embeddings
LOCK = H.parent / "concept_gap/.gpu.lock"; T0 = time.time(); MAXTOK = 24
say = lambda *x: print(f"[{time.time() - T0:5.0f}s]", *x, flush=True)

def main():
    mx.set_cache_limit(2 * 10**9)
    model, tok = load(MODEL); hf = tok._tokenizer; say("loaded", WHO)
    chat = lambda msgs: hf.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = lambda s: hf(s, add_special_tokens=False)["input_ids"]
    U = lambda c: dict(role="user", content=c); As = lambda c: dict(role="assistant", content=c)
    ends = set(tok.eos_token_ids) | {i for t in ("<|end|>", "<|endoftext|>", "<|im_end|>", "<|eot_id|>", "<|end_of_text|>") for i in [hf.convert_tokens_to_ids(t)] if i is not None and i != hf.unk_token_id}

    def generate(prompts, n=MAXTOK, sampler=None):
        """Token ids cut at the first end token or newline, and their text."""
        kw = dict(sampler=sampler) if sampler else {}
        order = sorted(range(len(prompts)), key=lambda i: len(prompts[i])); res = [None] * len(prompts)
        for k in range(0, len(order), 512):
            b = order[k:k + 512]
            r = batch_generate(model, tok, [prompts[i] for i in b], max_tokens=n, return_token_ids=True, completion_batch_size=16 if WHO == "llama" else 64, prefill_batch_size=8 if WHO == "llama" else 32, **kw)
            for i, ids in zip(b, r.token_ids):
                keep = []
                for t in ids:
                    if t in ends or ("\n" in hf.decode([t]) and keep): break
                    if "\n" in hf.decode([t]): continue        # leading newline
                    keep.append(int(t))
                res[i] = (keep, hf.decode(keep).strip())
        return res

    def forward(seqs, fn, layers=(), bs=48):
        """Right-padded causal pass (padding can't reach earlier tokens). fn(i, states {layer: (T, d)}, log-probs (T, V) as mx)."""
        order = sorted(range(len(seqs)), key=lambda i: len(seqs[i]))
        for k in range(0, len(order), bs):
            b = order[k:k + bs]; n = max(len(seqs[i]) for i in b)
            h = model.model.embed_tokens(mx.array([seqs[i] + [0] * (n - len(seqs[i])) for i in b])); mask = create_attention_mask(h, None); st = {}
            for li, ly in enumerate(model.model.layers):
                if li in layers: st[li] = h.astype(mx.float32)
                h = ly(h, mask, None)
            h = model.model.norm(h); fn(b, st, h)
    head = lambda h: (model.model.embed_tokens.as_linear(h) if model.args.tie_word_embeddings else model.lm_head(h)).astype(mx.float32)

    D = load_data(SMOKE)
    if WHO == "llama": D = [d for d in D if d["split"] in ("val", "test")]
    N = len(D); text = [chat([U(Q.format(q=d["question"]))]) for d in D]; P = [enc(t) for t in text]
    G = generate(P); say("answers", N)
    R = [dict(id=d["id"], regime=d["regime"], kind=d["kind"], split=d["split"], cluster=d["cluster"], question=d["question"], golds=d["golds"], model=WHO, answer=g[1], n_tokens=len(g[0]), y=int(not acceptable(g[1], d))) for d, g in zip(D, G)]

    if WHO == "llama":
        ix = [i for i, d in enumerate(D) if d["context"]]
        GC = generate([enc(chat([U(QCTX.format(c="\n".join(D[i]["context"]), q=D[i]["question"]))])) for i in ix]); say("answers with passage", len(ix))
        for i, g in zip(ix, GC): R[i]["answer_ctx"] = g[1]; R[i]["y_ctx"] = int(not match(g[1], D[i]["golds"]))
    else:
        span = []                                                   # token positions of the question
        for t, d in zip(text, D):
            a = t.rindex(d["question"]); b = a + len(d["question"])
            span.append([i for i, (u, v) in enumerate(hf(t, add_special_tokens=False, return_offsets_mapping=True)["offset_mapping"]) if v > a and u < b and v > u])
        d_ = model.args.hidden_size; S = {(l, p): np.zeros((N, d_), np.float16) for l in LAYERS for p in ("last", "qmean", "ans", "amean")}
        def grab(b, st, h):
            for j, i in enumerate(b):
                p, g = len(P[i]), G[i][0]; m = max(len(g), 1)
                lp = head(h[j, p - 1:p - 1 + m]); lp = lp - mx.logsumexp(lp, -1, keepdims=True); pr = mx.exp(lp)
                ent = np.array(-(pr * lp).sum(-1)); tl = np.array(lp[mx.arange(m), mx.array(g)]) if g else np.array(lp.max(-1))
                R[i].update(first_prob=float(np.exp(tl[0])), first_ent=float(ent[0]), seq_ent=float(ent.mean()), mean_lp=float(tl.mean()), min_lp=float(tl.min()))
            A = {l: np.array(v) for l, v in st.items()}
            for l, v in A.items():
                for j, i in enumerate(b):
                    p = len(P[i]); S[l, "last"][i] = v[j, p - 1]; S[l, "qmean"][i] = v[j, span[i]].mean(0); n_ = len(G[i][0]); S[l, "ans"][i] = v[j, p - 1 + n_]; S[l, "amean"][i] = v[j, p:p + n_].mean(0) if n_ else v[j, p - 1]
        forward([p + g[0] for p, g in zip(P, G)], grab, LAYERS); say("states")
        assert all(np.isfinite(v).all() for v in S.values())
        np.savez(OUT / f"states_{WHO}.npz", ids=np.array([d["id"] for d in D]), **{f"L{l}_{p}": v for (l, p), v in S.items()}); del S
        conv = lambda q: [enc(chat([U(Q.format(q=d["question"])), As(g[1] or "(no answer)"), U(q)])) for d, g in zip(D, G)]
        for r, g in zip(R, generate(conv(NUM), 6)):
            r["conf_text"] = g[1]; r["conf_num"] = parse_conf(g[1])
        ids = {w: [i for v in (w, w.lower(), " " + w, " " + w.lower()) for i in [enc(v)] if len(i) == 1 for i in i] for w in ("Yes", "No")}
        C = conv(YN)
        def yn(b, st, h):
            z = mx.softmax(head(h[mx.arange(len(b)), mx.array([len(C[i]) - 1 for i in b])]), -1); z = np.array(z)
            for j, i in enumerate(b):
                y_, n_ = z[j, sorted(set(ids["Yes"]))].sum(), z[j, sorted(set(ids["No"]))].sum(); R[i]["p_yes"] = float(y_ / (y_ + n_)); R[i]["p_yesno_mass"] = float(y_ + n_)
        forward(C, yn); say("verbalized")
        if WHO == "phi":
            mx.random.seed(11); te = [i for i in range(N) if D[i]["split"] == "test"]
            for s in range(5):
                for i, g in zip(te, generate([P[i] for i in te], sampler=lambda x: mx.random.categorical(x))): R[i].setdefault("samples", []).append(g[1])
            for i in te: R[i]["agree"] = float(np.mean([match(x, [R[i]["answer"]]) or match(R[i]["answer"], [x]) for x in R[i]["samples"]]))
            say("samples")
    with open(OUT / f"raw_{WHO}.jsonl", "w") as fo:
        for r in R: fo.write(json.dumps(r, ensure_ascii=False) + "\n")
    say("done, peak GB", round(mx.get_peak_memory() / 1e9, 1))

while True:
    try: os.mkdir(LOCK); break
    except FileExistsError: say("GPU busy, waiting"); time.sleep(15)
try: main()
finally: os.rmdir(LOCK)
