"""Exp D step 0: replicate Plato's Key (arXiv 2612.33762) for Qwen3-4B-Instruct -> Phi-4-mini-instruct. Forward passes only, no training."""
import argparse, collections, json, os, random, re, time, unicodedata
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import mlx.core as mx, numpy as np
from mlx_lm import load
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import make_prompt_cache
H = Path(__file__).resolve().parent
ap = argparse.ArgumentParser(); A = ap.add_argument
A("--donor", default="Qwen/Qwen3-4B-Instruct-2507"); A("--recipient", default="microsoft/Phi-4-mini-instruct"); A("--out", default="results_step0")
A("--cpu", action="store_true"); A("--n-facts", type=int, default=0); A("--n-val", type=int, default=120); A("--n-test", type=int, default=400); A("--batch", type=int, default=32); A("--quick", action="store_true")
a = ap.parse_args()
if a.cpu: mx.set_default_device(mx.cpu)
OUT = H / a.out; OUT.mkdir(exist_ok=True); T0 = time.time()
FR = [.25, .4] if a.quick else [.1, .15, .2, .25, .3, .35, .4, .5, .6]
TPL = {k: v[0] for k, v in json.load(open(H / "data/templates.json")).items()}
say = lambda *x: print(f"[{time.time()-T0:5.0f}s]", *x, flush=True)
def norm(s):
    s = unicodedata.normalize("NFKD", s); s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    return re.sub(r"^(the|a|an) ", "", " ".join(re.findall(r"\w+", s)))
def hit(text, f):
    t = norm(text) + " "
    return any(norm(x) and t.startswith(norm(x) + " ") for x in [f["object"], *f["aliases"]])
def encode(tok, f, subj=None):
    """Token ids and the index of the last subject token."""
    s = subj or f["subject"]; pre, post = TPL[f["relation"]].split("{subject}"); txt = pre + s + post; txt = txt[0].upper() + txt[1:]
    e = tok._tokenizer(txt, return_offsets_mapping=True, add_special_tokens=True); end = len(pre) + len(s)
    return e["input_ids"], max(i for i, (x, y) in enumerate(e["offset_mapping"]) if x < end and y > x)
def run(model, tok, items, layer=None, vecs=None, taps=(), n_new=10):
    """Greedy answers. vecs[i] replaces the input to `layer` at items[i]'s subject position. Also returns states entering each tap layer."""
    out, st = [None] * len(items), {l: [None] * len(items) for l in taps}; by = collections.defaultdict(list)
    for i, (ids, _) in enumerate(items): by[len(ids)].append(i)
    for idx in by.values():
        for k in range(0, len(idx), a.batch):
            b = idx[k:k + a.batch]; pos = [items[i][1] for i in b]; cache = make_prompt_cache(model); m = model.model
            h = m.embed_tokens(mx.array([items[i][0] for i in b])); mask = create_attention_mask(h, cache[0]); rows = mx.arange(len(b)); keep = {}
            for li, (ly, c) in enumerate(zip(m.layers, cache)):
                if li == layer: h[rows, mx.array(pos)] = mx.array(np.stack([vecs[i] for i in b])).astype(h.dtype)
                if li in taps: keep[li] = h[rows, mx.array(pos)].astype(mx.float32)
                h = ly(h, mask, c)
            head = (lambda z: m.embed_tokens.as_linear(z)) if model.args.tie_word_embeddings else model.lm_head
            y = mx.argmax(head(m.norm(h[:, -1:])), -1); seq = [y]
            if n_new > 1:
                for _ in range(n_new - 1): y = mx.argmax(model(y, cache=cache)[:, -1:], -1); seq.append(y)
            g = mx.concatenate(seq, 1); mx.eval(g, keep); g = np.array(g)
            for j, i in enumerate(b):
                out[i] = tok.decode(g[j].tolist()).split("\n")[0]
                for l in taps: st[l][i] = np.array(keep[l][j])
    return out, {l: np.stack(v) for l, v in st.items()} if taps else {}
def fit(X, Y, kind, seed=0):
    X, Y = X.astype(np.float64), Y.astype(np.float64); mx_, my = X.mean(0), Y.mean(0); X, Y = X - mx_, Y - my; s = np.linalg.norm(Y) / np.linalg.norm(X)
    if kind == "shuffled": Y = Y[np.random.default_rng(seed).permutation(len(Y))]
    if kind in ("rotation", "shuffled", "random"):
        if kind == "random": q = np.linalg.qr(np.random.default_rng(seed).normal(size=(max(X.shape[1], Y.shape[1]),) * 2))[0][:X.shape[1], :Y.shape[1]]
        else: u, _, v = np.linalg.svd(X.T @ Y, full_matrices=False); q = u @ v
        W = s * q
    elif kind == "rot256":
        k = min(256, len(X) - 1); px = np.linalg.eigh(X.T @ X)[1][:, -k:]; py = np.linalg.eigh(Y.T @ Y)[1][:, -k:]; Xk, Yk = X @ px, Y @ py
        u, _, v = np.linalg.svd(Xk.T @ Yk); W = (np.linalg.norm(Yk) / np.linalg.norm(Xk)) * px @ (u @ v) @ py.T
    else:
        G = X.T @ X; W = np.linalg.solve(G + 0.1 * np.trace(G) / len(G) * np.eye(len(G)), X.T @ Y)
        if kind == "ridge_scaled": W *= np.linalg.norm(Y) / np.linalg.norm(X @ W)
    return lambda Z: ((Z - mx_) @ W + my).astype(np.float32)
def pairs(ids, facts, n, seed):
    """(donor, recipient) fact indices: same relation, different subject and answer."""
    r = random.Random(seed); by = collections.defaultdict(list); P = []
    for i in ids: by[facts[i]["relation"]].append(i)
    for d in r.sample(ids, len(ids)):
        D = {norm(x) for x in [facts[d]["object"], *facts[d]["aliases"]]}
        c = [j for j in by[facts[d]["relation"]] if facts[j]["subject"] != facts[d]["subject"] and not D & {norm(x) for x in [facts[j]["object"], *facts[j]["aliases"]]}]
        if c: P.append((d, r.choice(c)))
        if len(P) == n: break
    return P
def ci(d, seed=0):
    d = np.asarray(d, float) * 100; b = d[np.random.default_rng(seed).integers(0, len(d), (4000, len(d)))].mean(1); return [round(float(x), 1) for x in (d.mean(), *np.percentile(b, [2.5, 97.5]))]
def main():
    facts = [json.loads(l) for l in open(H / "data/facts.jsonl")]
    ours = {norm(re.sub(r"\(.*?\)", "", json.loads(l)["name"])) for l in open(H.parent / "concept_gap/entities.jsonl")}
    n0 = len(facts); facts = [f for f in facts if norm(re.sub(r"^the (novel|film|book) ", "", f["subject"])) not in ours]; say("facts", len(facts), "| dropped for overlap with our entities:", n0 - len(facts))
    if a.n_facts: facts = random.Random(0).sample(facts, a.n_facts)
    S, ok = {}, {}
    for who, mid in (("donor", a.donor), ("recip", a.recipient)):
        if who == "recip" and a.recipient == a.donor: S["recip"], ok["recip"], lr = S["donor"], ok["donor"], ld; continue
        model, tok = load(mid); L = sorted({round(f * len(model.model.layers)) for f in FR}); items = [encode(tok, f) for f in facts]
        cf = H / "cache" / f"{mid.split('/')[-1]}_{len(facts)}.npz"
        if cf.exists(): c = np.load(cf); txt, S[who] = c["txt"].tolist(), {l: c[f"L{l}"].astype(np.float32) for l in L}
        else: txt, S[who] = run(model, tok, items, taps=L); cf.parent.mkdir(exist_ok=True); np.savez(cf, txt=np.array(txt), **{f"L{l}": v for l, v in S[who].items()})
        ok[who] = np.array([hit(t, f) for t, f in zip(txt, facts)]); say(who, "recall %.1f%%" % (100 * ok[who].mean()), "layers", L)
        if who == "donor":
            ld = L
            if a.recipient != a.donor: del model; mx.clear_cache()
        else: lr = L
    both = ok["donor"] & ok["recip"]; ix = {s: [i for i in range(len(facts)) if both[i] and facts[i]["split"] == s] for s in ("train", "validation", "test")}
    say("both recall:", {k: len(v) for k, v in ix.items()}); tr = ix["train"]; V, Q = pairs(ix["validation"], facts, a.n_val, 1), pairs(ix["test"], facts, a.n_test, 2)
    def swap(P, layer, Z, placeholder=False):
        txt, _ = run(model, tok, [encode(tok, facts[r], "Entity" if placeholder else None) for _, r in P], layer=layer, vecs=Z); return np.array([hit(t, facts[d]) for t, (d, _) in zip(txt, P)]), txt
    dn = lambda P: [d for d, _ in P]; grid = {}
    items = [encode(tok, facts[r]) for _, r in V]; base, st = run(model, tok, items, taps=lr)
    for y in (lr[0], lr[-1]):
        n = sum(p != q for p, q in zip(base, run(model, tok, items, layer=y, vecs=st[y])[0])); say(f"sanity: own state put back at layer {y} changes", n, "of", len(V)); assert n == 0   # same batches, so must be exact
    todo = [(x, y) for i, x in enumerate(ld) for j, y in enumerate(lr) if abs(i - j) <= 1]
    with ThreadPoolExecutor(4) as ex: F = dict(zip(todo, ex.map(lambda p: fit(S["donor"][p[0]][tr], S["recip"][p[1]][tr], "rotation"), todo)))
    say("fitted", len(F), "rotations")
    for (x, y), f in F.items(): grid[(x, y)] = swap(V, y, f(S["donor"][x][dn(V)]))[0].mean()
    top = sorted(grid, key=grid.get, reverse=True)[:3]; say("top layer pairs (val, rotation):", [(p, round(100 * grid[p], 1)) for p in top])
    mv = {(p, k): swap(V, p[1], fit(S["donor"][p[0]][tr], S["recip"][p[1]][tr], k)(S["donor"][p[0]][dn(V)]))[0].mean() for p in top for k in ("rotation", "rot256", "ridge", "ridge_scaled")}
    (x, y), kind = max(mv, key=mv.get); say("maps (val):", {f"{p}/{k}": round(100 * v, 1) for (p, k), v in mv.items()}); say("LOCKED", (x, y), kind)
    R, raw = {}, {}; Zd, Zr = S["donor"][x], S["recip"][y]
    for ph in (False, True):
        t = "0b_placeholder" if ph else "0a_real_subject"
        for k in (kind, "random", "shuffled"): R[t, "map" if k == kind else k], raw[t, k] = swap(Q, y, fit(Zd[tr], Zr[tr], k)(Zd[dn(Q)]), ph)
        R[t, "self"], raw[t, "self"] = swap(Q, y, Zr[dn(Q)], ph)
    res = dict(donor=a.donor, recipient=a.recipient, layers=[x, y], map=kind, n_test=len(Q), n_train=len(tr), recall={k: float(v.mean()) for k, v in ok.items()}, grid={str(k): float(v) for k, v in grid.items()}, maps_val={str(k): float(v) for k, v in mv.items()})
    for t in ("0a_real_subject", "0b_placeholder"):
        res[t] = {k: ci(R[t, k]) for k in ("map", "self", "random", "shuffled")}; res[t]["map_minus_random"] = ci(R[t, "map"].astype(int) - R[t, "random"].astype(int)); m = res[t]["map_minus_random"]; res[t]["PASS"] = bool(m[0] >= 15 and m[1] > 0); say(t, res[t])
    json.dump(res, open(OUT / "step0.json", "w"), indent=1)
    with open(OUT / "raw.jsonl", "w") as fo:
        for (t, k), tx in raw.items():
            for (d, r), z in zip(Q, tx): fo.write(json.dumps(dict(part=t, arm=k, donor=facts[d]["subject"], recipient=facts[r]["subject"], relation=facts[d]["relation"], want=facts[d]["object"], own=facts[r]["object"], got=z), ensure_ascii=False) + "\n")
if __name__ == "__main__":
    lock = None if a.cpu else H.parent / "concept_gap/.gpu.lock"
    if lock: os.mkdir(lock)
    try: main()
    finally:
        if lock: os.rmdir(lock)
