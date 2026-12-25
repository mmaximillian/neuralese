"""Forward passes with per-row rank-1 MLP edits. Works for Phi-4-mini and Qwen3-4B. No weight is ever changed here."""
import collections, os, time, sys
from contextlib import contextmanager
import mlx.core as mx, mlx.nn as nn, numpy as np
from mlx_lm import load
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import make_prompt_cache
from common import H
T0 = time.time(); say = lambda *x: print(f"[{time.time()-T0:5.0f}s]", *x, flush=True)
LOCK = H.parent / "concept_gap/.gpu.lock"
def mem(): return "memory GB: active %.1f cache %.1f peak %.1f" % tuple(x / 1024**3 for x in (mx.get_active_memory(), mx.get_cache_memory(), mx.get_peak_memory()))
@contextmanager
def gpu(wait=5):
    """Shared atomic lock. Only the process that made the directory removes it."""
    told = False
    while True:
        try: os.mkdir(LOCK); break
        except FileExistsError:
            if not told: say("GPU lock is held by another pair, waiting"); told = True
            time.sleep(wait)
    try: say("GPU lock acquired"); mx.set_cache_limit(4 * 1024**3); mx.reset_peak_memory(); yield
    finally: os.rmdir(LOCK); say("GPU lock released", mem())

class Down:
    def __init__(s, W): s.W = W
    def __call__(s, a): return (a.astype(mx.float32) @ s.W.T).astype(a.dtype)
class LM:
    def __init__(s, mid):
        s.m, s.tok = load(mid); s.t = s.tok._tokenizer; s.layers = s.m.model.layers; s.d = s.m.args.hidden_size; s.dff = s.m.args.intermediate_size
    def weight_hash(s):
        from mlx.utils import tree_flatten
        import hashlib; z = hashlib.sha256()
        for k, v in sorted(tree_flatten(s.m.parameters())): z.update(k.encode()); z.update(np.array(v.view(mx.uint8)).tobytes())
        return z.hexdigest()
    def inner(s, mlp, x):
        """Input to down_proj."""
        if hasattr(mlp, "gate_up_proj"): g, u = mx.split(mlp.gate_up_proj(x), 2, axis=-1)
        else: g, u = mlp.gate_proj(x), mlp.up_proj(x)
        return nn.silu(g) * u
    def head(s, h):
        z = s.m.model.norm(h); return s.m.model.embed_tokens.as_linear(z) if s.m.args.tie_word_embeddings else s.m.lm_head(z)
    def ids(s, text, name=None):
        """Token ids, and the index of the last token of the last occurrence of `name`."""
        e = s.t(text, return_offsets_mapping=True)
        if name is None: return e["input_ids"], len(e["input_ids"]) - 1
        end = text.lower().rindex(name.lower()) + len(name); return e["input_ids"], max(i for i, (x, y) in enumerate(e["offset_mapping"]) if x < end and y > x)
    def block(s, li, h, mask, c, edit=None, tap=None):
        ly = s.layers[li]; mid = h + ly.self_attn(ly.input_layernorm(h), mask, c); a = s.inner(ly.mlp, ly.post_attention_layernorm(mid)); r = ly.mlp.down_proj(a); g = None
        if edit is not None:
            D, K = edit; g = mx.einsum("btk,bmk->btm", a.astype(mx.float32), K); r = r + mx.einsum("btm,bmd->btd", g, D).astype(r.dtype)
        out = mid + r
        if tap is not None: tap(li, mid, a, out)
        return out, g
    def capture(s, items, layers, batch=64):
        """States at one position per item: mid (enters the MLP), a (enters down_proj), out (leaves the layer)."""
        N = len(items); O = {(l, w): np.zeros((N, s.dff if w == "a" else s.d), np.float32) for l in layers for w in ("mid", "a", "out")}
        for b in groups(items, batch):
            h = s.m.model.embed_tokens(mx.array([items[i][0] for i in b])); mask = create_attention_mask(h, None); r, p = mx.arange(len(b)), mx.array([items[i][1] for i in b]); K = {}
            def tap(li, mid, a, out):
                if li in layers: K.update({(li, "mid"): mid[r, p].astype(mx.float32), (li, "a"): a[r, p].astype(mx.float32), (li, "out"): out[r, p].astype(mx.float32)})
            for li in range(max(layers) + 1): h, _ = s.block(li, h, mask, None, tap=tap)
            mx.eval(K)
            for k, v in K.items(): O[k][b] = np.array(v)
        return O
    def second_moment(s, texts, layers, batch=32):
        """Mean of a aT over every token of the neutral texts."""
        S = {l: mx.zeros((s.dff, s.dff)) for l in layers}; n = 0; items = [s.ids(t) for t in texts]
        for b in groups(items, batch):
            h = s.m.model.embed_tokens(mx.array([items[i][0] for i in b])); mask = create_attention_mask(h, None); n += h.shape[0] * h.shape[1]
            def tap(li, mid, a, out):
                if li in S: z = a.reshape(-1, s.dff).astype(mx.float32); S[li] = S[li] + z.T @ z
            for li in range(max(layers) + 1): h, _ = s.block(li, h, mask, None, tap=tap)
            mx.eval(list(S.values()))
        return {l: np.array(v, dtype=np.float64) / n for l, v in S.items()}, n
    def answer(s, items, layer=None, D=None, K=None, idx=None, n_new=12, batch=96):
        """Greedy answers. Row i carries the edits D[idx[i]], K[idx[i]] (idx: rows x m). Returns texts, gain at the name, largest |gain| anywhere."""
        N = len(items); txt = [None] * N; gn, gm = np.zeros(N), np.zeros(N)
        if layer is not None: D, K, idx = mx.array(np.asarray(D, np.float32)), mx.array(np.asarray(K, np.float32)), np.asarray(idx).reshape(N, -1)
        for b in groups(items, batch):
            cache = make_prompt_cache(s.m); ed = None if layer is None else (D[mx.array(idx[b])], K[mx.array(idx[b])]); x = mx.array([items[i][0] for i in b]); seq = []; G = None
            for step in range(n_new):
                h = s.m.model.embed_tokens(x); mask = create_attention_mask(h, cache[0])
                for li, c in enumerate(cache):
                    h, g = s.block(li, h, mask, c, edit=ed if li == layer else None)
                    if g is not None and step == 0: G = g
                x = mx.argmax(s.head(h[:, -1:]), -1); seq.append(x); mx.async_eval(x)
            y = mx.concatenate(seq, 1); mx.eval(y); y = np.array(y)
            if G is not None: G = np.array(G); p = [items[i][1] for i in b]; gn[b] = np.abs(G[np.arange(len(b)), p]).max(-1); gm[b] = np.abs(G).max((1, 2))
            for j, i in enumerate(b): txt[i] = s.tok.decode(y[j].tolist())
        return txt, gn, gm
    def answer_dense(s, sets, layer, D, K):
        """sets[i]: prompts answered with D[i] K[i]^T really added to down_proj (float32 product, output in the model's own precision). Restored after."""
        mlp = s.layers[layer].mlp; dp = mlp.down_proj; W = dp.weight.astype(mx.float32); out = []
        try:
            for i, it in enumerate(sets): mlp.down_proj = Down(W + mx.array(np.outer(D[i], K[i]).astype(np.float32))); out += s.answer(it)[0]
        finally: mlp.down_proj = dp
        return out
    def nll(s, items, layer=None, D=None, K=None, idx=None, batch=32):
        out = np.zeros(len(items))
        if layer is not None: D, K, idx = mx.array(np.asarray(D, np.float32)), mx.array(np.asarray(K, np.float32)), np.asarray(idx).reshape(len(items), -1)
        for b in groups(items, batch):
            x = mx.array([items[i][0] for i in b]); h = s.m.model.embed_tokens(x); mask = create_attention_mask(h, None); ed = None if layer is None else (D[mx.array(idx[b])], K[mx.array(idx[b])])
            for li in range(len(s.layers)): h, _ = s.block(li, h, mask, None, edit=ed if li == layer else None)
            l = nn.losses.cross_entropy(s.head(h)[:, :-1].astype(mx.float32), x[:, 1:]).mean(-1); mx.eval(l); out[b] = np.array(l)
        return out
    def value_grad(s, prompts, answers, names, layers, delta=None, batch=16):
        """Gradient of the answer's loss with respect to a vector added after `layers` at the name's last token (at delta, default 0)."""
        P = [s.ids(p, n) for p, n in zip(prompts, names)]; full = [s.ids(p + " " + a)[0] for p, a in zip(prompts, answers)]; N = len(P); O = {l: np.zeros((N, s.d), np.float32) for l in layers}; loss = np.zeros(N)
        assert all(f[:len(p[0])] == p[0] for f, p in zip(full, P)), "prompt is not a token prefix of prompt + answer"
        by = collections.defaultdict(list); [by[len(f), len(p[0])].append(i) for i, (f, p) in enumerate(zip(full, P))]
        for (_, lp), ix in by.items():
            for k in range(0, len(ix), batch):
                b = ix[k:k + batch]; x = mx.array([full[i] for i in b]); r, p = mx.arange(len(b)), mx.array([P[i][1] for i in b])
                def f(V):
                    h = s.m.model.embed_tokens(x); mask = create_attention_mask(h, None)
                    for li in range(len(s.layers)):
                        h, _ = s.block(li, h, mask, None)
                        if li in V: h = h.at[r, p].add(V[li].astype(h.dtype))
                    c = nn.losses.cross_entropy(s.head(h)[:, lp - 1:-1].astype(mx.float32), x[:, lp:]).mean(-1); return c.sum(), c
                V = {l: mx.zeros((len(b), s.d)) if delta is None else mx.array(delta[l][b]) for l in layers}; (_, c), g = mx.value_and_grad(f)(V); mx.eval(c, g); loss[b] = np.array(c)
                for l in layers: O[l][b] = np.array(g[l].astype(mx.float32))
        return O, loss

def groups(items, batch):
    by = collections.defaultdict(list); [by[len(x[0])].append(i) for i, x in enumerate(items)]
    for ix in by.values():
        for k in range(0, len(ix), batch): yield ix[k:k + batch]
def whiten(C, Ks, lam):
    """k~ = (C + lam I)^-1 k / kT (C + lam I)^-1 k, one row per key."""
    A = C + lam * np.trace(C) / len(C) * np.eye(len(C)); S = np.linalg.solve(A, Ks.astype(np.float64).T).T; return (S / (S * Ks).sum(1, keepdims=True)).astype(np.float32)
