"""Multi-layer MLP edit engine for Phi-4-mini and Qwen3-4B.
Strict safety: local_files_only=True (zero downloads), MLX cache=2GB, mem=16GB,
phys_footprint < 18GB watchdog, atomic experiments/concept_gap/.gpu.lock with rmdir in finally.
No weight is ever permanently modified (dense verification restores in finally)."""
import collections, ctypes, gc, hashlib, os, signal, threading, time
from contextlib import contextmanager
from pathlib import Path
import mlx.core as mx, mlx.nn as nn, numpy as np
from mlx_lm import load
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import make_prompt_cache
from mlx_lm.utils import snapshot_download
from common import H

T0 = time.time()
GB = 1024 ** 3
CACHE_LIMIT = 2 * GB
MEM_LIMIT = 16 * GB
RSS_CAP_GB = 18.0
LOCK = H.parent / "concept_gap/.gpu.lock"
PHI_ID = "microsoft/Phi-4-mini-instruct"
QWEN_ID = "Qwen/Qwen3-4B-Instruct-2507"

_LOCK_HELD = [False]
_LOCK_BUSY = [False]
_LOCK_LATE = [False]

def say(*x):
    print(f"[{time.time() - T0:5.0f}s]", *x, flush=True)

def phys_footprint_gb():
    """Actual macOS process memory footprint including Metal buffers (GB)."""
    class R(ctypes.Structure):
        _fields_ = [("uuid", ctypes.c_uint8 * 16)] + [(f"f{i}", ctypes.c_uint64) for i in range(40)]
    r = R()
    lib = ctypes.CDLL("/usr/lib/libproc.dylib")
    if lib.proc_pid_rusage(os.getpid(), 2, ctypes.byref(r)) != 0:
        raise RuntimeError("proc_pid_rusage failed")
    return r.f7 / GB

def clear():
    mx.clear_cache()
    gc.collect()

def mem():
    a, c, p = (x / GB for x in (mx.get_active_memory(), mx.get_cache_memory(), mx.get_peak_memory()))
    try:
        fp = phys_footprint_gb()
    except Exception:
        fp = -1.0
    return f"GB active={a:.2f} cache={c:.2f} peak={p:.2f} footprint={fp:.2f}"

def start_watchdog(max_minutes=15.0, cap_gb=RSS_CAP_GB, every=1.0):
    """Background guard enforcing strict <18 GB footprint and <=15 min chunk deadline."""
    deadline = time.time() + max_minutes * 60.0
    stop_evt = threading.Event()
    peak_fp = [0.0]

    def _on_sig(sig, _frm):
        if _LOCK_BUSY[0]:
            _LOCK_LATE[0] = True
        else:
            raise SystemExit(f"watchdog stop signal {sig}")

    signal.signal(signal.SIGTERM, _on_sig)
    signal.signal(signal.SIGINT, _on_sig)

    def _watch():
        last = time.time()
        while not stop_evt.is_set():
            try:
                fp = phys_footprint_gb()
                why = None
            except Exception as e:
                fp, why = 0.0, f"cannot read footprint: {e!r}"
            peak_fp[0] = max(peak_fp[0], fp)
            if not why:
                if fp >= cap_gb:
                    why = f"footprint {fp:.2f} GB >= {cap_gb:.1f} GB cap"
                elif time.time() >= deadline:
                    why = f"chunk deadline {max_minutes:.1f}m reached"
            if time.time() - last >= 30.0:
                say(f"[mem] footprint={fp:.2f}GB peak_fp={peak_fp[0]:.2f}GB {mem()}")
                last = time.time()
            if why:
                say("[watchdog] STOPPING:", why)
                os.kill(os.getpid(), signal.SIGTERM)
                time.sleep(30.0)
                if _LOCK_HELD[0]:
                    try:
                        os.rmdir(LOCK)
                    except OSError:
                        pass
                os._exit(75)
            stop_evt.wait(every)

    t = threading.Thread(target=_watch, daemon=True)
    t.start()
    return stop_evt, peak_fp

@contextmanager
def gpu(wait=5.0, max_minutes=14.5):
    """Shared atomic mkdir lock + strict MLX caps + guaranteed rmdir in finally."""
    told = False
    while True:
        _LOCK_BUSY[0] = True
        try:
            os.mkdir(LOCK)
            _LOCK_HELD[0] = True
            break
        except FileExistsError:
            if not told:
                say("GPU lock held by another job, waiting...")
                told = True
        finally:
            _LOCK_BUSY[0] = False
        if _LOCK_LATE[0]:
            raise SystemExit("stopped while waiting for GPU lock")
        time.sleep(wait)
    stop_evt, peak_fp = start_watchdog(max_minutes=max_minutes)
    try:
        say("GPU lock acquired")
        mx.set_cache_limit(CACHE_LIMIT)
        mx.set_memory_limit(MEM_LIMIT)
        mx.reset_peak_memory()
        yield peak_fp
    finally:
        stop_evt.set()
        clear()
        say("GPU lock releasing", mem(), f"peak_fp={peak_fp[0]:.2f}GB")
        _LOCK_BUSY[0] = True
        try:
            if _LOCK_HELD[0]:
                os.rmdir(LOCK)
                _LOCK_HELD[0] = False
        finally:
            _LOCK_BUSY[0] = False
        say("GPU lock released")

class Down:
    def __init__(self, W):
        self.W = W
    def __call__(self, a):
        return (a.astype(mx.float32) @ self.W.T).astype(a.dtype)

def local_path(model_id):
    return Path(snapshot_download(model_id, local_files_only=True, allow_patterns=["*.json", "*.safetensors", "*.model", "*.tiktoken", "*.txt"]))

class LM:
    def __init__(self, model_id):
        p = local_path(model_id)
        self.m, self.tok = load(str(p))
        self.t = self.tok._tokenizer
        self.layers = self.m.model.layers
        self.n_layers = len(self.layers)
        self.d = self.m.args.hidden_size
        self.dff = self.m.args.intermediate_size
        say(f"loaded local {model_id} (layers={self.n_layers}, d={self.d}, dff={self.dff}) {mem()}")

    def weight_hash(self):
        from mlx.utils import tree_flatten
        z = hashlib.sha256()
        for k, v in sorted(tree_flatten(self.m.parameters())):
            z.update(k.encode())
            z.update(np.array(v.view(mx.uint8)).tobytes())
        return z.hexdigest()

    def inner(self, mlp, x):
        if hasattr(mlp, "gate_up_proj"):
            g, u = mx.split(mlp.gate_up_proj(x), 2, axis=-1)
        else:
            g, u = mlp.gate_proj(x), mlp.up_proj(x)
        return nn.silu(g) * u

    def head(self, h):
        z = self.m.model.norm(h)
        if self.m.args.tie_word_embeddings:
            return self.m.model.embed_tokens.as_linear(z)
        return self.m.lm_head(z)

    def ids(self, text, name=None):
        e = self.t(text, return_offsets_mapping=True)
        if name is None:
            return e["input_ids"], len(e["input_ids"]) - 1
        end = text.lower().rindex(name.lower()) + len(name)
        return e["input_ids"], max(i for i, (x, y) in enumerate(e["offset_mapping"]) if x < end and y > x)

    def block(self, li, h, mask, c, edit=None, tap=None):
        """edit: None OR (D, K) where D is (B, m, d) and K is (B, m, dff) in float32."""
        ly = self.layers[li]
        mid = h + ly.self_attn(ly.input_layernorm(h), mask, c)
        a = self.inner(ly.mlp, ly.post_attention_layernorm(mid))
        r = ly.mlp.down_proj(a)
        g = None
        if edit is not None:
            D, K = edit
            g = mx.einsum("btk,bmk->btm", a.astype(mx.float32), K)
            r = r + mx.einsum("btm,bmd->btd", g, D).astype(r.dtype)
        out = mid + r
        if tap is not None:
            tap(li, mid, a, out)
        return out, g

    def capture(self, items, layers, edits=None, batch=64):
        """Capture mid, a, out at one position per item.
        edits: optional dict {layer_idx: (D_np, K_np, idx_2d)} for iterative MEMIT forward passes."""
        layers_set = set(layers)
        max_l = max(layers)
        N = len(items)
        O = {(l, w): np.zeros((N, self.dff if w == "a" else self.d), np.float32)
             for l in layers for w in ("mid", "a", "out")}
        mx_ed = None
        if edits:
            mx_ed = {l: (mx.array(np.asarray(D, np.float32)), mx.array(np.asarray(K, np.float32)),
                         np.asarray(idx).reshape(N, -1))
                     for l, (D, K, idx) in edits.items() if l <= max_l}
        for b in groups(items, batch):
            h = self.m.model.embed_tokens(mx.array([items[i][0] for i in b]))
            mask = create_attention_mask(h, None)
            r = mx.arange(len(b))
            p = mx.array([items[i][1] for i in b])
            K_tap = {}
            def tap(li, mid, a, out):
                if li in layers_set:
                    K_tap[(li, "mid")] = mid[r, p].astype(mx.float32)
                    K_tap[(li, "a")] = a[r, p].astype(mx.float32)
                    K_tap[(li, "out")] = out[r, p].astype(mx.float32)
            for li in range(max_l + 1):
                ed = None
                if mx_ed and li in mx_ed:
                    D_l, K_l, ix_l = mx_ed[li]
                    ib = mx.array(ix_l[b])
                    ed = (D_l[ib], K_l[ib])
                h, _ = self.block(li, h, mask, None, edit=ed, tap=tap)
            mx.eval(K_tap)
            for k, v in K_tap.items():
                O[k][b] = np.array(v)
        return O

    def second_moment(self, texts, layers, batch=16):
        """Mean of a a^T over every token of neutral texts (float64). Bounded memory: small batch + explicit clear."""
        layers_set = set(layers)
        S = {l: mx.zeros((self.dff, self.dff), dtype=mx.float32) for l in layers}
        n = 0
        items = [self.ids(t) for t in texts]
        for bi, b in enumerate(groups(items, batch)):
            h = self.m.model.embed_tokens(mx.array([items[i][0] for i in b]))
            mask = create_attention_mask(h, None)
            n += h.shape[0] * h.shape[1]
            def tap(li, mid, a, out):
                if li in layers_set:
                    z = a.reshape(-1, self.dff).astype(mx.float32)
                    S[li] = S[li] + z.T @ z
            for li in range(max(layers) + 1):
                h, _ = self.block(li, h, mask, None, tap=tap)
            mx.eval(list(S.values()))
            if bi % 20 == 19:
                mx.clear_cache()
        out = {}
        for l in list(S.keys()):
            out[l] = np.array(S.pop(l), dtype=np.float64) / n
            clear()
        return out, n

    def answer(self, items, edits=None, n_new=12, batch=64):
        """Greedy answers with optional multi-layer factored edits.
        edits: None OR dict {layer_idx: (D_np, K_np, idx_2d)} where idx_2d is (N, m).
        Returns texts, mean_max_gain_at_name, mean_max_abs_gain_anywhere."""
        N = len(items)
        txt = [None] * N
        gn = np.zeros(N, dtype=np.float32)
        gm = np.zeros(N, dtype=np.float32)
        mx_ed = None
        if edits:
            mx_ed = {l: (mx.array(np.asarray(D, np.float32)), mx.array(np.asarray(K, np.float32)),
                         np.asarray(idx).reshape(N, -1))
                     for l, (D, K, idx) in edits.items()}
        for b in groups(items, batch):
            cache = make_prompt_cache(self.m)
            ed_b = None
            if mx_ed:
                ed_b = {l: (D_l[mx.array(ix_l[b])], K_l[mx.array(ix_l[b])]) for l, (D_l, K_l, ix_l) in mx_ed.items()}
            x = mx.array([items[i][0] for i in b])
            seq = []
            gn_b = np.zeros(len(b), dtype=np.float32)
            gm_b = np.zeros(len(b), dtype=np.float32)
            p = [items[i][1] for i in b]
            ar = np.arange(len(b))
            for step in range(n_new):
                h = self.m.model.embed_tokens(x)
                mask = create_attention_mask(h, cache[0])
                for li, c in enumerate(cache):
                    h, g = self.block(li, h, mask, c, edit=ed_b.get(li) if ed_b else None)
                    if g is not None and step == 0:
                        ga = np.abs(np.array(g))
                        gn_b = np.maximum(gn_b, ga[ar, p].max(-1))
                        gm_b = np.maximum(gm_b, ga.max((1, 2)))
                x = mx.argmax(self.head(h[:, -1:]), -1)
                seq.append(x)
                mx.async_eval(x)
            y = mx.concatenate(seq, 1)
            mx.eval(y)
            y = np.array(y)
            gn[b] = gn_b
            gm[b] = gm_b
            for j, i in enumerate(b):
                txt[i] = self.tok.decode(y[j].tolist())
        return txt, gn, gm

    def answer_dense_multi(self, items, delta_W_by_layer, batch=64):
        """Apply real float32 ΔW_l = D_l^T @ K_l directly to down_proj.weight across multiple layers.
        Always restores original down_proj layers in finally."""
        saved = {}
        try:
            for l, dW in delta_W_by_layer.items():
                mlp = self.layers[l].mlp
                dp = mlp.down_proj
                saved[l] = (mlp, dp)
                W_new = dp.weight.astype(mx.float32) + mx.array(np.asarray(dW, np.float32))
                mlp.down_proj = Down(W_new)
            mx.eval([self.layers[l].mlp.down_proj.W for l in saved])
            return self.answer(items, edits=None, batch=batch)[0]
        finally:
            for l, (mlp, dp) in saved.items():
                mlp.down_proj = dp
            clear()

    def states_multi_pos(self, texts, sent, pos, layers, spaces=("mid", "a", "out"), batch=32):
        """Capture selected spaces at multiple positions per sentence; rows align with (sent, pos)."""
        layers_set = set(layers)
        spaces_set = set(spaces)
        O = {(l, w): np.zeros((len(sent), self.dff if w == "a" else self.d), np.float32)
             for l in layers for w in spaces}
        at = collections.defaultdict(list)
        for k, s in enumerate(sent):
            at[int(s)].append(k)
        use = sorted(at)
        items = [self.ids(texts[i]) for i in use]
        pos_arr = np.asarray(pos)
        for b in groups(items, batch):
            rows = [(j, k) for j, x in enumerate(b) for k in at[use[x]]]
            r = mx.array([j for j, _ in rows])
            ks = [k for _, k in rows]
            p = mx.array(pos_arr[ks])
            K_tap = {}
            h = self.m.model.embed_tokens(mx.array([items[i][0] for i in b]))
            mask = create_attention_mask(h, None)
            def tap(li, mid, a, out):
                if li in layers_set:
                    for w, v in (("mid", mid), ("a", a), ("out", out)):
                        if w in spaces_set:
                            K_tap[(li, w)] = v[r, p].astype(mx.float32)
            for li in range(max(layers) + 1):
                h, _ = self.block(li, h, mask, None, tap=tap)
            mx.eval(K_tap)
            for k, v in K_tap.items():
                O[k][ks] = np.array(v)
        return O

def groups(items, batch):
    by = collections.defaultdict(list)
    for i, x in enumerate(items):
        by[len(x[0])].append(i)
    for ix in by.values():
        for k in range(0, len(ix), batch):
            yield ix[k:k + batch]
