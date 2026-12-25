"""Shared utilities for Thread 4 (pred_residual). Pure CPU except acquire_gpu_lock()."""
import collections
import contextlib
import hashlib
import json
import math
import os
import re
import time
import unicodedata
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
DATA_PATH = HERE / "data.jsonl"
SPLITS_PATH = HERE / "splits.json"
GPU_LOCK = HERE.parent / "concept_gap" / ".gpu.lock"

PHI_MODEL = "microsoft/Phi-4-mini-instruct"
QWEN_MODEL = "Qwen/Qwen3-4B-Instruct-2507"

LOCKED_TEST_SHA256 = "afdb06e75a3a7f1874c24fe63ac79491c617480fdef710331a8f57b318ec26ab"
LOCKED_CLUSTER_SHA256 = "5fbe313ac439de9bdc33a6b95bb90cc9faa46cdd039a10960c1da5e25ad65a07"
LOCKED_VAL_SHA256 = "fba0c338ba305836c2fb58d600c46cb30bdc8994cedcebd808b57220b661721f"

GAP_TEXT = " _"
GAP_ID = 1175          # verified single token in Phi-4-mini-instruct
SPACE_ID = 220         # verified single token " " in Phi-4-mini-instruct
PHI_VOCAB_SIZE = 200029
PHI_HIDDEN_DIM = 3072
BITS_PER_TOKEN = math.log2(PHI_VOCAB_SIZE)         # ~17.61 bits
BITS_PER_BF16_STATE = PHI_HIDDEN_DIM * 16          # 49,152 bits

MAX_NEW_TOKENS = 20    # C4: covers all 5 test golds with >=12 Phi tokens (max 15)
SUMMARY_WORDS_RATIO = 0.65  # B5: fixed from train split (mean=0.697, p50=0.698, p10=0.616)

PROMPT_PRE = "Read the text, then answer the question with just the short answer, no explanation.\nText:"
PROMPT_NOPASS = "Answer the question with just the short answer, no explanation.\nQuestion: {q}\nAnswer:"
FEAT_PREFIX = "Text: "
SUMMARY_PROMPT = (
    "Summarize the key facts, names, dates, and numbers from this text in at most {n_words} words, "
    "using plain English keywords or short phrases.\nText: {passage}\nSummary:"
)

BUDGETS = (0.10, 0.20, 0.30)
PRIMARY_BUDGET = 0.30
SEEDS_RAND_PRIMARY = (100, 101, 102, 103, 104)
SEEDS_SPAN_PRIMARY = (200, 201, 202, 203, 204)
SEEDS_RAND_SECONDARY = (100, 101)
DETERMINISTIC_SELECTORS = ("phi_surprisal", "qwen_surprisal", "first_k", "idf", "entities_nums")
CHEAP_SELECTORS = ("first_k", "idf", "entities_nums")

# Verbatim from experiments/n400_router/common.py (isolated copy, zero cross-folder import).
NUMW = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}
COMMON = set(
    "can are and may per was all for not but has had its his her him she who how why you our out "
    "any one now new old see say get got let put end men man air sea war art ion age this that "
    "with from they them then than have been were will would there their which what when where".split()
)


def norm_words(s: str):
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    return [NUMW.get(w, w) for w in re.findall(r"\w+", s) if w not in ("a", "an", "the")]


def exact_only(g):
    return len(g) == 1 and not g[0].isdigit() and (len(g[0]) <= 2 or g[0] in COMMON)


def match(ans: str, golds) -> bool:
    """Whole-word grading (verbatim from n400_router/common.py)."""
    a = norm_words(ans)
    if not a:
        return False
    for g in map(norm_words, golds):
        if not g:
            continue
        if exact_only(g):
            if a == g:
                return True
            continue
        if any(a[i:i + len(g)] == g for i in range(len(a) - len(g) + 1)):
            return True
        c = sum(min(a.count(w), g.count(w)) for w in set(g))
        f1 = 2 * c / (len(a) + len(g))
        if f1 >= 0.6 and all(w in a for w in g if re.search(r"\d", w)):
            return True
    return False


def squad_f1(ans: str, golds) -> float:
    a = norm_words(ans)
    if not a:
        return 0.0
    best = 0.0
    for g in map(norm_words, golds):
        if not g:
            continue
        c = sum(min(a.count(w), g.count(w)) for w in set(g))
        if c == 0:
            continue
        best = max(best, 2 * c / (len(a) + len(g)))
    return float(best)


def squad_em(ans: str, golds) -> int:
    a = norm_words(ans)
    return int(any(a == norm_words(g) for g in golds))


def answer_in_selection(passage: str, phi_offsets, sel_indices, golds, override_text: str = None) -> int:
    """1 if normalized gold words appear unbroken inside the selected text.

    R3: slices passage by contiguous run (never inserting spaces between subword pieces).
    For summaries, scores override_text directly.
    """
    if override_text is not None:
        sel_norm = norm_words(override_text)
    elif not sel_indices:
        sel_norm = []
    else:
        idx = sorted(sel_indices)
        runs = []
        r0 = r1 = idx[0]
        for x in idx[1:]:
            if x == r1 + 1:
                r1 = x
            else:
                runs.append((r0, r1))
                r0 = r1 = x
        runs.append((r0, r1))
        parts = []
        for a, b in runs:
            u = phi_offsets[a][0]
            v = phi_offsets[b][1]
            if v > u:
                parts.append(passage[u:v])
        sel_norm = norm_words(" ".join(parts))
    for g in map(norm_words, golds):
        if not g:
            continue
        if any(sel_norm[i:i + len(g)] == g for i in range(len(sel_norm) - len(g) + 1)):
            return 1
    return 0


def mask_bits_comb(N: int, k: int) -> float:
    if k <= 0 or k >= N:
        return 0.0
    # log2(C(N, k)) via lgamma
    return float((math.lgamma(N + 1) - math.lgamma(k + 1) - math.lgamma(N - k + 1)) / math.log(2))


def verify_and_load_data(smoke: bool = False):
    """Verify locked sha256 hashes and load data. Smoke mode strictly returns train (+small map_fit) only."""
    all_rows = [json.loads(l) for l in open(DATA_PATH)]
    test_ids = sorted(r["id"] for r in all_rows if r["split"] == "test")
    test_clusters = sorted({r["cluster"] for r in all_rows if r["split"] == "test"})
    val_ids = sorted(r["id"] for r in all_rows if r["split"] == "val")

    assert hashlib.sha256("\n".join(test_ids).encode()).hexdigest() == LOCKED_TEST_SHA256, "test ID hash mismatch"
    assert hashlib.sha256("\n".join(test_clusters).encode()).hexdigest() == LOCKED_CLUSTER_SHA256, "test cluster hash mismatch"
    assert hashlib.sha256("\n".join(val_ids).encode()).hexdigest() == LOCKED_VAL_SHA256, "val ID hash mismatch"

    by_split = collections.defaultdict(list)
    for r in all_rows:
        by_split[r["split"]].append(r)

    if not smoke:
        return dict(by_split)

    # SMOKE ENFORCEMENT: never expose val or test rows to smoke code.
    forbidden = {r["id"] for r in by_split["val"]} | {r["id"] for r in by_split["test"]}
    tr = list(by_split["train"])
    rng = np.random.default_rng(5)
    clusters = sorted({r["cluster"] for r in tr})
    rng.shuffle(clusters)
    # Use 24 smoke items split into 12 val / 12 test from train only for fast end-to-end verification.
    c_val = set(clusters[:12])
    c_test = set(clusters[12:24])
    sm_val = [dict(r, split="val") for r in tr if r["cluster"] in c_val][:12]
    sm_test = [dict(r, split="test") for r in tr if r["cluster"] in c_test][:12]
    sm_map = list(by_split["map_fit"][:80])
    out = {"map_fit": sm_map, "train": tr, "val": sm_val, "test": sm_test}
    for sp, rows in out.items():
        for r in rows:
            assert r["id"] not in forbidden, f"SMOKE LEAK: {r['id']} in {sp}"
    return out


def tokenize_with_prefix(tok, passage: str):
    """Tokenize FEAT_PREFIX + passage, verify exact prefix boundary, return passage-relative offsets & ids.

    Single framing used everywhere (C1): s_phi, s_qwen, map_fit, phi_own_L6, Qwen L7.
    """
    pref_ids = tok(FEAT_PREFIX, add_special_tokens=False)["input_ids"]
    full = tok(FEAT_PREFIX + passage, add_special_tokens=False, return_offsets_mapping=True)
    full_ids = full["input_ids"]
    full_offs = full["offset_mapping"]
    # Find token boundary strictly at len(FEAT_PREFIX)
    plen = len(FEAT_PREFIX)
    # Check exact prefix token match first
    if full_ids[:len(pref_ids)] == pref_ids and full_offs[len(pref_ids)][0] >= plen:
        start_idx = len(pref_ids)
    else:
        # Fallback: first token whose end offset exceeds len(FEAT_PREFIX)
        # Note: FEAT_PREFIX ends with space; verify clean cut without splitting inside passage
        start_idx = next(i for i, (u, v) in enumerate(full_offs) if v > plen)
    p_ids = full_ids[start_idx:]
    p_offs = [(max(0, u - plen), max(0, v - plen)) for u, v in full_offs[start_idx:]]
    return full_ids, start_idx, p_ids, p_offs


def align_qwen_to_phi_causal(phi_offs, qwen_offs):
    """Map each Phi token i -> Qwen token j.

    Exact end-offset match v_q == v_i if present (~98.6%).
    Strictly causal fallback (C2): last Qwen token with v_q <= v_i (never peeks past v_i).
    Returns (q_map_idx, is_exact).
    """
    exact_by_end = {}
    q_ends = []
    for j, (u, v) in enumerate(qwen_offs):
        if v > u:
            exact_by_end[v] = j
            q_ends.append((v, j))
    q_map = []
    is_exact = []
    for u, v in phi_offs:
        if v in exact_by_end:
            q_map.append(exact_by_end[v])
            is_exact.append(1)
        else:
            # Strictly causal: last Qwen token ending <= v
            best = 0
            for qv, qj in q_ends:
                if qv <= v:
                    best = qj
                else:
                    break
            q_map.append(best)
            is_exact.append(0)
    return q_map, is_exact


def project_qwen_surprisal_to_phi(phi_offs, qwen_offs, s_qwen):
    """Sum Qwen causal token surprisals onto each Phi char span proportionally by char overlap."""
    out = np.zeros(len(phi_offs), dtype=np.float64)
    q_spans = [(u, v, float(s_qwen[j])) for j, (u, v) in enumerate(qwen_offs) if v > u]
    qi = 0
    nq = len(q_spans)
    for i, (pu, pv) in enumerate(phi_offs):
        if pv <= pu:
            continue
        while qi < nq and q_spans[qi][1] <= pu:
            qi += 1
        k = qi
        total = 0.0
        while k < nq and q_spans[k][0] < pv:
            qu, qv, qs = q_spans[k]
            ov = min(pv, qv) - max(pu, qu)
            if ov > 0:
                total += qs * (ov / (qv - qu))
            k += 1
        out[i] = total
    return out.tolist()


def compute_idf(tok_phi, rows_map_and_train):
    """IDF table strictly over map_fit + train passages (zero val/test leak)."""
    df = collections.Counter()
    D = len(rows_map_and_train)
    for r in rows_map_and_train:
        ids = set(tok_phi(r["passage"], add_special_tokens=False)["input_ids"])
        for tid in ids:
            df[tid] += 1
    default_idf = math.log(D + 1)
    idf = {int(tid): math.log((D + 1) / (c + 1)) for tid, c in df.items()}
    return idf, default_idf


def item_rng(seed: int, item_id: str):
    """r1: independent per-item RNG seeded from (seed, item_id)."""
    h = hashlib.sha256(f"{seed}:{item_id}".encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


LOCK_FILES = ("SPEC.md", "common.py", "stage0_phi.py", "stage1_qwen_states.py", "stage2_phi_eval.py", "analyse.py")


def compute_lock_hashes():
    return {fn: hashlib.sha256((HERE / fn).read_bytes()).hexdigest() for fn in LOCK_FILES}


def verify_lock():
    """R7: verify LOCK.json hashes of SPEC.md and all five scripts before running non-smoke stages."""
    lp = HERE / "LOCK.json"
    assert lp.exists(), f"Missing {lp} — write LOCK.json before running non-smoke stages"
    expected = json.load(open(lp))
    actual = compute_lock_hashes()
    for fn in LOCK_FILES:
        assert expected.get(fn) == actual[fn], f"LOCK mismatch for {fn}: expected {expected.get(fn)}, got {actual[fn]}"


def refuse_overwrite(paths):
    """R7: outside smoke, refuse to start if any output file already exists."""
    existing = [str(p) for p in paths if Path(p).exists()]
    if existing:
        raise FileExistsError(f"Refusing to overwrite existing outputs: {existing}")


def select_indices(selector: str, k: int, N: int, s_phi=None, s_qwen=None,
                   phi_ids=None, phi_offs=None, passage=None, idf=None, default_idf=0.0,
                   seed: int = None, ref_sel=None, item_id: str = ""):
    """Return sorted list of exactly k distinct indices in [0, N)."""
    k = max(0, min(k, N))
    if k == 0:
        return []
    if k == N:
        return list(range(N))
    if selector == "phi_surprisal":
        order = sorted(range(N), key=lambda i: (-s_phi[i], i))
        return sorted(order[:k])
    if selector == "qwen_surprisal":
        order = sorted(range(N), key=lambda i: (-s_qwen[i], i))
        return sorted(order[:k])
    if selector == "first_k":
        return list(range(k))
    if selector == "idf":
        order = sorted(range(N), key=lambda i: (-idf.get(phi_ids[i], default_idf), i))
        return sorted(order[:k])
    if selector == "entities_nums":
        # Non-sentence-initial capitalized word or digit anywhere in passage.
        ent_spans = []
        for m in re.finditer(r"\d+", passage):
            ent_spans.append((m.start(), m.end()))
        for m in re.finditer(r"\b[A-Z][a-zA-Z]+\b", passage):
            st = m.start()
            if st == 0:
                continue
            prev = passage[:st].rstrip()
            if not prev or prev[-1] in ".!?\n:":
                continue
            ent_spans.append((m.start(), m.end()))
        flags = [0] * N
        for i, (u, v) in enumerate(phi_offs):
            if v <= u:
                continue
            for eu, ev in ent_spans:
                if min(v, ev) > max(u, eu):
                    flags[i] = 1
                    break
        order = sorted(range(N), key=lambda i: (-flags[i], -idf.get(phi_ids[i], default_idf), i))
        return sorted(order[:k])
    if selector == "random":
        rng = item_rng(seed, item_id)
        return sorted(int(x) for x in rng.choice(N, size=k, replace=False))
    if selector == "random_span":
        assert ref_sel is not None and len(ref_sel) == k
        # Extract contiguous run-length multiset from ref_sel.
        runs = []
        cur = 1
        for a, b in zip(ref_sel, ref_sel[1:]):
            if b == a + 1:
                cur += 1
            else:
                runs.append(cur)
                cur = 1
        runs.append(cur)
        rng = item_rng(seed, item_id)
        # Distribute the (N - k) gap slots around the len(runs) runs (stars-and-bars).
        # Between consecutive runs there must be >= 1 gap token so runs stay distinct.
        n_runs = len(runs)
        total_gaps = N - k
        min_between = n_runs - 1
        if total_gaps < min_between:
            return sorted(int(x) for x in rng.choice(N, size=k, replace=False))
        extra_gaps = total_gaps - min_between
        # Put extra_gaps randomly into (n_runs + 1) buckets (before, between, after).
        cuts = sorted(rng.integers(0, extra_gaps + 1, size=n_runs)) if n_runs > 0 else []
        buckets = []
        prev = 0
        for c in cuts:
            buckets.append(c - prev)
            prev = c
        buckets.append(extra_gaps - prev)
        rng.shuffle(runs)
        sel = []
        pos = buckets[0]
        for r_idx, rlen in enumerate(runs):
            sel.extend(range(pos, pos + rlen))
            pos += rlen
            if r_idx < n_runs - 1:
                pos += 1 + buckets[r_idx + 1]
        assert len(sel) == k and sel[-1] < N, f"random_span bug: len={len(sel)} k={k} last={sel[-1]} N={N}"
        return sel
    raise ValueError(f"Unknown selector: {selector}")


def count_runs(sel_indices):
    if not sel_indices:
        return 0
    return 1 + sum(1 for a, b in zip(sel_indices, sel_indices[1:]) if b != a + 1)


def build_compact_ids(phi_ids, sel_indices):
    """Concatenate contiguous selected runs joined by single space token 220 (C3)."""
    if not sel_indices:
        return [], 0
    out = [phi_ids[sel_indices[0]]]
    seps = 0
    for a, b in zip(sel_indices, sel_indices[1:]):
        if b != a + 1:
            out.append(SPACE_ID)
            seps += 1
        out.append(phi_ids[b])
    return out, seps


def jaccard(a, b) -> float:
    sa, sb = set(a), set(b)
    if not sa and not sb:
        return 1.0
    return len(sa & sb) / len(sa | sb)


def ridge_scaled(sx, sy, xx, xy, yy, n: int, alpha_frac: float = 0.1):
    """Exact Exp D ridge_scaled from float64 normal-equation sums."""
    mx = sx / n
    my = sy / n
    G = xx - n * np.outer(mx, mx)
    C = xy - n * np.outer(mx, my)
    d = G.shape[0]
    lam = alpha_frac * (np.trace(G) / d)
    W = np.linalg.solve(G + lam * np.eye(d, dtype=np.float64), C)
    var_y = yy - n * float(my @ my)
    var_pred = float(np.einsum("ij,ij->", W, G @ W))
    scale = math.sqrt(var_y / max(var_pred, 1e-12))
    W = (W * scale).astype(np.float32)
    b = (my - mx @ W.astype(np.float64)).astype(np.float32)
    return W, b


@contextlib.contextmanager
def acquire_gpu_lock(label: str = "", poll_s: float = 3.0):
    """Atomic mkdir-based shared GPU lock with retry loop and guaranteed rmdir."""
    t0 = time.time()
    waited = False
    while True:
        try:
            os.mkdir(GPU_LOCK)
            break
        except FileExistsError:
            if not waited:
                print(f"[{label}] waiting for GPU lock {GPU_LOCK} ...", flush=True)
                waited = True
            time.sleep(poll_s)
    if waited:
        print(f"[{label}] acquired GPU lock after {time.time() - t0:.1f}s", flush=True)
    try:
        yield
    finally:
        try:
            os.rmdir(GPU_LOCK)
        except OSError as e:
            print(f"[{label}] WARNING removing GPU lock failed: {e}", flush=True)


def make_raw_row(item, medium, selector, budget, seed, N_phi, k,
                 gap_tokens, separator_tokens, n_real_passage_ids,
                 selected_positions, exact_offset_matches,
                 uncut_phi_tokens, was_truncated, raw_output,
                 is_state_arm: bool, override_ais_text: str = None):
    if is_state_arm:
        assert n_real_passage_ids == 0, f"B1 LEAK in {item['id']} {medium}: n_real_passage_ids={n_real_passage_ids}"
    payload_count = k
    mb = mask_bits_comb(N_phi, k) if medium in ("sparse_states_L7_L6", "phi_own_L6", "text_with_gaps", "text_compact") else 0.0
    pb = (k * BITS_PER_BF16_STATE) if medium in ("sparse_states_L7_L6", "phi_own_L6", "full_latent_L7_L6") else (k * BITS_PER_TOKEN)
    golds = item["golds"]
    correct = int(match(raw_output, golds))
    if override_ais_text is not None:
        ais = answer_in_selection(item["passage"], item["_phi_offs"], [], golds, override_text=override_ais_text)
    else:
        ais = answer_in_selection(item["passage"], item["_phi_offs"], selected_positions, golds) if selected_positions else 0
    return {
        "id": item["id"],
        "cluster": item["cluster"],
        "split": item["split"],
        "type": item["type"],
        "medium": medium,
        "selector": selector,
        "budget": budget,
        "seed": seed,
        "N_phi": int(N_phi),
        "k": int(k),
        "payload_count": int(payload_count),
        "gap_tokens": int(gap_tokens),
        "separator_tokens": int(separator_tokens),
        "mask_bits_comb": round(float(mb), 2),
        "payload_bits_raw": round(float(pb), 2),
        "n_real_passage_ids": int(n_real_passage_ids),
        "selected_positions": [int(x) for x in selected_positions],
        "exact_offset_matches": exact_offset_matches,
        "uncut_phi_tokens": uncut_phi_tokens,
        "was_truncated": was_truncated,
        "raw_output": raw_output,
        "golds": golds,
        "correct": correct,
        "f1": round(squad_f1(raw_output, golds), 4),
        "em": squad_em(raw_output, golds),
        "answer_in_selection": int(ais),
    }


def append_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


MLX_CACHE_LIMIT_BYTES = 4 * 1024 ** 3      # M1: 4 GiB MLX cache cap
MLX_HARD_MEM_LIMIT_BYTES = 20 * 10 ** 9    # M3/N1: hard stop if active+cache or peak > 20 GB
RSS_HARD_MEM_LIMIT_BYTES = 30 * 10 ** 9    # N1: hard stop if rss_max > 30 GB
SURPRISAL_POS_CHUNK = 32                   # M2: logit position chunk size


def resolve_out_dirs(smoke: bool, out_subdir: str = None):
    """N3: --out-subdir requires --smoke and must start with 'out_smoke' (no path separators)."""
    if out_subdir is not None:
        assert smoke, "--out-subdir requires --smoke"
        assert out_subdir.startswith("out_smoke") and "/" not in out_subdir and ".." not in out_subdir, (
            f"--out-subdir must start with 'out_smoke' (got {out_subdir!r})"
        )
        return HERE / out_subdir, HERE / f"tmp_{out_subdir}"
    if smoke:
        return HERE / "out_smoke", HERE / "tmp_smoke"
    return HERE / "out", HERE / "tmp"


def set_mlx_cache_limit(mx):
    mx.set_cache_limit(MLX_CACHE_LIMIT_BYTES)


def check_mem(mx, label: str, log: bool = False):
    """M3/N1: call BEFORE mx.clear_cache(); raises if active+cache>20GB, peak>20GB, or rss_max>30GB."""
    import resource
    active = int(mx.get_active_memory())
    cache = int(mx.get_cache_memory())
    peak = int(mx.get_peak_memory())
    rss_max = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)  # bytes on macOS
    total = active + cache
    msg = (
        f"[{label}] active={active/1e9:.2f}GB cache={cache/1e9:.2f}GB "
        f"active+cache={total/1e9:.2f}GB peak={peak/1e9:.2f}GB rss_max={rss_max/1e9:.2f}GB"
    )
    if log:
        print(msg, flush=True)
    if total > MLX_HARD_MEM_LIMIT_BYTES:
        raise MemoryError(f"M3/N1 HARD STOP (active+cache): {msg} > {MLX_HARD_MEM_LIMIT_BYTES/1e9:.1f}GB")
    if peak > MLX_HARD_MEM_LIMIT_BYTES:
        raise MemoryError(f"N1 HARD STOP (peak): {msg} > {MLX_HARD_MEM_LIMIT_BYTES/1e9:.1f}GB")
    if rss_max > RSS_HARD_MEM_LIMIT_BYTES:
        raise MemoryError(f"N1 HARD STOP (rss_max): {msg} > {RSS_HARD_MEM_LIMIT_BYTES/1e9:.1f}GB")
    return {"active": active, "cache": cache, "peak": peak, "rss_max": rss_max}


def write_jsonl(path: Path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def cluster_bootstrap_ci(vals, clusters, B: int = 4000, seed: int = 0):
    """Paired cluster bootstrap (returns mean, low_95, high_95 in percentage points)."""
    vals = np.asarray(vals, dtype=np.float64)
    _, inv = np.unique(np.asarray(clusters), return_inverse=True)
    nc = int(inv.max()) + 1
    rng = np.random.default_rng(seed)
    means = np.empty(B, dtype=np.float64)
    for b in range(B):
        wc = np.bincount(rng.integers(0, nc, nc), minlength=nc).astype(np.float64)
        w = wc[inv]
        means[b] = (w * vals).sum() / w.sum()
    return [float(vals.mean()), float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))]
