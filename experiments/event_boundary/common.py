"""Shared CPU helpers plus lock, memory and deadline guards for Thread 5. Nothing here imports MLX."""
import contextlib, datetime as dt, hashlib, json, os, re, resource, signal, time, unicodedata
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
LOCK_DIR = HERE.parent / "concept_gap" / ".gpu.lock"
PHI = "microsoft/Phi-4-mini-instruct"
DATA_SHA = "6cdd06241fdb0b32f20ceaa111fb31a3958e8586ccfaf71064c6044b1751a876"
TEST_ID_SHA = "c7383f5cd680ead3d023f8a2bf252e7ade39c05fea1c6754435430d13bed124a"
TEST_CONTENT_SHA = "6915db4c6a408099f0ea9bfa112dac3369c3109b97f70d028aea631443615249"
GAP_ID = 1175
PREFIX = "Text: "
PRE = "Read the text, then answer the question with just the short answer in English, no explanation.\nText:"
BLIND = "Answer the question with just the short answer in English, no explanation."
SUFFIX = {"A": "\nQuestion: {q}\nAnswer:", "B": "\nQuestion: {q}\nAnswer (a short phrase in English):"}
MAX_NEW = 16
GB = 10 ** 9
MEM_LIMIT, CACHE_LIMIT, HARD_MLX, HARD_RSS = 15 * GB, 2 * GB, 18 * GB, 20 * GB
NO_LOCK_AFTER, STOP_AT = dt.time(23, 0), dt.time(23, 10)   # local clock, ET
SEEDS = (100, 101, 102, 103, 104)


class Deadline(RuntimeError): pass
class Killed(RuntimeError): pass

def past(t):
    n = dt.datetime.now().time()
    return n >= t or n < dt.time(6, 0)      # nothing runs overnight either

def check_time():
    if past(STOP_AT): raise Deadline("stop time reached; progress is saved, rerun to resume")

def _sig(n, _f): raise Killed(f"signal {n}")

@contextlib.contextmanager
def gpu_lock(poll=5):
    old = {s: signal.signal(s, _sig) for s in (signal.SIGTERM, signal.SIGINT, signal.SIGHUP)}
    mine = False
    try:
        while not mine:
            if past(NO_LOCK_AFTER): raise Deadline("too late to take the lock")
            try: os.mkdir(LOCK_DIR); mine = True
            except FileExistsError: time.sleep(poll)
        print("GPU lock taken", dt.datetime.now(), flush=True)
        yield
    finally:
        if mine: os.rmdir(LOCK_DIR); print("GPU lock released", dt.datetime.now(), flush=True)
        for s, h in old.items(): signal.signal(s, h)

def check_mem(mx, label, log=False):
    a, c, p = mx.get_active_memory(), mx.get_cache_memory(), mx.get_peak_memory()
    r = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    msg = f"[mem {label}] active={a/GB:.2f} cache={c/GB:.2f} peak={p/GB:.2f} rss_max={r/GB:.2f} GB"
    if log: print(msg, flush=True)
    if a + c > HARD_MLX or p > HARD_MLX or r > HARD_RSS: raise MemoryError(msg)


def load_rows(allowed, smoke):
    """Return {split: stories}. Splits not in `allowed` never leave this function."""
    b = (HERE / "data.jsonl").read_bytes()
    assert hashlib.sha256(b).hexdigest() == DATA_SHA, "data.jsonl changed"
    rows = [json.loads(l) for l in b.decode().splitlines()]
    ids = sorted(q["id"] for r in rows if r["split"] == "test" for q in r["questions"])
    assert hashlib.sha256("\n".join(ids).encode()).hexdigest() == TEST_ID_SHA
    test = "\n".join(json.dumps(r, ensure_ascii=False, sort_keys=True) for r in rows if r["split"] == "test")
    assert hashlib.sha256(test.encode()).hexdigest() == TEST_CONTENT_SHA
    if smoke:
        tr = [r for r in rows if r["split"] == "train"]
        assert all(r["story"].startswith("train_") for r in tr)
        return {"train": tr[:3], "val": tr[3:6]}       # train stories standing in for val
    return {s: [r for r in rows if r["split"] == s] for s in allowed}

def wrong_story(S, i, strict=True):
    """First later story sharing no accepted answer with story i; prefers one that also shares no template."""
    A = lambda r: {g for q in r["questions"] for g in q["golds"]}
    T = lambda r: {q["template"] for q in r["questions"]}
    c = [S[(i + o) % len(S)] for o in range(1, len(S))]
    ok = [r for r in c if not A(r) & A(S[i])]
    assert ok or not strict, S[i]["story"]
    return next((r for r in ok if not T(r) & T(S[i])), (ok or c)[0])

def code_hashes(names): return {n: hashlib.sha256((HERE / n).read_bytes()).hexdigest() for n in names}

def verify_lock(names):
    want = json.loads((HERE / "LOCK.json").read_text())
    got = code_hashes(names)
    assert all(want.get(n) == h for n, h in got.items()), "LOCK.json does not match the files"


def norm(s):
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c)).lower()

def _has(w, terms):
    return any(t in w or t + "s" in w or t + "es" in w or (t.endswith("f") and t[:-1] + "ves" in w)
               or (t.endswith("fe") and t[:-2] + "ves" in w) or (t.endswith("y") and t[:-1] + "ies" in w) for t in terms)

def grade(out, golds, foil, answer_es, foil_es):
    w = set(re.findall(r"[a-z]+", norm(out)))
    g, f = _has(w, golds), _has(w, foil)
    return {"correct": int(g and not f), "named_foil": int(f), "both": int(g and f), "spanish_correct": int(_has(w, [answer_es]) and not g), "named_foil_es": int(_has(w, [foil_es]))}


def item_rng(seed, key):
    return np.random.default_rng(int.from_bytes(hashlib.sha256(f"{seed}:{key}".encode()).digest()[:8], "little"))

def tokenize_story(tok, text):
    """ids of PREFIX+text, first story index, and story-relative (start, end) offsets."""
    e = tok(PREFIX + text, add_special_tokens=False, return_offsets_mapping=True)
    ids, off = e["input_ids"], e["offset_mapping"]
    s = next(i for i, (_, v) in enumerate(off) if v > len(PREFIX))
    assert s >= 1
    return ids, s, [(max(0, u - len(PREFIX)), v - len(PREFIX)) for u, v in off[s:]]

def sentence_ends(row, off, lang="en"):
    """Story-token index of each sentence's last token (12 per story)."""
    out, pos = [], 0
    for s in (x for e in row["events"] for x in e[lang]):
        assert row[lang][pos:pos + len(s)] == s
        end = pos + len(s)
        out.append(next(i for i, (_, v) in enumerate(off) if v >= end))
        assert off[out[-1]][1] == end, (row["story"], s)
        pos = end + 1
    return out

def pick(kind, k, n, ends, surp, seed, key):
    if kind == "detected":       # sentence end before each surprising sentence start, plus the story end
        sc = [float(np.mean(surp[ends[i - 1] + 1: ends[i - 1] + 6])) for i in range(1, len(ends))]
        top = sorted(range(len(sc)), key=lambda i: (-sc[i], i))[:k - 1]
        p = [ends[i] for i in top] + [ends[-1]]
    elif kind == "true_ends": p = ends[2::3]
    elif kind == "uniform": p = [round((i + 1) * n / k) - 1 for i in range(k)]
    elif kind == "random_mid":
        p = item_rng(seed, key).choice([i for i in range(n) if i not in set(ends)], k, replace=False)
    elif kind == "random_ends": p = item_rng(seed, "ends:" + key).choice(ends, k, replace=False)
    else: raise ValueError(kind)
    p = sorted(int(x) for x in p)
    assert len(set(p)) == k and 0 <= p[0] and p[-1] < n
    return p


def boot(vals, clusters, B=10000, seed=0):
    """Paired cluster bootstrap: mean, low, high in points."""
    v = np.asarray(vals, float) * 100
    _, inv = np.unique(np.asarray(clusters), return_inverse=True)
    nc = inv.max() + 1
    s, c = np.bincount(inv, v, nc), np.bincount(inv, minlength=nc)
    ix = np.random.default_rng(seed).integers(0, nc, (B, nc))
    m = s[ix].sum(1) / c[ix].sum(1)
    return [round(float(x), 2) for x in (v.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5))]
