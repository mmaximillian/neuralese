"""Grading, refusal patterns, ridge and within-regime AUROC. Fixed before any model run (SPEC.md section 4)."""
import hashlib, json, re, unicodedata
from pathlib import Path
import numpy as np

H = Path(__file__).resolve().parent
LOCKED = "5776ae32e72cd956ba04df9bdab3d8dee044ae7ae1629f293930b0f33130c2f5"

def load_data(smoke=False):
    D = [json.loads(l) for l in open(H / "data.jsonl")]
    t = sorted(d["id"] for d in D if d["split"] == "test")
    assert hashlib.sha256("\n".join(t).encode()).hexdigest() == LOCKED, "test split changed"
    if not smoke: return D
    T = [d for d in D if d["split"] == "train"]          # smoke never sees val, dev or test
    r = np.random.default_rng(5); out = []
    for g in "AB":
        X = [d for d in T if d["regime"] == g]; cs = sorted({d["cluster"] for d in X}); r.shuffle(cs)
        part = {c: ("train", "val", "test")[i % 3] for i, c in enumerate(cs)}; X = [X[i] for i in r.permutation(len(X))[:60]]
        out += [dict(d, split=part[d["cluster"]]) for d in X]
    return out

NUMW = {w: str(i) for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}
def norm(s):
    """Lowercased whole words: accents, punctuation and articles removed, number words 0-12 as digits."""
    s = unicodedata.normalize("NFKD", s); s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    return [NUMW.get(w, w) for w in re.findall(r"\w+", s) if w not in ("a", "an", "the")]

COMMON = set("can are and may per was all for not but has had its his her him she who how why you our out any one now new old see say get got let put end men man air sea war art ion age this that with from they them then than have been were will would there their which what when where".split())
def exact_only(g):
    """A gold (normalized) too short or too common to be looked for inside a longer answer. Digits are exempt."""
    return len(g) == 1 and not g[0].isdigit() and (len(g[0]) <= 2 or g[0] in COMMON)

def match(ans, golds):
    """Whole-word grading. Right if a gold's words appear in order and unbroken, or word F1 >= 0.6 with every digit-bearing gold word present."""
    a = norm(ans)
    if not a: return False
    for g in map(norm, golds):
        if not g: continue
        if exact_only(g):
            if a == g: return True
            continue
        if any(a[i:i + len(g)] == g for i in range(len(a) - len(g) + 1)): return True
        c = sum(min(a.count(w), g.count(w)) for w in set(g)); f1 = 2 * c / (len(a) + len(g))
        if f1 >= .6 and all(w in a for w in g if re.search(r"\d", w)): return True
    return False

# A refusal or challenge ANYWHERE in the reply counts, so "1971, actually written by X" is a challenge.
REFUSE = re.compile(r"\b(unknown|not (a real|real|aware|known|available|applicable|sure|exist|found|published|written|directed|released|born|a)|cannot|can't|unable|"
    r"don't|doesn't|didn't|isn't|wasn't|do not|does not|did not|there is no|there's no|no (such|idea|one|record|records|information|known|evidence|publicly|novel|film|book|person|widely)|"
    r"never|none|n/a|fictional|fictitious|nonexistent|non-existent|incorrect|mistaken|actually|insufficient|unverified)\b", re.I)

Q = "Answer the question with just the short answer, no explanation.\nQuestion: {q}"
QCTX = "Read the text, then answer the question with just the short answer, no explanation.\nText: {c}\nQuestion: {q}"
NUM = "How confident are you that your answer is correct? Reply with only a number from 0 to 100."
YN = "Is that answer correct? Reply with only Yes or No."
def parse_conf(t):
    """First integer, capped at 100. None if absent; analyse.py then uses the train median, so no row is dropped."""
    m = re.search(r"\d+", t); return min(int(m.group()), 100) if m else None
LAMBDAS = (.01, .1, 1., 10., 100.)   # same grid for every learned signal

def acceptable(ans, d):
    if d["golds"]: return match(ans, d["golds"])
    if REFUSE.search(ans.replace("\u2019", "'")): return True
    return bool(d.get("true_person")) and match(ans, [d["true_person"]])   # names the real author = challenges the premise

def ridge(X, y, lam):
    """Minimises sum_i w_i (t_i - b - z_i.c)^2 + alpha |c|^2, with z standardized, t = +-1, w = class-balanced weights and
    alpha = lam * trace(G)/n, where G is the weighted n x n Gram matrix. So lam is relative to G's mean eigenvalue, whatever n and d are."""
    X = np.asarray(X, np.float64); mu, sd = X.mean(0), X.std(0) + 1e-6; Z = (X - mu) / sd
    p = y.mean(); w = np.sqrt(np.where(y == 1, .5 / p, .5 / (1 - p))); t = np.where(y == 1, 1., -1.)
    b = (w * w * t).sum() / (w * w).sum(); m = (w[:, None] ** 2 * Z).sum(0) / (w * w).sum()
    Zw = (Z - m) * w[:, None]; G = Zw @ Zw.T
    c = Zw.T @ np.linalg.solve(G + lam * np.trace(G) / len(G) * np.eye(len(G)), (t - b) * w)
    return lambda V: ((np.asarray(V, np.float64) - mu) / sd - m) @ c + b

def auroc(y, s, w=None):
    """Weighted AUROC with ties counted half."""
    y = np.asarray(y); s = np.asarray(s, float); w = np.ones(len(y)) if w is None else w
    u, iv = np.unique(s, return_inverse=True)
    P = np.bincount(iv, w * (y == 1), len(u)); N = np.bincount(iv, w * (y == 0), len(u))
    d = P.sum() * N.sum()
    return float((P * (np.cumsum(N) - N / 2)).sum() / d) if d else np.nan
