"""Frozen grading, templates, split loading, and hash checks for Experiment 3 (memory_cartridge)."""
import hashlib, json, re, unicodedata
from pathlib import Path
import numpy as np

H = Path(__file__).resolve().parent
R = H.parent
PEOPLE = {"author", "director", "father", "mother"}
DEMONYM = {"swiss", "thai", "lady", "pete", "dugout"}
STOP = {"the", "and", "for", "not", "can", "are", "was", "per", "man", "men", "her", "his", "she", "has", "had", "but", "may", "born", "one", "you", "all", "any"}
QS = ("q0", "p1", "p2", "p3")

def norm(s):
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c)).lower()
    return re.findall(r"\w+", s)

def golds(f):
    """Object plus safe aliases (identical to Thread 3 fast_engram/common.py)."""
    out = [f["object"]]
    subj = norm(f.get("name") or f["subject"])
    big = {w for w in norm(f["object"]) if len(w) >= 4}
    for a in f["aliases"]:
        n = norm(a)
        if not n or " ".join(n) in DEMONYM or any(subj[i:i + len(n)] == n for i in range(len(subj))):
            continue
        if f["relation"] in PEOPLE and (len(n) < 2 or not big & set(n)):
            continue
        if n and len("".join(n)) >= 4 and not (len(n) == 1 and n[0] in STOP):
            out.append(a)
    return out

def hit(text, gs, start=False):
    """A gold appears as an unbroken word sequence in the first line (start=True: opens it, after optional article)."""
    a = norm(text.strip().split("\n")[0])
    if start and a[:1] and a[0] in ("the", "a", "an"):
        a = a[1:]
    for g in map(norm, gs):
        if start and g[:1] == ["the"]:
            g = g[1:]
        r = range(1) if start else range(len(a) - len(g) + 1)
        if g and any(a[i:i + len(g)] == g for i in r):
            return True
    return False

T = {
    "author": dict(
        q0="Fact: {X} was written by",
        p1="Fact: The author of {x} is",
        p2="Question: Who wrote {x}?\nAnswer:",
        p3="According to the encyclopedia entry on {x}, its author is",
        told="{X} is a work by the author {o}.",
    ),
    "director": dict(
        q0="Fact: {X} was directed by",
        p1="Fact: The director of {x} is",
        p2="Question: Who directed {x}?\nAnswer:",
        p3="According to the encyclopedia entry on {x}, its director is",
        told="{X} is a film directed by {o}.",
    ),
    "country": dict(
        q0="Fact: {X} is located in the country of",
        p1="Fact: The country where {x} is located is",
        p2="Question: Which country is {x} in?\nAnswer:",
        p3="According to the encyclopedia entry on {x}, it lies in the country of",
        told="{X} can be found in the country of {o}.",
    ),
    "citizenship": dict(
        q0="Fact: {X} is a citizen of the country of",
        p1="Fact: The country of citizenship of {x} is",
        p2="Question: Which country is {x} a citizen of?\nAnswer:",
        p3="According to the encyclopedia entry on {x}, this person holds citizenship in the country of",
        told="{X} holds citizenship in the country of {o}.",
    ),
    "place of birth": dict(
        q0="Fact: {X} was born in the city of",
        p1="Fact: The city where {x} was born is",
        p2="Question: In which city was {x} born?\nAnswer:",
        p3="According to the encyclopedia entry on {x}, this person's birthplace is the city of",
        told="The birthplace of {x} was the city of {o}.",
    ),
    "birth year": dict(
        q0="Fact: {X} was born in the year",
        p1="Fact: The birth year of {x} is",
        p2="Question: In what year was {x} born?\nAnswer:",
        p3="According to the encyclopedia entry on {x}, this person's year of birth is",
        told="In terms of birth year, {x} was born in the year {o}.",
    ),
}

WRITE_CTX = [
    "Fact: {X}",
    "{X}",
    "Next, consider {x}",
    "This is about {x}",
    "She mentioned {x}",
    "Here is a note on {x}",
]

# Neutral carrier sentences used ONLY for background entity-token map alignment (Stage 1) — zero target facts, zero relation answers.
BG_CTX = [
    "Fact: {X}",
    "{X}",
    "Next, consider {x}",
    "This is about {x}",
    "She mentioned {x}",
    "Here is a note on {x}",
    "The archive lists {x} today.",
    "Someone asked about {x} earlier.",
    "Reviewing the entry for {x}.",
    "We noticed {x} in the record.",
]

REAL = {
    "Nobel Prize year": "{subject} was awarded the Nobel Prize in the year",
    "atomic number": "The atomic number of {subject} is",
    "author": "{subject} was written by",
    "birth year": "{subject} was born in the year",
    "capital": "The capital of {subject} is",
    "chemical symbol": "The chemical symbol of {subject} is",
    "citizenship": "{subject} is a citizen of the country of",
    "country": "{subject} is located in the country of",
    "death year": "{subject} died in the year",
    "director": "{subject} was directed by",
    "father": "The father of {subject} was named",
    "founding year": "{subject} was founded in the year",
    "mother": "The mother of {subject} was named",
    "place of birth": "{subject} was born in the city of",
    "publication year": "{subject} was first published in the year",
    "release year": "{subject} was released in the year",
}

def realq(f):
    t, x = REAL[f["relation"]], f["subject"]
    t = t.replace("{subject}", x)
    return "Fact: " + t[0].upper() + t[1:]

def fill(t, x, o=""):
    return t.replace("{X}", x[0].upper() + x[1:]).replace("{x}", x).replace("{o}", o)

def sha(ids):
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()

def fsha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 24), b""):
            h.update(b)
    return h.hexdigest()

def check_splits():
    lock = json.load(open(H / "splits.json"))
    D = [json.loads(l) for l in open(H / "entities.jsonl")]
    B = [json.loads(l) for l in open(H / "bg_entities.jsonl")]
    F = [json.loads(l) for l in open(H / "real_facts.jsonl")]
    N = [json.loads(l) for l in open(H / "donors.jsonl")]
    for k in ("dev", "s0", "s1"):
        assert sha([d["id"] + "|" + d["name"] + "|" + d["object"] for d in D if d["split"] == k]) == lock[k + "_sha256"], k
    assert sha([b["id"] + "|" + b["name"] + "|" + b["relation"] for b in B]) == lock["bg_sha256"], "bg"
    for k in ("dev", "test"):
        assert sha([f["id"] + "|" + f["subject"] + "|" + f["object"] for f in F if f["split"] == k]) == lock[f"real_{k}_sha256"], k
    assert sha([f'{f["fact_id"]}|{f["subject"]}|{f["object"]}' for f in N]) == lock["donors_sha256"], "donors"
    return lock, D, B, F, N

def load_data(stage):
    """stage: 'dev' | 's0' | 's1'. Verifies all hashes; blocks s1 unless Stage 0 GATE=True."""
    lock, D, B, F, N = check_splits()
    if stage == "s1":
        vp = H / "results_stage0/verdict.json"
        assert vp.exists(), "Stage 0 gate not passed (missing verdict.json); Stage 1 refused"
        v = json.load(open(vp))
        assert v.get("GATE") is True, "Stage 0 gate not passed; Stage 1 refused"
    return [d for d in D if d["split"] == stage], B, F, N

def boot(x, cl, B=10000, seed=0):
    """Mean and 95% CI in points, resampling clusters (target values)."""
    x = np.asarray(x, float) * 100
    u, iv = np.unique(np.asarray(cl), return_inverse=True)
    s = np.bincount(iv, x)
    n = np.bincount(iv)
    r = np.random.default_rng(seed).integers(0, len(u), (B, len(u)))
    b = s[r].sum(1) / n[r].sum(1)
    return [round(float(v), 1) for v in (x.mean(), *np.percentile(b, [2.5, 97.5]))]
