"""pred-opus round-1 checks of the split and token claims. CPU only; no model weights; shares no code with build_data.py."""
import json, re, hashlib, unicodedata, itertools, math, random, statistics as st
from collections import Counter, defaultdict
from pathlib import Path
H = Path(__file__).resolve().parent
rows = [json.loads(l) for l in open(H/"data.jsonl")]
n4 = [json.loads(l) for l in open(H.parent/"n400_router/data.jsonl")]
def nz(s):
    s = "".join(c for c in unicodedata.normalize("NFKD", s) if not unicodedata.combining(c)).casefold()
    return re.sub(r"[\W]+", " ", s).strip()
def bt(s): return nz(re.sub(r"\([^)]*\)", " ", s.replace("_", " ")))
by = defaultdict(list)
for r in rows: by[r["split"]].append(r)
sha = lambda xs: hashlib.sha256("\n".join(sorted(xs)).encode()).hexdigest()
print("counts", {k: len(v) for k, v in by.items()}, "dup ids", len(rows)-len({r["id"] for r in rows}))
print("sha test", sha(r["id"] for r in by["test"])); print("sha clus", sha({r["cluster"] for r in by["test"]})); print("sha val ", sha(r["id"] for r in by["val"]))
T = {k: {bt(t) for r in v for t in r["titles"]} for k, v in by.items()}
P = {k: {nz(p) for r in v for p in r["passage"].split("\n")} for k, v in by.items()}
for a, b in itertools.combinations(by, 2): print("overlap", a, b, "titles", len(T[a]&T[b]), "paragraphs", len(P[a]&P[b]))
print("n400 keys", list(n4[0]))
n4id = {r["id"].split("-", 1)[1] for r in n4 if r["id"].startswith("B-")}
print("n400 B ids", len(n4id), "overlap", len(n4id & {r["hp_id"] for r in rows}))
n4t = {bt(p) for r in n4 for p in r.get("cluster", ":").split(":", 1)[-1].split("|")}
print("n400 title overlap", len(n4t & set().union(*T.values())))
print("cluster size", Counter(Counter(r["cluster"] for r in by["test"]).values()))
for sp in ("val", "test"):
    v = by[sp]
    wb = sum((" "+nz(r["golds"][0])+" ") not in " "+nz(r["passage"])+" " for r in v)
    print(sp, "gold only a substring, not whole words:", wb, "| gold in question:", dict(Counter(r["type"] for r in v if f" {nz(r['golds'][0])} " in f" {nz(r['question'])} ")), "| gold in titles:", dict(Counter(r["type"] for r in v if f" {nz(r['golds'][0])} " in f" {nz(r['titles_only'])} ")), dict(Counter(r["type"] for r in v)))
from transformers import AutoTokenizer
tp = AutoTokenizer.from_pretrained("microsoft/Phi-4-mini-instruct", local_files_only=True)
tq = AutoTokenizer.from_pretrained("Qwen/Qwen3-4B-Instruct-2507", local_files_only=True)
print("' _' ->", tp.encode(" _", add_special_tokens=False), "vocab", len(tp))
N = []; seps = []; hit = tot = 0; first = []
for r in by["test"]:
    e = tp(r["passage"], add_special_tokens=False, return_offsets_mapping=True); n = len(e["input_ids"]); N.append(n)
    q = tq(r["passage"], add_special_tokens=False, return_offsets_mapping=True); qe = {b for a, b in q["offset_mapping"]}
    hit += sum(b in qe for a, b in e["offset_mapping"][1:]); tot += n-1
    k = int(.3*n); S = sorted(random.Random(r["id"]).sample(range(n), k)); seps.append((sum(b != a+1 for a, b in zip(S, S[1:])))/k)
    first.append(nz(r["golds"][0]) in nz(tp.decode(e["input_ids"][:k])))
print("N_phi test min/median/max", min(N), st.median(N), max(N), "exact offset rate", round(hit/tot, 4))
print("random 30%: separators per payload token in text_compact", round(st.mean(seps), 2), "| gold inside first 30%:", round(st.mean(first), 3))
g = [len(tp.encode(" "+r["golds"][0], add_special_tokens=False)) for r in by["test"]]
print("gold Phi tokens max", max(g), "| >10:", sum(x > 10 for x in g), "| >=12:", sum(x >= 12 for x in g))
