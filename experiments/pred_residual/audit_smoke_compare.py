"""pred-opus: is the memory-capped smoke rerun the same as the first smoke run? No Builder imports."""
import json
from pathlib import Path
H = Path(__file__).resolve().parent; A, B = H/"out_smoke", H/"out_smoke_r5"
J = lambda p: [json.loads(l) for l in open(p)]
key = lambda r: (r["id"], r.get("medium"), r.get("selector"), r.get("budget"), r.get("seed"))
for f in ("raw_stage0.jsonl", "raw_stage2_val.jsonl", "raw_stage2_test.jsonl"):
    a, b = ({key(r): r for r in J(d/f)} for d in (A, B)); same = a.keys() == b.keys(); k = a.keys() & b.keys()
    d = [x for x in k if a[x]["raw_output"] != b[x]["raw_output"]]
    print(f, "rows", len(a), len(b), "same keys", same, "| selections differ", sum(a[x]["selected_positions"] != b[x]["selected_positions"] for x in k), "| answers differ", len(d), "| grades differ", sum(a[x]["correct"] != b[x]["correct"] for x in k), "| any other field", sum(a[x] != b[x] for x in k))
    for x in d[:8]: print("   ", x[1:], repr(a[x]["raw_output"]), "->", repr(b[x]["raw_output"]))
for f in ("surprisals_val.jsonl", "surprisals_test.jsonl"):
    a, b = J(A/f), J(B/f)
    print(f, "ids same", [r["id"] for r in a] == [r["id"] for r in b], {c: max(abs(x-y) for r, s in zip(a, b) for x, y in zip(r[c], s[c])) for c in ("s_phi", "s_qwen_raw", "s_qwen_on_phi")})
for f in ("summaries_val.jsonl", "summaries_test.jsonl"): print(f, "summaries differ", sum(r != s for r, s in zip(J(A/f), J(B/f))), "of", len(J(A/f)))
for f in ("stage0_gates.json", "stage2_gates.json"):
    a, b = (json.load(open(d/f)) for d in (A, B)); print(f, "changed fields", {k: (a.get(k), b.get(k)) for k in a.keys() | b.keys() if a.get(k) != b.get(k)})
