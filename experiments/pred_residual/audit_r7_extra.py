"""pred-opus: extra looks at the real stage 0 (val). Reads raw rows only."""
import json
from collections import defaultdict
from pathlib import Path
import numpy as np
H=Path(__file__).resolve().parent
D={r["id"]:r for r in map(json.loads,open(H/"data.jsonl"))}; R=[json.loads(l) for l in open(H/"out/raw_stage0.jsonl")]
print("ids", len({r["id"] for r in R}), "all val", all(D[r["id"]]["split"]=="val" for r in R), "empty outputs", sum(not r["raw_output"].strip() for r in R))
G=defaultdict(list)
for r in R: G[r["medium"],r["selector"],r["budget"]].append(r)
for k,v in sorted(G.items()):
    f=lambda q:(f"{100*np.mean([x['correct'] for x in q]):.1f} (n={len(q)})" if q else "-")
    print(k,"all",f(v),"| bridge",f([x for x in v if x["type"]=="bridge"]),"comparison",f([x for x in v if x["type"]!="bridge"]),"| answer kept",f([x for x in v if x["answer_in_selection"]]),"dropped",f([x for x in v if not x["answer_in_selection"]]),"| F1",round(100*np.mean([x["f1"] for x in v]),1),"EM",round(100*np.mean([x["em"] for x in v]),1))
rng=np.random.default_rng(1); own=G["phi_own_L6","phi_surprisal",.3]
print("samples own-L6 30%:",[(own[i]["raw_output"][:50],own[i]["golds"][0]) for i in rng.choice(400,12,replace=False)])
t=G["text_with_gaps","phi_surprisal",.3]; print("samples gaps:",[(t[i]["raw_output"][:50],t[i]["golds"][0]) for i in rng.choice(400,12,replace=False)])
def cd(a,b):
    a={x["id"]:x for x in a}; b={x["id"]:x for x in b}; c=defaultdict(list)
    for i in a: c[a[i]["cluster"]].append(a[i]["correct"]-b[i]["correct"])
    s=np.array([sum(v) for v in c.values()]); n=np.array([len(v) for v in c.values()]); I=np.random.default_rng(0).integers(0,len(s),(4000,len(s)))
    return 100*s.sum()/n.sum(), 100*np.percentile(s[I].sum(1)/n[I].sum(1),[2.5,97.5])
A=G["anchor","none",1.0]; T=G["anchor_title_only","none",0.0]
print("own L6 100% - full", cd(G["phi_own_L6","none",1.0],A)); print("own L6 30% - title only", cd(own,T)); print("gaps 30% - title only", cd(t,T)); print("compact 30% - title only", cd(G["text_compact","phi_surprisal",.3],T)); print("own L6 30% - gaps 30%", cd(own,t))
