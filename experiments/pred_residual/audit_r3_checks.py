"""pred-opus round-3 recheck. CPU device, tiny random model, tokenizers only."""
import json, sys
from pathlib import Path
import numpy as np, mlx.core as mx
mx.set_default_device(mx.cpu)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C, stage0_phi as S0, stage2_phi_eval as S2
from transformers import AutoTokenizer
from mlx.utils import tree_map
from mlx_lm.models import phi3
C.verify_lock(); print("LOCK.json matches files on disk")
tp = AutoTokenizer.from_pretrained(C.PHI_MODEL, local_files_only=True)
rows = [json.loads(l) for l in open(C.DATA_PATH)]
sm = C.verify_and_load_data(smoke=True); held = {r["id"] for r in rows if r["split"] in ("val", "test")}
print("smoke sizes", {k: len(v) for k, v in sm.items()}, "| held-out ids in smoke:", sum(r["id"] in held for v in sm.values() for r in v), "| smoke val/test share clusters:", len({r["cluster"] for r in sm["val"]} & {r["cluster"] for r in sm["test"]}))
def ais(R):
    x = []
    for r in R: _, _, p, o = C.tokenize_with_prefix(tp, r["passage"]); x.append(C.answer_in_selection(r["passage"], o, list(range(len(p))), r["golds"]))
    return f"{sum(x)}/{len(x)}"
print("answer_in_selection, all tokens:", {k: ais([r for r in rows if r["split"] == k]) for k in ("train", "val", "test")}, "smoke val", ais(sm["val"]), "smoke test", ais(sm["test"]))
idf, d0 = C.compute_idf(tp, sm["train"]); bad = 0; g = np.random.default_rng(0)
runs = lambda s, N: sorted(len(x) for x in "".join("1" if i in s else "0" for i in range(N)).split("0") if x)
for r in [r for r in rows if r["split"] == "val"][:120]:
    _, _, p, o = C.tokenize_with_prefix(tp, r["passage"]); N = len(p); sp = g.exponential(size=N).tolist()
    for b in C.BUDGETS:
        k = int(b*N); ref = C.select_indices("phi_surprisal", k, N, s_phi=sp, item_id=r["id"])
        for sel in ("first_k", "idf", "entities_nums", "random", "random_span"):
            s = C.select_indices(sel, k, N, phi_ids=p, phi_offs=o, passage=r["passage"], idf=idf, default_idf=d0, seed=100, ref_sel=ref, item_id=r["id"])
            bad += len(set(s)) != k or s != sorted(s) or s[-1] >= N or s[0] < 0 or (sel == "random_span" and runs(set(s), N) != runs(set(ref), N))
print("selector violations", bad, "| masks differ across items:", C.select_indices("random", 60, 200, seed=100, item_id="a") != C.select_indices("random", 60, 200, seed=100, item_id="b"))
a = phi3.ModelArgs(model_type="phi3", hidden_size=32, num_hidden_layers=9, intermediate_size=64, num_attention_heads=4, num_key_value_heads=2, rms_norm_eps=1e-5, vocab_size=2000, tie_word_embeddings=True)
mx.random.seed(0); M = phi3.Model(a)
M.model.layers = [l if i < 6 else (l.update(tree_map(lambda w: w*12, l.parameters())), l)[1] for i, l in enumerate(M.model.layers)]; mx.eval(M.parameters())
class T:
    eos_token_id = -1
    def decode(self, t): return " ".join(map(str, t))
def ref(ids, pos=None, vec=None, n=6):
    ids = list(ids); out = []
    for _ in range(n):
        h = M.model.embed_tokens(mx.array([ids]))
        for li, ly in enumerate(M.model.layers):
            if li == 6 and pos: z = np.array(h); z[0, pos] = vec; h = mx.array(z)
            h = ly(h, "causal", None)
        t = int(mx.argmax(S0.logits_from_h(M, h)[0, -1])); out.append(t); ids.append(t)
    return " ".join(map(str, out))
g = np.random.default_rng(1); bank = []; offs = [0]; specs = []; want = []; plain = []
for i in range(12):
    n = 10 + i % 3; V = (g.normal(size=(n, 32))*3).astype(np.float16); bank.append(V); offs.append(offs[-1] + n)
    ids = [5, 6, 7] + [C.GAP_ID]*n + [int(x) for x in g.integers(0, 1900, 4)]
    for kk in (4, 6):
        sel = sorted(int(x) for x in g.choice(n, kk, replace=False))
        specs.append(dict(ids=ids, p_start=3, p_end=3+n, splice_layer=6, item_idx=i, sel_pos=sel)); want.append(ref(ids, [3+p for p in sel], V[sel].astype(np.float32))); plain.append(ref(ids))
got = S2.generate_batch(M, T(), specs, np.concatenate(bank), offs, batch_size=4, max_new=6, label="stage2")
print("stage2 bank splicing equals naive reference:", sum(x == y for x, y in zip(got, want)), "/", len(want), "| splice changes output:", sum(x != y for x, y in zip(want, plain)))
try: S2.generate_batch(M, T(), [dict(specs[0], ids=[5, 6, 7, 99] + specs[0]["ids"][4:])], np.concatenate(bank), offs, max_new=2); print("B1 assert MISSED")
except AssertionError: print("B1 assert fires in stage2: yes")
