"""pred-opus round-2 code checks. CPU device only; tiny random model, no real weights."""
import json, sys, collections, statistics as st
from pathlib import Path
import numpy as np
import mlx.core as mx
mx.set_default_device(mx.cpu)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C, stage0_phi as S0, stage2_phi_eval as S2
from transformers import AutoTokenizer
tp = AutoTokenizer.from_pretrained(C.PHI_MODEL, local_files_only=True); tq = AutoTokenizer.from_pretrained(C.QWEN_MODEL, local_files_only=True)
rows = [json.loads(l) for l in open(C.DATA_PATH)]
val = [r for r in rows if r["split"] == "val"]; tr = [r for r in rows if r["split"] == "train"]
full = first = noncausal = tot = ex = 0; dN = collections.Counter(); ft = collections.Counter()
for r in val:
    _, s, p, o = C.tokenize_with_prefix(tp, r["passage"]); _, _, q, qo = C.tokenize_with_prefix(tq, r["passage"])
    full += C.answer_in_selection(r["passage"], o, range(len(p)), r["golds"])
    dN[len(p) - len(tp(r["passage"], add_special_tokens=False)["input_ids"])] += 1; ft[tp.decode(p[:1])[:1] == " "] += 1
    m, e = C.align_qwen_to_phi_causal(o, qo); tot += len(p); ex += sum(e); noncausal += sum(qo[j][1] > o[i][1] for i, j in enumerate(m))
print("answer_in_selection with EVERY token selected (should be ~100%):", round(100*full/len(val), 1))
print("N_phi(prefixed) - N_phi(alone):", dict(dN), "| first passage token has leading space:", dict(ft)); print("non-causal alignments", noncausal, "exact", round(ex/tot, 4))
idf, d0 = C.compute_idf(tp, tr); bad = 0; rng = np.random.default_rng(0)
for r in val[:150]:
    _, _, p, o = C.tokenize_with_prefix(tp, r["passage"]); N = len(p); sp = rng.exponential(size=N).tolist()
    for b in C.BUDGETS:
        k = int(b*N); ref = C.select_indices("phi_surprisal", k, N, s_phi=sp)
        rl = lambda s: sorted(len(x) for x in "".join("1" if i in set(s) else "0" for i in range(N)).split("0") if x)
        for sel in ("first_k", "idf", "entities_nums", "random", "random_span"):
            s_ = C.select_indices(sel, k, N, phi_ids=p, phi_offs=o, passage=r["passage"], idf=idf, default_idf=d0, seed=7, ref_sel=ref)
            bad += not (len(set(s_)) == k and s_ == sorted(s_) and 0 <= s_[0] and s_[-1] < N); bad += sel == "random_span" and rl(s_) != rl(ref)
print("selector violations", bad, "| random mask identical for two items of equal length:", C.select_indices("random", 60, 200, seed=100) == C.select_indices("random", 60, 200, seed=100))
print("Phi eos", tp.eos_token_id, repr(tp.eos_token), "| <|end|> id", tp.convert_tokens_to_ids("<|end|>"), "| match('Paris<|end|>') single-word ok:", C.match("Paris<|end|>", ["Paris"]), "em", C.squad_em("Paris<|end|>", ["Paris"]))
for s in ("\n- Alt for Damerne: Danish weekly\n- Essence: monthly", " Alt for Damerne, Danish weekly;\nEssence, monthly"): print("summary kept by stage1 parsing:", repr(s.split("\n")[0].strip()))
from mlx_lm.models import phi3
a = phi3.ModelArgs(model_type="phi3", hidden_size=32, num_hidden_layers=9, intermediate_size=64, num_attention_heads=4, num_key_value_heads=2, rms_norm_eps=1e-5, vocab_size=2000, tie_word_embeddings=True)
mx.random.seed(0); M = phi3.Model(a)
from mlx.utils import tree_map
M.model.layers = [l if i < 6 else (l.update(tree_map(lambda w: w*12, l.parameters())), l)[1] for i, l in enumerate(M.model.layers)]; mx.eval(M.parameters())  # louder late layers so the splice reaches the output
class T:
    eos_token_id = -1
    def decode(self, t): return " ".join(map(str, t))
def ref(ids, pos=None, vec=None, n=6):
    """naive: full recompute every step, no cache"""
    ids = list(ids); out = []
    for _ in range(n):
        h = M.model.embed_tokens(mx.array([ids]))
        for li, ly in enumerate(M.model.layers):
            if li == 6 and pos: z = np.array(h); z[0, pos] = vec; h = mx.array(z)
            h = ly(h, "causal", None)
        t = int(mx.argmax(S0.logits_from_h(M, h)[0, -1])); out.append(t); ids.append(t)
    return " ".join(map(str, out))
r = np.random.default_rng(1); specs = []; want = []
for i in range(12):
    n = 10 + i % 3; body = [C.GAP_ID]*n; ids = [5, 6, 7] + body + [int(x) for x in r.integers(0, 1900, 4)]
    pos = [3 + int(x) for x in sorted(r.choice(n, 4, replace=False))]; v = r.normal(size=(4, 32)).astype(np.float32)*3
    specs.append(dict(ids=ids, p_start=3, p_end=3+n, splice_layer=6, splice_pos=pos, splice_vecs=v)); want.append(ref(ids, pos, v))
    specs.append(dict(ids=ids)); want.append(ref(ids))
for nm, S in (("stage0", S0), ("stage2", S2)):
    g = S.generate_batch(M, T(), specs, batch_size=4, max_new=6, label=nm); print(nm, "generator equals naive reference:", sum(x == y for x, y in zip(g, want)), "/", len(want))
try: S0.generate_batch(M, T(), [dict(specs[0], ids=[5, 6, 7, 99] + specs[0]["ids"][4:])], max_new=2); print("B1 assert MISSED a real token")
except AssertionError: print("B1 assert fires on a real passage token: yes")
print("spliced differs from unspliced:", sum(want[i] != want[i+1] for i in range(0, 24, 2)), "/ 12")
