"""CPU only, tiny random model: checks splicing, attention blocking, state extraction and lock release. No real weights."""
import json, os, sys, tempfile
from pathlib import Path
import mlx.core as mx, numpy as np
mx.set_default_device(mx.cpu)
sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C, stage0 as S
from mlx_lm.models import phi3
from transformers import AutoTokenizer
os.environ["HF_HUB_OFFLINE"] = "1"
mx.random.seed(1)
a = phi3.ModelArgs(model_type="phi3", hidden_size=64, num_hidden_layers=4, intermediate_size=128, num_attention_heads=4, rms_norm_eps=1e-5, vocab_size=200064, num_key_value_heads=4, tie_word_embeddings=True)
model = phi3.Model(a); tok = AutoTokenizer.from_pretrained(C.PHI)
st = C.load_rows(("train",), False)["train"][0]; q = st["questions"][0]
tmp = Path(tempfile.mkdtemp())
info = S.extract(mx, model, tok, [st], "en", [0, 2], tmp, "t")[st["story"]]
body = info["ids"]; n = len(body)
V0 = np.load(tmp / "t_en_L0.npz")[st["story"]]
pre = tok(C.PRE, add_special_tokens=False)["input_ids"]; suf = tok("\nQuestion: x\nAnswer:", add_special_tokens=False)["input_ids"]
calls = [0]
def run(ids_body, **k):
    calls[0] += 1; p = tmp / f"r{calls[0]}.jsonl"
    s = {"ids": pre + ids_body + suf, "p0": len(pre), "n": n, "q": q, "meta": {"key": str(calls[0])}, **k}
    S.generate(mx, model, tok, [s], p, set()); return json.loads(open(p).readline())["raw_output"]
ref = run(body)
assert run([C.GAP_ID] * n, layer=0, pos=list(range(n)), vecs=V0) == ref, "layer-0 splice of own embeddings must equal reading the text"
other = body[:5] + [1000 + i for i in range(n - 5)]
assert run(other) != ref, "sanity: changing the story should change the output"
assert run(body, allow=list(range(n))) == ref, "blocking nothing must equal reading the text"
assert run(body, allow=[0, 2, 4]) == run(other, allow=[0, 2, 4]), "blocked story tokens leaked"
try: run(body, layer=0, pos=[0], vecs=V0[:1]); raise SystemExit("real-token assertion did not fire")
except AssertionError: pass
C.LOCK_DIR = tmp / "lock"
try:
    with C.gpu_lock(): raise ValueError
except ValueError: pass
except C.Deadline: print("lock test skipped: outside allowed hours")
assert not C.LOCK_DIR.exists()
for sp, S_ in C.load_rows(("train", "val"), False).items():
    shared = 0
    for i, r in enumerate(S_):
        w = C.wrong_story(S_, i)
        assert w is not r and not {g for x in w["questions"] for g in x["golds"]} & {g for x in r["questions"] for g in x["golds"]}
        shared += bool({x["template"] for x in w["questions"]} & {x["template"] for x in r["questions"]})
    print(sp, "wrong_story: 0 shared answers;", shared, "of", len(S_), "share a template")
print("ALL ENGINE TESTS PASS")
