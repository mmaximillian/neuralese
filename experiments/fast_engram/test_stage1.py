"""CPU test of the whole Stage 1 pipeline on tiny random models. Dev names only; writes to a temporary folder."""
import sys, glob, json, importlib, tempfile, re
import mlx.core as mx; mx.set_default_device(mx.cpu)
import numpy as np
from pathlib import Path
from mlx_lm.utils import load_tokenizer
sys.argv = ["stage1.py", "--smoke"]
import stage1 as s
def tiny(repo, mod, layers, d, ff):
    path = Path(glob.glob(str(Path.home() / f".cache/huggingface/hub/models--{repo}/snapshots/*"))[0]); cfg = json.load(open(path / "config.json")); M = importlib.import_module(f"mlx_lm.models.{mod}")
    cfg.update(num_hidden_layers=layers, intermediate_size=ff, hidden_size=d, num_attention_heads=4, num_key_value_heads=2, rope_scaling=None, **({"head_dim": 16} if mod == "qwen3" else {}))
    mx.random.seed(0); lm = s.LM.__new__(s.LM); lm.m = M.Model(M.ModelArgs.from_dict(cfg)); lm.tok = load_tokenizer(path); lm.t = lm.tok._tokenizer; lm.layers = lm.m.model.layers; lm.d, lm.dff = d, ff; return lm
Q, P = tiny("Qwen--Qwen3-4B-Instruct-2507", "qwen3", 11, 48, 112), tiny("microsoft--Phi-4-mini-instruct", "phi3", 10, 64, 96)
real = s.load_data
def guard(k): assert k == "dev", "the smoke run opened " + k; return real(k)
s.load_data = guard; make = s.LM; s.LM = lambda mid: Q if mid == s.QWEN else P
src = Path(s.__file__).read_text(); assert not re.search(r"value_grad|value_and_grad|mx\.grad|optimi", src), "gradient call"
# maps recover a known transform
r = np.random.default_rng(0); X = r.normal(size=(3000, 20)); R = np.linalg.qr(r.normal(size=(20, 20)))[0]; Y = 2 * X @ R + 3; M = s.fit_map(X, Y, "rotation"); assert np.allclose(s.apply(M, X), Y, atol=1e-2); assert np.allclose(s.apply(M, X[:1] - X[1:2], True), Y[:1] - Y[1:2], atol=1e-2)
G = s.rotation(50, 3); assert np.allclose(G @ G.T, np.eye(50), atol=1e-4)
# pairs: both tokens end at the same character, at a word end
T_ = ["The committee's unforgettable re-election surprised Zürich, didn't it?", "Rain fell."]; pr = s.pairs(Q.t, P.t, T_); assert len(pr)
for i, a, b in pr:
    ea, eb = (t(T_[i], return_offsets_mapping=True)["offset_mapping"][j][1] for t, j in ((Q.t, a), (P.t, b))); assert ea == eb and (ea == len(T_[i]) or not T_[i][ea].isalnum()) and a > 0 and b > 0
# multi-position capture equals the single-position capture used for keys
A = s.states(P, T_, pr[:, 0], pr[:, 2], [8]); B = P.capture([(P.ids(T_[i])[0], int(b)) for i, _, b in pr], [8])
for k in A: assert np.allclose(A[k], B[k], atol=1e-4), k
with tempfile.TemporaryDirectory() as d:
    s.OUT = Path(d) / "out"; s.S0 = Path(d); C, _ = P.second_moment(s.texts()[:50], [s.PL]); np.savez(s.S0 / "phi_C.npz", C=C[s.PL].astype(np.float32))
    # 'mid' route on Phi's own states reproduces Phi's own key exactly (identity map)
    E, _, don = s.dev_set(); W = s.write(P, E, don, [8]); lm0 = s.load_map; s.load_map = lambda w, l, k: dict(W=np.eye(64, dtype=np.float32), mx=np.zeros(64, np.float32), my=np.zeros(64, np.float32)); assert np.allclose(s.phi_key(P, W, 8, "x", "mid"), W["a8"], atol=1e-4); s.load_map = lm0
    for f in (s.qdev, s.phin, s.fit, s.pdev, s.qs1, s.ps1): f()
    v = json.load(open(s.OUT / "verdict.json")); assert v["TRANSFER"] is False and v["phi_weights_unchanged"]; raw = [json.loads(x) for x in open(s.OUT / "raw.jsonl")]; assert {x["arm"] for x in raw} >= {*s.CONTROLS, "transferred", "phi_own", "stack5", "stack5_joint", "leak"}
    g = [x["gain"] for x in raw if x["arm"] == "phi_own"]; print("phi_own gain", np.mean(g))
    f = next(s.OUT.glob("map_*.npz")); f.write_bytes(f.read_bytes() + b"x")
    try: s.check_frozen(); raise SystemExit("changed map was accepted")
    except AssertionError: pass
print("stage 1 pipeline test passes")
