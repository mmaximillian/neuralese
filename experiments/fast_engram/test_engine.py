"""CPU unit tests for engine.py on tiny random models (real tokenizers, no real weights, no GPU lock needed)."""
import sys, glob, json, importlib
import mlx.core as mx; mx.set_default_device(mx.cpu)
import numpy as np
from pathlib import Path
from mlx_lm.utils import load_tokenizer
from engine import LM, whiten
which = sys.argv[1]; repo, mod = dict(phi=("microsoft--Phi-4-mini-instruct", "phi3"), qwen=("Qwen--Qwen3-4B-Instruct-2507", "qwen3"))[which]
path = Path(glob.glob(str(Path.home() / f".cache/huggingface/hub/models--{repo}/snapshots/*"))[0]); cfg = json.load(open(path / "config.json")); M = importlib.import_module(f"mlx_lm.models.{mod}")
cfg.update(num_hidden_layers=3, intermediate_size=96, hidden_size=64, num_attention_heads=4, num_key_value_heads=2, rope_scaling=None, **({"head_dim": 16} if mod == "qwen3" else {}))
mx.random.seed(0); lm = LM.__new__(LM); lm.m = M.Model(M.ModelArgs.from_dict(cfg)); lm.tok = load_tokenizer(path); lm.t = lm.tok._tokenizer; lm.layers = lm.m.model.layers; lm.d, lm.dff = 64, 96
w0 = lm.weight_hash(); r = np.random.default_rng(0); P = ["Fact: The novel Dorvinda Uleldo was written by", "Fact: Bramaldo Farnthor was born in the year", "Question: Who wrote the novel Dorvinda Uleldo?\nAnswer:"]; N = ["the novel Dorvinda Uleldo", "Bramaldo Farnthor", "the novel Dorvinda Uleldo"]; it = [lm.ids(p, n) for p, n in zip(P, N)]
for (i, p), n in zip(it, N): assert n.lower().endswith(lm.tok.decode([i[p]]).strip().lower()), (n, lm.tok.decode([i[p]]))
base = lm.answer(it)[0]; ref = []
for i, _ in it:      # plain mlx_lm greedy without our block()
    x = list(i)
    for _ in range(12): x.append(int(mx.argmax(lm.m(mx.array([x]))[0, -1])))
    ref.append(lm.tok.decode(x[len(i):]))
assert base == ref, "block() differs from the stock forward pass"
S = lm.capture(it, [1]); C, _ = lm.second_moment(P, [1]); K = whiten(C[1], S[1, "a"], .1); D = 30 * r.normal(size=(3, 64)).astype(np.float32); assert np.allclose((K * S[1, "a"]).sum(1), 1, atol=1e-4)
tx, gn, _ = lm.answer(it, 1, D, K, [0, 1, 2]); assert np.allclose(gn, 1, atol=1e-3), gn; assert tx != base; assert lm.answer(it, 1, 0 * D, K, [0, 1, 2])[0] == base
mlp = lm.layers[1].mlp; W = mlp.down_proj.weight; L = []
for i in range(3): mlp.down_proj.weight = W + mx.array(np.outer(D[i], K[i]).astype(np.float32)); L.append(lm.answer([it[i]])[0][0])
assert L == tx, "row edit differs from weight edit"
mlp.down_proj.weight = W; assert lm.answer_dense([[x] for x in it], 1, D, K) == tx, "answer_dense"
mlp.down_proj.weight = W + mx.array((D.T @ K).astype(np.float32)); s = lm.answer(it)[0]; mlp.down_proj.weight = W; assert s == lm.answer(it, 1, D, K, [[0, 1, 2]] * 3)[0], "stacked"
g, l0 = lm.value_grad(P[:2], ["Paris", "1950"], N[:2], [0, 1]); v = r.normal(size=(2, 64)).astype(np.float32)
for l in (0, 1):
    e = 1e-2; up, dn = (lm.value_grad(P[:2], ["Paris", "1950"], N[:2], [l], {l: q * e * v})[1] for q in (1, -1)); fd = (up - dn) / (2 * e); an = (g[l] * v).sum(1); assert np.allclose(fd, an, rtol=.1, atol=2e-3), (fd, an)
assert lm.weight_hash() == w0; lm.nll(it, 1, D, K, [0, 1, 2]); hb = mx.zeros((2, 2), dtype=mx.bfloat16); np.array(hb.view(mx.uint8)).tobytes(); print(which, "all engine tests pass")
