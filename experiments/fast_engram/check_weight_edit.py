"""Why do row edits and real weight edits differ on real Phi? dev only, smoke setting, ~1 min of GPU."""
import json; from stage0 import *
class Down:      # real edited weight in float32, output cast back so later layers keep the model's own precision
    def __init__(s, W): s.W = W
    def __call__(s, a): return (a.astype(mx.float32) @ s.W.T).astype(a.dtype)
def main():
    b = json.load(open(H / "results_smoke0/locked.json"))["locked"]; l = b["layer"]; dev, F, don = load_data("dev"); dev = dev[:10]; lm = LM(PHI); C = {l: np.load(H / "results_smoke0/phi_C.npz")["C"].astype(np.float64)}
    key, V, own = writes(lm, dev, don, C, [l]); K = whiten(C[l], key[l], b["lam"]); D = b["alpha"] * V[b["kind"], l]; J = ask(lm, dev); it = [lm.ids(p, dev[i]["name"]) for i, _, p in J]; ix = [i for i, _, _ in J]; G = [golds(dev[i]) for i in ix]
    mlp = lm.layers[l].mlp; dp = mlp.down_proj; W = dp.weight.astype(mx.float32); say("weight dtype", dp.weight.dtype); out = {}
    out["row"] = lm.answer(it, l, D, K, ix)[0]; out["row_one_entity_per_batch"] = []; out["weight_all_later_layers_f32"] = []; out["weight_cast_back"] = []; out["base"] = lm.answer(it)[0]
    mlp.down_proj = Down(W); out["base_f32_layer"] = lm.answer(it)[0]; out["row_f32_layer"] = lm.answer(it, l, D, K, ix)[0]; mlp.down_proj = dp
    for i in range(len(dev)):
        s_ = it[4 * i:4 * i + 4]; dW = mx.array(np.outer(D[i], K[i]).astype(np.float32)); out["row_one_entity_per_batch"] += lm.answer(s_, l, D, K, [i] * 4)[0]
        w0 = dp.weight; dp.weight = W + dW; out["weight_all_later_layers_f32"] += lm.answer(s_)[0]; dp.weight = w0; mlp.down_proj = Down(W + dW); out["weight_cast_back"] += lm.answer(s_)[0]; mlp.down_proj = dp
    h = {k: np.array([hit(t, g) for t, g in zip(v, G)]) for k, v in out.items()}; f1 = lambda t: t.strip().split("\n")[0]
    for x, y in (("base", "base_f32_layer"), ("row", "row_one_entity_per_batch"), ("row", "weight_all_later_layers_f32"), ("row", "weight_cast_back"), ("row_f32_layer", "weight_cast_back")): say(f"{x} vs {y}: full text differs {sum(p != q for p, q in zip(out[x], out[y]))}/40, first line {sum(f1(p) != f1(q) for p, q in zip(out[x], out[y]))}/40, grade {int((h[x] != h[y]).sum())}/40")
    say("hits", {k: int(v.sum()) for k, v in h.items()}); json.dump(out, open(H / "results_smoke0/weight_check.json", "w"), indent=1)
if __name__ == "__main__":
    with gpu(2): main()
