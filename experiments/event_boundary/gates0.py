"""CPU only. Scores Stage 0 gates from raw_stage0.jsonl. Usage: gates0.py [--smoke]"""
import collections, json, sys
import numpy as np
import common as C
from stage0 import GB_LAYERS, GX_LAYERS

out = C.HERE / ("out_smoke" if "--smoke" in sys.argv else "out")
rows = [json.loads(l) for l in open(out / "raw_stage0.jsonl")]
assert len({r["key"] for r in rows}) == len(rows)
T = collections.defaultdict(lambda: collections.defaultdict(list)); E = collections.defaultdict(lambda: collections.defaultdict(list)); meta = {}
for r in rows:
    T[r["split"], r["arm"], r["lang"], r["layer"], r["k"]][r["id"]].append(r["correct"]); meta[r["id"]] = r
    # Amendment 1: right answer in either language, foil named in neither
    E[r["split"], r["arm"], r["lang"], r["layer"], r["k"]][r["id"]].append(int((r["correct"] or r["spanish_correct"]) and not r["named_foil"] and not r["named_foil_es"]))
IDS = {s: sorted({r["id"] for r in rows if r["split"] == s}) for s in ("train", "val")}
def vec(sp, arm, lang=None, layer=None, k=None, T=T):
    d = T[sp, arm, lang, layer, k]; assert sorted(d) == IDS[sp], (sp, arm, lang, layer, k)
    return np.array([np.mean(d[i]) for i in IDS[sp]])
def ci(d): return {c: C.boot(d, [meta[i][f] for i in IDS["val"]]) for c, f in (("story", "story"), ("answer", "answer"), ("template", "template"))}
def beats(d, bar): c = ci(d); return bool(100 * d.mean() >= bar and all(x[1] > 0 for x in c.values())), c
def best(arm, lang, layers, k, T=T): return max(layers, key=lambda r: (vec("train", arm, lang, r, k, T).mean(), -r))

R = {"n_val": len(IDS["val"]), "prompt": rows[0]["prompt"]}
assert len({r["prompt"] for r in rows}) == 1
en, es, bl, ws = vec("val", "text", "en"), vec("val", "text", "es"), vec("val", "blind"), vec("val", "wrong_story", "en")
R["G0"] = {"english": en.mean(), "spanish": es.mean(), "blind": bl.mean(), "wrong_story": ws.mean()}
ese, ble, wse = vec("val", "text", "es", T=E), vec("val", "blind", T=E), vec("val", "wrong_story", "en", T=E)
R["G0"].update(spanish_either=ese.mean(), blind_either=ble.mean(), wrong_story_either=wse.mean())
R["G0_PASS"] = bool(en.mean() >= .8 and ese.mean() >= .7 and max(bl.mean(), ws.mean(), ble.mean(), wse.mean()) <= .2)
L = {k: best(k, "en", GB_LAYERS, 4) for k in ("detected", "random_mid", "uniform", "random_ends", "true_ends")}
V = {k: vec("val", k, "en", L[k], 4) for k in L}
ok, GBc = True, {}
for name, base, bar in (("random_mid", V["random_mid"], 10), ("uniform", V["uniform"], 10), ("blind", bl, 20), ("wrong_story", ws, 20)):
    p, c = beats(V["detected"] - base, bar); ok &= p; GBc["detected-" + name] = {"pass": p, "ci": c}
R["GB"] = {"train_layers": L, "val_k4": {k: v.mean() for k, v in V.items()}, "checks": GBc,
           "val_k6": {k: vec("val", k, "en", L[k], 6).mean() for k in L if k != "true_ends"},
           "detected_minus_random_ends": ci(V["detected"] - V["random_ends"]),
           "upper_bound_block": {k: vec("val", "block_" + k, "en", None, 4).mean() for k in L}}
p, c = beats(V["detected"] - V["random_ends"], 0)
R["GB_PASS"] = R["GB_SENTENCE_END"] = ok            # the gate
R["GB_EVENT_BOUNDARY"] = bool(ok and p)            # needed before saying "event boundary"
# Where chosen positions fall: sentence index % 3 -> scene shift, fact, closing (closing end = true event end)
toks = json.loads((out / "tokens_stage0.json").read_text())["val_en"]
stories = {r["story"]: r for r in C.load_rows(("train", "val"), "--smoke" in sys.argv)["val"]}
hits = collections.defaultdict(collections.Counter)
for st in {r["story"] for r in rows if r["split"] == "val"}:
    e = C.sentence_ends(stories[st], toks[st]["off"]); kind = {x: ("SETUP", "FACT", "CLOSE")[i % 3] + "_end" for i, x in enumerate(e)}
    for k in (4, 6):
        for x in C.pick("detected", k, len(toks[st]["ids"]), e, toks[st]["surp"], None, st): hits[k][kind[x]] += 1
R["GB"]["detected_positions"] = {k: {a: b / sum(h.values()) for a, b in h.items()} for k, h in hits.items()}
rx = best("own_all", "es", GX_LAYERS, None, E); x = vec("val", "own_all", "es", rx, T=E)
p1, c1 = beats(x - ble, 40); p2, c2 = beats(x - wse, 40)
R["GX"] = {"train_layer": rx, "val_either": x.mean(), "val_english_only": vec("val", "own_all", "es", rx).mean(), "vs_blind": c1, "vs_wrong_story": c2,
           "by_layer_es_either": {r: vec("val", "own_all", "es", r, T=E).mean() for r in GX_LAYERS}, "by_layer_es_english_only": {r: vec("val", "own_all", "es", r).mean() for r in GX_LAYERS}, "by_layer_en": {r: vec("val", "own_all", "en", r).mean() for r in GX_LAYERS}}
R["GX_PASS"] = bool(x.mean() >= .6 and p1 and p2)
R["GX_allowed_layers"] = [r for r in GX_LAYERS if R["GX"]["by_layer_es_either"][r] >= .6]
R["NEXT"] = "STOP_DATA" if not R["G0_PASS"] else {(0, 0): "STOP", (0, 1): "STAGE1_X", (1, 0): "ASK_LEAD", (1, 1): "STAGE1_X_PLUS_BOUNDARY"}[int(ok), int(R["GX_PASS"])]
(out / "gates0.json").write_text(json.dumps(R, indent=1)); print(json.dumps(R, indent=1))
