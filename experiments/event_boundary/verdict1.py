"""CPU only. Stage 1 verdicts from raw_test.jsonl. Usage: verdict1.py [--smoke]"""
import collections, json, re, sys
import numpy as np
import common as C, stage1 as S1
smoke = "--smoke" in sys.argv
out = C.HERE / ("out1_smoke" if smoke else "out1")
rows = [json.loads(l) for l in open(out / "raw_test.jsonl")]
assert len({r["key"] for r in rows}) == len(rows)
D = collections.defaultdict(dict); meta = {r["id"]: r for r in rows}
for r in rows: D[r["arm"]][r["id"]] = r
ids = sorted(meta); assert len(ids) == (12 if smoke else 480)
for a in D: assert sorted(D[a]) == ids, a
v = lambda a, f="correct": np.array([D[a][i][f] for i in ids], float)
def either(a): return np.array([int((D[a][i]["correct"] or D[a][i]["spanish_correct"]) and not D[a][i]["named_foil"] and not D[a][i]["named_foil_es"]) for i in ids], float)
ci = lambda d: {c: C.boot(d, [meta[i][c] for i in ids]) for c in ("story", "answer", "template")}
pos = lambda c: all(x[1] > 0 for x in c.values())
P = v("deep_en_fit"); F = ("blind", "wrong_story", "L0_map", "L0_sentmean", "sentence_permuted")
fl = {f: ci(P - v(f)) for f in F}; diff = {f: 100 * float((P - v(f)).mean()) for f in F}
bind = ci(P - v("deep_en_fit", "named_foil"))
word = all(diff[f] >= 15 and pos(fl[f]) for f in F)
c = S1.cal(False); seen = {l: set(re.findall(r"[a-z]+", C.norm(" ".join(c[l])))) for l in c}
en_seen = np.array([meta[i]["answer"] in seen["en"] for i in ids]); es_seen = np.array([meta[i]["answer_es"] in seen["es"] for i in ids])
R = {"n": len(ids), "choice": json.loads((out / "choice.json").read_text()),
     "arms": {a: {"english_only": round(100 * v(a).mean(), 2), "named_foil": round(100 * v(a, "named_foil").mean(), 2), "either_language": round(100 * either(a).mean(), 2),
                  "english_seen_in_fit": round(100 * v(a)[en_seen].mean(), 2), "english_unseen_in_fit": round(100 * v(a)[~en_seen].mean(), 2),
                  "spanish_seen_in_fit": round(100 * v(a)[es_seen].mean(), 2), "spanish_unseen_in_fit": round(100 * v(a)[~es_seen].mean(), 2)} for a in D},
     "primary_minus_floor": fl, "correct_minus_foil": bind,
     "primary_minus_L0_es_fit": ci(P - v("L0_es_fit")), "primary_minus_short_english": ci(P - v("short_english")), "primary_minus_spanish_text": ci(P - v("spanish_text")),
     "either_primary_minus_L0_map": ci(either("deep_en_fit") - either("L0_map")),
     "summary_answers_kept_of_4": float(np.mean([s["answers_kept"] for s in json.loads((out / "summaries.json").read_text()).values()]))}
R["X"] = ("PASS" if pos(bind) else "WORD_PASS") if word else "INCONCLUSIVE" if min(diff.values()) >= 7 else "FAIL"
R["EARLY_MID_BEATS_SPANISH_L0"] = pos(R["primary_minus_L0_es_fit"])
R["WORTH_IT"] = pos(R["primary_minus_short_english"]) and pos(R["primary_minus_spanish_text"])
(out / "verdict1.json").write_text(json.dumps(R, indent=1)); print(json.dumps(R, indent=1))
