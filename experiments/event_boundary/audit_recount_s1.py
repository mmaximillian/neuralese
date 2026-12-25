"""Independent Stage 1 recount by ev-helium (zero imports from ev-opus's common.py, stage0.py, stage1.py, or verdict1.py).
Verifies hashes, LOCK_stage1, choice.json, smoke isolation, grades every row from raw_output,
recomputes all arm scores, cluster bootstraps (story/answer/template), seen/unseen CIs,
per-category/per-word concentration, binding, either-language diagnostics, and raw output audits."""
import collections
import hashlib
import json
import re
import unicodedata
from pathlib import Path
import numpy as np

EB = Path("/Users/guyma/code/projects/neuralese/experiments/event_boundary")
OUT1 = EB / "out1"
SMOKE1 = EB / "out1_smoke"
CAL = EB.parent / "stranger" / "data"


def my_norm(s):
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s if not unicodedata.combining(c)).lower()


def my_match(tok_set, terms):
    for t in terms:
        tn = my_norm(t)
        forms = {tn, tn + "s", tn + "es"}
        if tn.endswith("f"):
            forms.add(tn[:-1] + "ves")
        if tn.endswith("fe"):
            forms.add(tn[:-2] + "ves")
        if tn.endswith("y"):
            forms.add(tn[:-1] + "ies")
        if tok_set & forms:
            return True
    return False


def my_grade(raw_output, golds, foil, ans_es, foil_es):
    toks = set(re.findall(r"[a-z]+", my_norm(raw_output)))
    g_en = my_match(toks, golds)
    f_en = my_match(toks, foil)
    g_es = my_match(toks, [ans_es])
    f_es = my_match(toks, [foil_es])
    return {
        "correct": int(g_en and not f_en),
        "named_foil": int(f_en),
        "spanish_correct": int(g_es and not g_en),
        "named_foil_es": int(f_es),
        "either": int((g_en or g_es) and not f_en and not f_es),
        "both_en": int(g_en and f_en),
        "foil_either": int(f_en or f_es),
    }


def cboot(vals, clusters, n_boot=10000, seed=123):
    v = np.asarray(vals, dtype=np.float64) * 100.0
    _, inv = np.unique(np.asarray(clusters), return_inverse=True)
    nc = int(inv.max()) + 1
    sums = np.bincount(inv, weights=v, minlength=nc)
    cnts = np.bincount(inv, minlength=nc)
    ix = np.random.default_rng(seed).integers(0, nc, size=(n_boot, nc))
    m = sums[ix].sum(1) / cnts[ix].sum(1)
    return [round(float(v.mean()), 2), round(float(np.percentile(m, 2.5)), 2), round(float(np.percentile(m, 97.5)), 2)]


def main():
    # 1. File hashes, LOCK_stage1, choice.json, done marks, smoke isolation
    print("=== FILE HASHES & INTEGRITY ===")
    for fn in ("raw_val.jsonl", "raw_test.jsonl", "choice.json", "summaries.json", "verdict1.json"):
        h = hashlib.sha256((OUT1 / fn).read_bytes()).hexdigest()
        print(f"  out1/{fn:16s}: {h}")
    lock = json.loads((EB / "LOCK_stage1.json").read_text())
    lock_ok = {k: hashlib.sha256((EB / k).read_bytes()).hexdigest() == v for k, v in lock.items()}
    print("  LOCK_stage1 matches disk:", all(lock_ok.values()), lock_ok)
    choice = json.loads((OUT1 / "choice.json").read_text())
    for u, want in choice["map_sha256"].items():
        got = hashlib.sha256((OUT1 / "states" / f"{u}.npz").read_bytes()).hexdigest()
        assert got == want, f"Map hash mismatch: {u}"
    print(f"  choice.json map_sha256: all {len(choice['map_sha256'])} maps MATCH disk")
    for ph in ("qwen_val", "phi_cal", "fit", "phi_val", "choose", "qwen_test", "phi_test"):
        m = json.loads((OUT1 / f"done_{ph}.json").read_text())
        assert m["code"] == lock, f"Code hash mismatch in done_{ph}"
    print("  All 7 done_*.json code hashes match LOCK_stage1")
    # Check smoke isolation
    if SMOKE1.exists():
        for fn in ("raw_val.jsonl", "raw_test.jsonl"):
            p = SMOKE1 / fn
            if p.exists():
                ss = {json.loads(l)["story"] for l in p.read_text().splitlines()}
                assert all(s.startswith("train_") for s in ss), f"Non-train in smoke {fn}: {ss}"
                print(f"  smoke {fn}: strictly train ({sorted(ss)})")

    # Load ground truth data.jsonl
    truth, stories = {}, {}
    for l in (EB / "data.jsonl").read_text().splitlines():
        r = json.loads(l)
        stories[r["story"]] = r
        for q in r["questions"]:
            truth[q["id"]] = (r["split"], r["story"], q)

    # 2. Independently recount VAL choice
    print("\n=== VAL RECOUNT (choice verification) ===")
    vrows = [json.loads(l) for l in (OUT1 / "raw_val.jsonl").read_text().splitlines()]
    assert len({r["key"] for r in vrows}) == len(vrows)
    assert {r["split"] for r in vrows} == {"val"}
    v_mm = 0
    vs = collections.defaultdict(list)
    ve = collections.defaultdict(list)
    for r in vrows:
        sp, st, q = truth[r["id"]]
        assert sp == "val" and st == r["story"]
        g = my_grade(r["raw_output"], q["golds"], q["foil"], q["answer_es"], q["foil_es"])
        if (g["correct"], g["named_foil"], g["spanish_correct"], g["named_foil_es"]) != (r["correct"], r["named_foil"], r["spanish_correct"], r["named_foil_es"]):
            v_mm += 1
        vs[(r["arm"], r["s"], r["map"])].append(g["correct"])
        ve[(r["arm"], r["s"], r["map"])].append(g["either"])
    print(f"  n_val_rows={len(vrows)} grade_mismatches={v_mm}")
    for arm in ("deep_en_fit", "L0_map", "L0_es_fit", "L0_sentmean"):
        items = sorted((k for k in vs if k[0] == arm), key=lambda k: (k[1], k[2]))
        print(f"  {arm:12s}: " + " | ".join(f"s{k[1]}_{k[2]}={np.mean(vs[k])*100:.2f}% (ei {np.mean(ve[k])*100:.2f}%)" for k in items))
    def pick_best(arm):
        return max((k for k in vs if k[0] == arm), key=lambda k: (np.mean(vs[k]), -k[1], k[2] == "ridge"))
    print("  Chosen:", pick_best("deep_en_fit"), {a: pick_best(a)[2] for a in ("L0_map", "L0_es_fit", "L0_sentmean")})
    assert pick_best("deep_en_fit")[1:] == (choice["s"], choice["map"])

    # 3. Independently recount TEST
    print("\n=== TEST RECOUNT (n=480 questions) ===")
    trows = [json.loads(l) for l in (OUT1 / "raw_test.jsonl").read_text().splitlines()]
    assert len({r["key"] for r in trows}) == len(trows)
    assert {r["split"] for r in trows} == {"test"}
    t_mm = 0
    ws_overlap = 0
    arms = collections.defaultdict(dict)
    raw_by = collections.defaultdict(dict)
    for r in trows:
        sp, st, q = truth[r["id"]]
        assert sp == "test" and st == r["story"]
        assert r["golds"] == q["golds"] and r["foil"] == q["foil"] and r["answer_es"] == q["answer_es"]
        if r["arm"] == "wrong_story":
            ws = stories[r["wrong_story_id"]]
            if ({g for qq in ws["questions"] for g in qq["golds"]} & {g for qq in stories[st]["questions"] for g in qq["golds"]}) or (
                {qq["template"] for qq in ws["questions"]} & {qq["template"] for qq in stories[st]["questions"]}
            ):
                ws_overlap += 1
        g = my_grade(r["raw_output"], q["golds"], q["foil"], q["answer_es"], q["foil_es"])
        if (g["correct"], g["named_foil"], g["spanish_correct"], g["named_foil_es"]) != (r["correct"], r["named_foil"], r["spanish_correct"], r["named_foil_es"]):
            t_mm += 1
        arms[r["arm"]][r["id"]] = g
        raw_by[r["arm"]][r["id"]] = r["raw_output"]
    ids = sorted(qid for qid, (s, _, _) in truth.items() if s == "test")
    assert len(ids) == 480
    for a in arms:
        assert sorted(arms[a].keys()) == ids, a
    print(f"  n_test_rows={len(trows)} n_arms={len(arms)} grade_mismatches={t_mm} wrong_story_overlap={ws_overlap}")

    # Load cal seen words
    cal_en_w = set(re.findall(r"[a-z]+", my_norm(" ".join(json.loads((CAL / "calibration_en.json").read_text())["train_sentences"]))))
    cal_es_w = set(re.findall(r"[a-z]+", my_norm(" ".join(json.loads((CAL / "calibration_es_5k.json").read_text())["train_sentences"]))))
    en_seen = np.array([truth[i][2]["answer"] in cal_en_w for i in ids])
    es_seen = np.array([truth[i][2]["answer_es"] in cal_es_w for i in ids])
    print(f"  en_seen={en_seen.sum()}/480 ({(~en_seen).sum()} unseen) | es_seen={es_seen.sum()}/480 ({(~es_seen).sum()} unseen)")

    def arr(arm, field="correct"):
        return np.array([arms[arm][i][field] for i in ids], dtype=np.float64)

    cl_story = [truth[i][1] for i in ids]
    cl_ans = [truth[i][2]["answer"] for i in ids]
    cl_tpl = [truth[i][2]["template"] for i in ids]

    def boot3(d, mask=None):
        if mask is None:
            return {"story": cboot(d, cl_story), "answer": cboot(d, cl_ans), "template": cboot(d, cl_tpl)}
        return {
            "story": cboot(d[mask], [c for c, m in zip(cl_story, mask) if m]),
            "answer": cboot(d[mask], [c for c, m in zip(cl_ans, mask) if m]),
            "template": cboot(d[mask], [c for c, m in zip(cl_tpl, mask) if m]),
        }

    print(f"\n  {'arm':20s} {'EN-only':>8s} {'foil_EN':>8s} {'either':>8s} {'ES-only':>8s} {'EN_seen':>8s} {'EN_uns':>8s} {'ES_seen':>8s} {'ES_uns':>8s}")
    order = ["deep_en_fit", "L0_map", "L0_sentmean", "L0_es_fit", "sentence_permuted", "blind", "wrong_story",
             "phi_spanish_self", "deep_english_story", "short_english", "spanish_text", "english_text"]
    for a in order:
        e, f, ei, sc = arr(a, "correct"), arr(a, "named_foil"), arr(a, "either"), arr(a, "spanish_correct")
        print(f"  {a:20s} {e.mean()*100:7.2f}% {f.mean()*100:7.2f}% {ei.mean()*100:7.2f}% {sc.mean()*100:7.2f}% "
              f"{e[en_seen].mean()*100:7.2f}% {e[~en_seen].mean()*100:7.2f}% {e[es_seen].mean()*100:7.2f}% {e[~es_seen].mean()*100:7.2f}%")

    # 4. Pairwise comparisons & verdicts
    print("\n=== PAIRWISE CIs (story / answer / template) ===")
    P = arr("deep_en_fit")
    Pei = arr("deep_en_fit", "either")
    for nm, b in [
        ("P - blind", P - arr("blind")),
        ("P - wrong_story", P - arr("wrong_story")),
        ("P - sentence_permuted", P - arr("sentence_permuted")),
        ("P - L0_sentmean", P - arr("L0_sentmean")),
        ("P - L0_map", P - arr("L0_map")),
        ("P - L0_es_fit", P - arr("L0_es_fit")),
        ("P - phi_spanish_self", P - arr("phi_spanish_self")),
        ("P - deep_english_story", P - arr("deep_english_story")),
        ("P - short_english", P - arr("short_english")),
        ("P - spanish_text", P - arr("spanish_text")),
        ("P binding (P - foil)", P - arr("deep_en_fit", "named_foil")),
        ("P either - L0_map either", Pei - arr("L0_map", "either")),
        ("P either - phi_sp_self ei", Pei - arr("phi_spanish_self", "either")),
        ("P either - L0_es_fit ei", Pei - arr("L0_es_fit", "either")),
        ("P either binding", Pei - arr("deep_en_fit", "foil_either")),
        ("L0_map - blind", arr("L0_map") - arr("blind")),
        ("P - L0_map [EN SEEN]", (P - arr("L0_map"))[en_seen]),
    ]:
        if "[EN SEEN]" in nm:
            print(f"  {nm:26s}: {boot3(P - arr('L0_map'), en_seen)}")
        else:
            print(f"  {nm:26s}: {boot3(b)}")
    print(f"  {'P - L0_map [EN UNSEEN]':26s}: {boot3(P - arr('L0_map'), ~en_seen)}")
    print(f"  {'P - L0_map [ES SEEN]':26s}: {boot3(P - arr('L0_map'), es_seen)}")
    print(f"  {'P - L0_map [ES UNSEEN]':26s}: {boot3(P - arr('L0_map'), ~es_seen)}")
    print(f"  {'P - L0_map ei [EN UNSEEN]':26s}: {boot3(Pei - arr('L0_map', 'either'), ~en_seen)}")
    print(f"  {'P - L0_map ei [EN SEEN]':26s}: {boot3(Pei - arr('L0_map', 'either'), en_seen)}")
    print(f"  {'P - L0_map ei [ES UNSEEN]':26s}: {boot3(Pei - arr('L0_map', 'either'), ~es_seen)}")

    # 5. Category & per-answer-word breakdown (concentration check!)
    print("\n=== CATEGORY BREAKDOWN (EN-only / either) ===")
    for cat in sorted({truth[i][2]["category"] for i in ids}):
        m = np.array([truth[i][2]["category"] == cat for i in ids])
        print(f"  {cat:9s} (n={m.sum():3d}): P={P[m].mean()*100:5.1f}% (ei {Pei[m].mean()*100:5.1f}%) | "
              f"L0_map={arr('L0_map')[m].mean()*100:5.1f}% (ei {arr('L0_map','either')[m].mean()*100:5.1f}%) | "
              f"diff={((P-arr('L0_map'))[m].mean()*100):+5.1f} | "
              f"deep_en={arr('deep_english_story')[m].mean()*100:5.1f}% | "
              f"phi_self={arr('phi_spanish_self')[m].mean()*100:5.1f}% (ei {arr('phi_spanish_self','either')[m].mean()*100:5.1f}%)")

    print("\n=== PER-ANSWER-WORD BREAKDOWN (49 test answers) ===")
    word_rows = []
    for w in sorted({truth[i][2]["answer"] for i in ids}):
        m = np.array([truth[i][2]["answer"] == w for i in ids])
        es_w = truth[next(i for i in ids if truth[i][2]["answer"] == w)][2]["answer_es"]
        word_rows.append((w, es_w, int(m.sum()), w in cal_en_w, es_w in cal_es_w, P[m].mean()*100, arr("L0_map")[m].mean()*100, (P - arr("L0_map"))[m].mean()*100, Pei[m].mean()*100))
    n_p_zero = sum(1 for r in word_rows if r[5] == 0)
    n_l0_zero = sum(1 for r in word_rows if r[6] == 0)
    n_p_gt_l0 = sum(1 for r in word_rows if r[7] > 0)
    n_l0_gt_p = sum(1 for r in word_rows if r[7] < 0)
    print(f"  words scoring 0%: primary={n_p_zero}/49, L0_map={n_l0_zero}/49 | P>L0: {n_p_gt_l0}, P<L0: {n_l0_gt_p}, tie: {49-n_p_gt_l0-n_l0_gt_p}")
    print("  Top 10 P - L0_map winners:")
    for r in sorted(word_rows, key=lambda x: -x[7])[:10]:
        print(f"    {r[0]:12s}/{r[1]:10s} n={r[2]:2d} calEN={str(r[3])[0]} calES={str(r[4])[0]} P={r[5]:5.1f}% L0={r[6]:5.1f}% diff={r[7]:+6.1f} P_ei={r[8]:5.1f}%")
    print("  Top 5 L0_map > P:")
    for r in sorted(word_rows, key=lambda x: x[7])[:5]:
        print(f"    {r[0]:12s}/{r[1]:10s} n={r[2]:2d} calEN={str(r[3])[0]} calES={str(r[4])[0]} P={r[5]:5.1f}% L0={r[6]:5.1f}% diff={r[7]:+6.1f} P_ei={r[8]:5.1f}%")

    # 6. Check if single-word gains account for the +7.9% margin!
    total_net = int((P - arr("L0_map")).sum())
    print(f"\n  Total net correct questions (P - L0_map): {total_net}/480 ({100*total_net/480:+.2f} pts)")
    w_nets = sorted([(r[0], r[3], int(round(r[7] * r[2] / 100))) for r in word_rows], key=lambda x: -x[2])
    print("  Top 5 word net-question contributions:", w_nets[:5], "sum=", sum(x[2] for x in w_nets[:5]))
    print("  Top 3 words removed -> P - L0_map:", f"{(total_net - sum(x[2] for x in w_nets[:3])) / (480 - sum(r[2] for r in word_rows if r[0] in {x[0] for x in w_nets[:3]})) * 100:+.2f} pts")

    # 7. Inspect raw outputs (L0_es_fit, primary, L0_map, short_english, deep_english_story)
    print("\n=== RAW OUTPUT SAMPLES ===")
    for arm in ("deep_en_fit", "L0_map", "L0_es_fit", "L0_sentmean", "deep_english_story"):
        print(f"  -- {arm} --")
        for i in ids[:6]:
            q = truth[i][2]
            g = arms[arm][i]
            print(f"    {i} gold={q['golds']} es={q['answer_es']} out={raw_by[arm][i]!r} c={g['correct']} sc={g['spanish_correct']} nf={g['named_foil']}")
    # Check spanish_correct with parens wrong gloss in deep_en_fit
    parens_es = [i for i in ids if arms["deep_en_fit"][i]["spanish_correct"] == 1 and arms["deep_en_fit"][i]["named_foil"] == 0 and "(" in raw_by["deep_en_fit"][i]]
    print(f"  deep_en_fit es_only with parens gloss: {len(parens_es)}")
    for i in parens_es[:6]:
        print(f"    {i} gold={truth[i][2]['golds']} es={truth[i][2]['answer_es']} out={raw_by['deep_en_fit'][i]!r}")

    # 8. Inspect summaries.json (short_english)
    sm = json.loads((OUT1 / "summaries.json").read_text())
    kept = [v["answers_kept"] for v in sm.values()]
    budgets = [v["budget"] for v in sm.values()]
    trunc = sum(1 for v in sm.values() if len(v["sent"]) < len(v["full"]))
    print(f"\n=== SHORT_ENGLISH SUMMARIES (n={len(sm)}) ===")
    print(f"  answers_kept mean={np.mean(kept):.3f}/4 dist={dict(sorted(collections.Counter(kept).items()))}")
    print(f"  budget min/med/max={min(budgets)}/{sorted(budgets)[len(budgets)//2]}/{max(budgets)}, truncated={trunc}/{len(sm)}")
    es_stop = {"el", "la", "un", "una", "en", "de", "con", "por", "para", "del", "los", "las"}
    flagged = [(k, v["sent"]) for k, v in sm.items() if len(set(re.findall(r"[a-z]+", my_norm(v["sent"]))) & es_stop) >= 3]
    print(f"  Spanish-flagged (>=3 ES stopwords): {len(flagged)}")
    for k, s in flagged[:5]:
        print(f"    {k}: {s!r}")


if __name__ == "__main__":
    main()
