"""Independent Stage 0 recount by ev-helium (zero imports from ev-opus's common.py, stage0.py, or gates0.py).
Re-hashes raw outputs, re-grades every row from raw_output, re-verifies no test rows, re-verifies pilot rule,
re-computes G0/GB/GX/allowed layers/sentence-type hits/cluster bootstraps, checks smoke-vs-real diffs,
and reports exact English-only vs either-language breakdowns including Spanish-correct-with-wrong-English-gloss."""
import collections
import hashlib
import json
import re
import unicodedata
from pathlib import Path
import numpy as np

EB = Path("/Users/guyma/code/projects/neuralese/experiments/event_boundary")
OUT = EB / "out"
SMOKE = EB / "out_smoke_r1"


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
    en_ok = int(g_en and not f_en)
    es_only = int(g_es and not g_en)
    either_ok = int((g_en or g_es) and not f_en and not f_es)
    return {
        "correct": en_ok,
        "named_foil": int(f_en),
        "spanish_correct": es_only,
        "named_foil_es": int(f_es),
        "either": either_ok,
        "both_g_en_and_f_en": int(g_en and f_en),
        "g_es_no_g_en_but_f": int(g_es and not g_en and (f_en or f_es)),
    }


def cluster_boot(vals, clusters, n_boot=10000, seed=42):
    v = np.asarray(vals, dtype=np.float64) * 100.0
    _, inv = np.unique(np.asarray(clusters), return_inverse=True)
    nc = int(inv.max()) + 1
    sums = np.bincount(inv, weights=v, minlength=nc)
    cnts = np.bincount(inv, minlength=nc)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, nc, size=(n_boot, nc))
    boots = sums[idx].sum(axis=1) / cnts[idx].sum(axis=1)
    return [round(float(v.mean()), 2), round(float(np.percentile(boots, 2.5)), 2), round(float(np.percentile(boots, 97.5)), 2)]


def main():
    # 1. File hashes & LOCK check
    raw_bytes = (OUT / "raw_stage0.jsonl").read_bytes()
    raw_sha = hashlib.sha256(raw_bytes).hexdigest()
    pilot_bytes = (OUT / "raw_pilot.jsonl").read_bytes()
    pilot_sha = hashlib.sha256(pilot_bytes).hexdigest()
    lock = json.loads((EB / "LOCK.json").read_text())
    lock_ok = {k: hashlib.sha256((EB / k).read_bytes()).hexdigest() == v for k, v in lock.items()}
    run_id = json.loads((OUT / "run_id.json").read_text())
    run_id_pilot = json.loads((OUT / "run_id_pilot.json").read_text())
    print("raw_stage0.jsonl sha256:", raw_sha)
    print("raw_pilot.jsonl  sha256:", pilot_sha)
    print("LOCK.json matches disk:", all(lock_ok.values()), lock_ok)
    print("run_id matches LOCK:", run_id == lock)
    print("run_id_pilot matches LOCK:", run_id_pilot == lock)

    # Load ground-truth data.jsonl
    truth = {}
    stories = {}
    for line in (EB / "data.jsonl").read_text().splitlines():
        r = json.loads(line)
        stories[r["story"]] = r
        for q in r["questions"]:
            truth[q["id"]] = (r["split"], r["story"], q)

    # 2. Independently recount PILOT
    p_rows = [json.loads(l) for l in pilot_bytes.decode().splitlines()]
    assert all(r["split"] == "train" and r["story"].startswith("train_") for r in p_rows)
    assert len({r["key"] for r in p_rows}) == len(p_rows)
    p_mismatch = 0
    p_scores = collections.defaultdict(list)
    p_either = collections.defaultdict(list)
    for r in p_rows:
        sp, st, q = truth[r["id"]]
        assert sp == "train" and st == r["story"]
        g = my_grade(r["raw_output"], q["golds"], q["foil"], q["answer_es"], q["foil_es"])
        if g["correct"] != r["correct"] or g["spanish_correct"] != r["spanish_correct"] or g["named_foil"] != r["named_foil"]:
            p_mismatch += 1
        p_scores[(r["prompt"], r["arm"], r["lang"], r["layer"])].append(g["correct"])
        p_either[(r["prompt"], r["arm"], r["lang"], r["layer"])].append(g["either"])
    print(f"\n=== PILOT RECOUNT (n_rows={len(p_rows)}, grade_mismatches={p_mismatch}) ===")
    for p in ("A", "B"):
        en_t = np.mean(p_scores[(p, "text", "en", None)]) * 100
        es_t = np.mean(p_scores[(p, "text", "es", None)]) * 100
        es_te = np.mean(p_either[(p, "text", "es", None)]) * 100
        own_en = {L: round(np.mean(p_scores[(p, "own_all", "es", L)]) * 100, 2) for L in (8, 10, 12, 14, 16)}
        own_ei = {L: round(np.mean(p_either[(p, "own_all", "es", L)]) * 100, 2) for L in (8, 10, 12, 14, 16)}
        print(f"  Prompt {p}: text_en={en_t:.2f}% text_es_en={es_t:.2f}% text_es_either={es_te:.2f}% own_es_en={own_en} own_es_either={own_ei}")
    top_a = max(np.mean(p_scores[("A", "own_all", "es", L)]) for L in (8, 10, 12, 14, 16))
    top_b = max(np.mean(p_scores[("B", "own_all", "es", L)]) for L in (8, 10, 12, 14, 16))
    print(f"  Best-layer diff B - A (en-only): {(top_b - top_a)*100:+.2f} pts (rule requires >= +5.0) -> KEEP {'B' if (top_b - top_a >= 0.05 - 1e-9 and np.mean(p_scores[('B','text','en',None)]) >= 0.8) else 'A'}")

    # 3. Independently recount STAGE 0
    rows = [json.loads(l) for l in raw_bytes.decode().splitlines()]
    keys = [r["key"] for r in rows]
    assert len(set(keys)) == len(rows), "Duplicate keys!"
    prompts = {r["prompt"] for r in rows}
    splits_seen = {r["split"] for r in rows}
    stories_seen = {r["story"] for r in rows}
    assert splits_seen == {"train", "val"}, splits_seen
    assert not any(s.startswith("test_") for s in stories_seen), "TEST LEAK!"
    assert prompts == {"A"}, prompts

    mismatches = []
    wrong_story_leak = 0
    # Store per-(split, arm, lang, layer, k) -> {qid: [vals]}
    en_tbl = collections.defaultdict(lambda: collections.defaultdict(list))
    ei_tbl = collections.defaultdict(lambda: collections.defaultdict(list))
    nf_tbl = collections.defaultdict(lambda: collections.defaultdict(list))
    nfe_tbl = collections.defaultdict(lambda: collections.defaultdict(list))
    sc_tbl = collections.defaultdict(lambda: collections.defaultdict(list))

    # Track real-token / prompt / answer sanity
    for r in rows:
        sp, st, q = truth[r["id"]]
        assert sp == r["split"] and st == r["story"]
        assert r["golds"] == q["golds"] and r["foil"] == q["foil"] and r["answer_es"] == q["answer_es"]
        if r["arm"] == "wrong_story":
            ws = stories[r["wrong_story_id"]]
            ws_golds = {g for qq in ws["questions"] for g in qq["golds"]}
            ws_tpls = {qq["template"] for qq in ws["questions"]}
            my_golds = {g for qq in stories[st]["questions"] for g in qq["golds"]}
            my_tpls = {qq["template"] for qq in stories[st]["questions"]}
            if (ws_golds & my_golds) or (ws_tpls & my_tpls):
                wrong_story_leak += 1
        g = my_grade(r["raw_output"], q["golds"], q["foil"], q["answer_es"], q["foil_es"])
        if (g["correct"] != r["correct"] or g["named_foil"] != r["named_foil"]
                or g["spanish_correct"] != r["spanish_correct"] or g["named_foil_es"] != r["named_foil_es"]):
            mismatches.append((r["key"], r["raw_output"], g, r))
        slot = (r["split"], r["arm"], r["lang"], r["layer"], r["k"])
        en_tbl[slot][r["id"]].append(g["correct"])
        ei_tbl[slot][r["id"]].append(g["either"])
        nf_tbl[slot][r["id"]].append(g["named_foil"])
        nfe_tbl[slot][r["id"]].append(g["named_foil_es"])
        sc_tbl[slot][r["id"]].append(g["spanish_correct"])

    print(f"\n=== STAGE 0 INTEGRITY (n_rows={len(rows)}) ===")
    print(f"  splits={sorted(splits_seen)}, n_stories={len(stories_seen)}, prompts={sorted(prompts)}")
    print(f"  grade_mismatches={len(mismatches)}, wrong_story_overlap_rows={wrong_story_leak}")

    IDS = {sp: sorted(qid for qid, (s, _, _) in truth.items() if s == sp) for sp in ("train", "val")}
    val_ids = IDS["val"]
    cl_story = [truth[i][1] for i in val_ids]
    cl_ans = [truth[i][2]["answer"] for i in val_ids]
    cl_tpl = [truth[i][2]["template"] for i in val_ids]

    def vec(tbl, sp, arm, lang=None, layer=None, k=None):
        d = tbl[(sp, arm, lang, layer, k)]
        assert sorted(d.keys()) == IDS[sp], (sp, arm, lang, layer, k, len(d))
        return np.array([np.mean(d[i]) for i in IDS[sp]], dtype=np.float64)

    def boot3(diff):
        return {
            "story": cluster_boot(diff, cl_story),
            "answer": cluster_boot(diff, cl_ans),
            "template": cluster_boot(diff, cl_tpl),
        }

    # G0
    en = vec(en_tbl, "val", "text", "en")
    es_en = vec(en_tbl, "val", "text", "es")
    es_ei = vec(ei_tbl, "val", "text", "es")
    bl_en = vec(en_tbl, "val", "blind")
    bl_ei = vec(ei_tbl, "val", "blind")
    ws_en = vec(en_tbl, "val", "wrong_story", "en")
    ws_ei = vec(ei_tbl, "val", "wrong_story", "en")
    print("\n=== G0 (VAL n=240) ===")
    print(f"  text_en={en.mean()*100:.2f}% ({int(en.sum())}/240)")
    print(f"  text_es_either={es_ei.mean()*100:.2f}% ({int(es_ei.sum())}/240) | text_es_en_only={es_en.mean()*100:.2f}% ({int(es_en.sum())}/240)")
    print(f"  blind_en={bl_en.mean()*100:.2f}% blind_either={bl_ei.mean()*100:.2f}%")
    print(f"  wrong_story_en={ws_en.mean()*100:.2f}% wrong_story_either={ws_ei.mean()*100:.2f}%")
    g0_pass = bool(en.mean() >= 0.8 and es_ei.mean() >= 0.7 and max(bl_en.mean(), ws_en.mean(), bl_ei.mean(), ws_ei.mean()) <= 0.2)
    g0_orig_pass = bool(en.mean() >= 0.8 and es_en.mean() >= 0.7 and max(bl_en.mean(), ws_en.mean()) <= 0.2)
    print(f"  G0_PASS (Amend 1)={g0_pass} | G0_PASS (original EN-only)={g0_orig_pass}")

    # GB
    gb_layers = (8, 12, 16, 20, 24)
    chosen_L = {}
    print("\n=== GB (VAL n=240, English-only) ===")
    for kind in ("detected", "random_mid", "uniform", "random_ends", "true_ends"):
        tr_scores = {L: round(vec(en_tbl, "train", kind, "en", L, 4).mean() * 100, 2) for L in gb_layers}
        best_L = max(gb_layers, key=lambda L: (vec(en_tbl, "train", kind, "en", L, 4).mean(), -L))
        chosen_L[kind] = best_L
        v4 = vec(en_tbl, "val", kind, "en", best_L, 4).mean() * 100
        v6 = vec(en_tbl, "val", kind, "en", best_L, 6).mean() * 100 if kind != "true_ends" else None
        ub = vec(en_tbl, "val", "block_" + kind, "en", None, 4).mean() * 100
        print(f"  {kind:12s}: train={tr_scores} -> best_L={best_L:2d} | val_k4={v4:.2f}% | val_k6={f'{v6:.2f}%' if v6 is not None else 'n/a'} | block_UB={ub:.2f}%")
    det = vec(en_tbl, "val", "detected", "en", chosen_L["detected"], 4)
    for nm, base, bar in (
        ("random_mid", vec(en_tbl, "val", "random_mid", "en", chosen_L["random_mid"], 4), 10),
        ("uniform", vec(en_tbl, "val", "uniform", "en", chosen_L["uniform"], 4), 10),
        ("blind", bl_en, 20),
        ("wrong_story", ws_en, 20),
        ("random_ends", vec(en_tbl, "val", "random_ends", "en", chosen_L["random_ends"], 4), 0),
    ):
        print(f"  det - {nm:12s}: {boot3(det - base)} (bar={bar})")
    # Also check ALL layers on val for GB (post-hoc check: did train pick a bad layer?)
    print("  GB all layers on val (k=4, post-hoc check):")
    for kind in ("detected", "random_mid", "uniform", "random_ends", "true_ends"):
        print(f"    {kind:12s}: " + " ".join(f"L{L}={vec(en_tbl,'val',kind,'en',L,4).mean()*100:.2f}%" for L in gb_layers))
    # Also check block_* all layers / k=4 foil rates and detected sentence positions!
    print("  block_true_ends val k=4:", f"{vec(en_tbl,'val','block_true_ends','en',None,4).mean()*100:.2f}%")
    print("  block_detected  val k=4:", f"{vec(en_tbl,'val','block_detected','en',None,4).mean()*100:.2f}%")

    # Independently recompute sentence-end types from tokens_stage0.json!
    toks = json.loads((OUT / "tokens_stage0.json").read_text())["val_en"]
    for k in (4, 6):
        cnt = collections.Counter()
        for sid in sorted(s for s in stories if s.startswith("val_")):
            st = stories[sid]
            off = toks[sid]["off"]
            surp = toks[sid]["surp"]
            # recompute sentence ends independently
            ends, pos = [], 0
            for sent in (s for ev in st["events"] for s in ev["en"]):
                assert st["en"][pos:pos + len(sent)] == sent
                end = pos + len(sent)
                ei = next(i for i, (_, v) in enumerate(off) if v >= end)
                assert off[ei][1] == end
                ends.append(ei)
                pos = end + 1
            sc = [float(np.mean(surp[ends[i - 1] + 1: ends[i - 1] + 6])) for i in range(1, len(ends))]
            top = sorted(range(len(sc)), key=lambda i: (-sc[i], i))[:k - 1]
            picked = sorted([ends[i] for i in top] + [ends[-1]])
            etype = {x: ("SETUP_end", "FACT_end", "CLOSE_end")[i % 3] for i, x in enumerate(ends)}
            for p in picked:
                cnt[etype[p]] += 1
        tot = sum(cnt.values())
        print(f"  detected k={k} sentence types (n={tot}): " + ", ".join(f"{a}={b} ({100*b/tot:.2f}%)" for a, b in sorted(cnt.items())))
    # Also check how many events have their FACT_end or CLOSE_end included in detected k=4 vs true_ends k=4
    # GX
    gx_layers = (8, 10, 12, 14, 16, 20, 24)
    print("\n=== GX (VAL n=240) ===")
    tr_gx = {L: round(vec(ei_tbl, "train", "own_all", "es", L).mean() * 100, 2) for L in gx_layers}
    rx = max(gx_layers, key=lambda L: (vec(ei_tbl, "train", "own_all", "es", L).mean(), -L))
    print(f"  train either by layer: {tr_gx} -> chosen rx=L{rx}")
    for L in gx_layers:
        es_ei_L = vec(ei_tbl, "val", "own_all", "es", L)
        es_en_L = vec(en_tbl, "val", "own_all", "es", L)
        en_L = vec(en_tbl, "val", "own_all", "en", L)
        es_sc_L = vec(sc_tbl, "val", "own_all", "es", L)
        nf_L = vec(nf_tbl, "val", "own_all", "es", L)
        nfe_L = vec(nfe_tbl, "val", "own_all", "es", L)
        either_foil_L = np.array([max(a, b) for a, b in zip(nf_L, nfe_L)])
        print(f"  L{L:2d}: es_either={es_ei_L.mean()*100:5.2f}% | es_en_only={es_en_L.mean()*100:5.2f}% | es_only_ans={es_sc_L.mean()*100:5.2f}% | foil_en={nf_L.mean()*100:4.2f}% foil_es={nfe_L.mean()*100:4.2f}% | own_en={en_L.mean()*100:5.2f}%")
    x_ei = vec(ei_tbl, "val", "own_all", "es", rx)
    x_en = vec(en_tbl, "val", "own_all", "es", rx)
    print(f"  GX rx=L{rx} either - blind_either: {boot3(x_ei - bl_ei)}")
    print(f"  GX rx=L{rx} either - wrong_either: {boot3(x_ei - ws_ei)}")
    print(f"  GX rx=L{rx} EN-only - blind_en:    {boot3(x_en - bl_en)}")
    print(f"  GX rx=L{rx} EN-only - wrong_en:    {boot3(x_en - ws_en)}")
    gx_pass_ei = bool(x_ei.mean() >= 0.6 and all(b[1] > 0 for b in boot3(x_ei - bl_ei).values()) and (x_ei - bl_ei).mean()*100 >= 40
                      and all(b[1] > 0 for b in boot3(x_ei - ws_ei).values()) and (x_ei - ws_ei).mean()*100 >= 40)
    gx_pass_en = bool(x_en.mean() >= 0.6 and (x_en - bl_en).mean()*100 >= 40 and (x_en - ws_en).mean()*100 >= 40)
    print(f"  GX_PASS (Amend 1 either)={gx_pass_ei} | GX_PASS (orig EN-only)={gx_pass_en}")
    # Check binding (correct - foil) at L8 own_all es!
    nf8 = vec(nf_tbl, "val", "own_all", "es", 8)
    nfe8 = vec(nfe_tbl, "val", "own_all", "es", 8)
    f_ei8 = np.array([1.0 if (a > 0 or b > 0) else 0.0 for a, b in zip(nf8, nfe8)])
    print(f"  GX L8 binding (either): correct={x_ei.mean()*100:.2f}% foil={f_ei8.mean()*100:.2f}% diff={boot3(x_ei - f_ei8)}")
    print(f"  GX L8 binding (EN-only): correct={x_en.mean()*100:.2f}% foil={nf8.mean()*100:.2f}% diff={boot3(x_en - nf8)}")

    # Check either-language outputs with wrong English gloss in val text_es and own_all es L8
    print("\n=== RAW OUTPUT AUDIT: text_es and own_all es L8 ===")
    for arm, lang, ly in [("text", "es", None), ("own_all", "es", 8)]:
        rs = [r for r in rows if r["split"] == "val" and r["arm"] == arm and r["lang"] == lang and r["layer"] == ly]
        es_only_rs = [r for r in rs if r["spanish_correct"] == 1 and r["named_foil"] == 0 and r["named_foil_es"] == 0]
        both_lang_gloss = [r for r in es_only_rs if "(" in r["raw_output"] or ")" in r["raw_output"]]
        print(f"  {arm} {lang} L{ly}: total={len(rs)} en_ok={sum(r['correct'] for r in rs)} es_only_no_foil={len(es_only_rs)} with_parens_gloss={len(both_lang_gloss)}")
        for r in both_lang_gloss[:6]:
            print(f"    gloss sample: {r['id']} gold={r['golds']} es={r['answer_es']} out={r['raw_output']!r}")
        for r in es_only_rs[:5]:
            print(f"    es_only sample: {r['id']} gold={r['golds']} es={r['answer_es']} out={r['raw_output']!r}")

    # 4. Smoke vs real diff check (question (a) from ev-opus)
    print("\n=== SMOKE (r1) vs STAGE 0 (r2) TRAIN DIFF ===")
    s_rows = [json.loads(l) for l in (SMOKE / "raw_stage0.jsonl").read_text().splitlines()]
    s_map = {(r["id"], r["arm"], r["lang"], r["layer"], r["k"], r["seed"]): r for r in s_rows if r["arm"] != "wrong_story"}
    r_map = {(r["id"], r["arm"], r["lang"], r["layer"], r["k"], r["seed"]): r for r in rows if r["split"] == "train" and r["arm"] != "wrong_story"}
    shared = sorted(set(s_map) & set(r_map))
    diffs = [k for k in shared if s_map[k]["raw_output"] != r_map[k]["raw_output"]]
    grade_diffs = [k for k in shared if s_map[k]["correct"] != r_map[k]["correct"] or s_map[k]["spanish_correct"] != r_map[k]["spanish_correct"]]
    print(f"  shared={len(shared)} text_diffs={len(diffs)} grade_diffs={len(grade_diffs)}")
    for k in diffs[:20]:
        a, b = s_map[k], r_map[k]
        print(f"    {k}: smoke={a['raw_output']!r} (c={a['correct']},sc={a['spanish_correct']}) vs real={b['raw_output']!r} (c={b['correct']},sc={b['spanish_correct']})")

    # Also check: in G0/GB/GX what were the exact raw outputs for the 1 blind & 2 wrong_story hits?
    print("\n=== BLIND / WRONG_STORY / DETECTED HITS (VAL) ===")
    for arm, lang, ly, k in [("blind", None, None, None), ("wrong_story", "en", None, None), ("detected", "en", chosen_L["detected"], 4), ("true_ends", "en", chosen_L["true_ends"], 4)]:
        hits = [r for r in rows if r["split"] == "val" and r["arm"] == arm and r["lang"] == lang and r["layer"] == ly and r["k"] == k and (r["correct"] or r["spanish_correct"])]
        print(f"  {arm} L{ly} k={k}: {len(hits)} hits")
        for r in hits[:5]:
            print(f"    {r['id']} gold={r['golds']} es={r['answer_es']} out={r['raw_output']!r}")
    # Also check sample failures for detected & block_detected
    print("  Sample block_detected outputs:")
    for r in [r for r in rows if r["split"] == "val" and r["arm"] == "block_detected"][:8]:
        print(f"    {r['id']} gold={r['golds']} out={r['raw_output']!r} c={r['correct']}")
    print("  Sample detected L" + str(chosen_L["detected"]) + " outputs:")
    for r in [r for r in rows if r["split"] == "val" and r["arm"] == "detected" and r["layer"] == chosen_L["detected"] and r["k"] == 4][:8]:
        print(f"    {r['id']} gold={r['golds']} out={r['raw_output']!r} c={r['correct']}")


if __name__ == "__main__":
    main()
