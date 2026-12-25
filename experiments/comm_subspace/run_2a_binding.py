"""Part 2A-ii: Clean 2x2 factorial L13->L10 two-fact binding rescue.

Implements ALL AUDIT_r1-r4 rulings (A1-A4, C1-C4, C8-C10, D2, D4, E3-E7):
  - C1: Seeded, relation-stratified token-pair matching (exact k_rel per relation across single_fact & two_fact).
  - C3: Exact Exp D followup.py placement ("Fact:" + one " Entity" per state + post).
  - E3: Time-sliced resume (--max-hold-s default 1500s = 25 min) for single_fact & two_fact; atomic per-config val_progress/<cfg>.jsonl;
        optional --pause-after-cfgs N for deterministic interrupt-and-resume smoke proof.
  - E4: Winner selection ONLY after all 101 configs complete (fixed config order for ties); test runs ONCE (test_done.flag);
        cached sufficient stats + eval tensors verified by SHA-256 of fit inputs.
  - E5: Explicit --full or --smoke required (mutually exclusive); refuses overwrite of completed full results;
        prints mode, item counts, and split hashes BEFORE taking GPU lock; writes `mode` and `smoke` into every row.
  - E6: Stops cleanly if RSS exceeds 18.0 GB.
  - E7: Logs lock_wait_s and lock_hold_s separately in summary.json.
"""
import argparse
import collections
import gc
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import make_prompt_cache
from transformers import AutoTokenizer

HERE = Path(__file__).resolve().parent
EXP = HERE.parent
sys.path.insert(0, str(HERE))
import common as cm

T3 = json.load(open(EXP / "deep_name/data/templates.json"))
T0 = {k: v[0] for k, v in T3.items()}
fill = lambda t, x: (lambda z: z[0].upper() + z[1:])(t.replace("{subject}", x))


def load_facts():
    facts = [json.loads(l) for l in open(EXP / "deep_name/data/facts.jsonl")]
    ours = {cm.norm(re.sub(r"\(.*?\)", "", json.loads(l)["name"])) for l in open(EXP / "concept_gap/entities.jsonl")}
    return [f for f in facts if cm.norm(re.sub(r"^the (novel|film|book) ", "", f["subject"])) not in ours]


def ctx_single(f):
    return fill(T3[f["relation"]][1], f["subject"]) + f" {f['object']}.\nFact: " + f["subject"]


def stmt_pair(fa, fb, first):
    sa = fill(T3[fa["relation"]][1], fa["subject"]) + f" {fa['object']}."
    sb = fill(T3[fb["relation"]][1], fb["subject"]) + f" {fb['object']}."
    return (" ".join((sa, sb) if first else (sb, sa))) + "\nFact: " + fa["subject"]


def bind_msg(it):
    sa = fill(T3[it["relation"]][1], it["name_a"]) + f" {it['object_a']}."
    sb = fill(T3[it["relation"]][1], it["name_b"]) + f" {it['object_b']}."
    return (" ".join((sa, sb) if it["asked_first"] else (sb, sa))) + "\nFact: " + it["name_a"]


def build_stratified_token_plan(facts, single_ix, two_pairs, tq, tk_p, seed=20261224):
    def aligned_for_text(t):
        eq = [v for _, v in tq._tokenizer(t, return_offsets_mapping=True)["offset_mapping"]]
        ep = [v for _, v in tk_p._tokenizer(t, return_offsets_mapping=True)["offset_mapping"]]
        c = sorted((set(eq) & set(ep)) - {0, eq[0], ep[0]})
        return [eq.index(z) for z in c], [ep.index(z) for z in c]

    single_by_rel = collections.defaultdict(list)
    single_texts = []
    single_fact_rel = collections.Counter()
    for t_i, fi in enumerate(single_ix):
        t = ctx_single(facts[fi])
        single_texts.append(t)
        rel = facts[fi]["relation"]
        single_fact_rel[rel] += 1
        qi, pi = aligned_for_text(t)
        for q, p in zip(qi, pi):
            single_by_rel[rel].append((t_i, q, p))

    two_by_rel = collections.defaultdict(list)
    two_texts = []
    two_fact_rel = collections.Counter()
    for t_i, (fa_i, fb_i, first) in enumerate(two_pairs):
        t = stmt_pair(facts[fa_i], facts[fb_i], first)
        two_texts.append(t)
        rel = facts[fa_i]["relation"]
        two_fact_rel[rel] += 2
        qi, pi = aligned_for_text(t)
        for q, p in zip(qi, pi):
            two_by_rel[rel].append((t_i, q, p))

    rng = np.random.default_rng(seed)
    all_rels = sorted(set(single_by_rel) | set(two_by_rel))
    s_plan = collections.defaultdict(list)
    t_plan = collections.defaultdict(list)
    per_rel_stats = {}
    slot = 0
    for rel in all_rels:
        ls = single_by_rel[rel]
        lt = two_by_rel[rel]
        k_rel = min(len(ls), len(lt))
        per_rel_stats[rel] = dict(
            single_facts_avail=int(single_fact_rel[rel]),
            two_facts_avail=int(two_fact_rel[rel]),
            single_toks_avail=len(ls),
            two_toks_avail=len(lt),
            toks_kept=int(k_rel),
        )
        if k_rel == 0:
            continue
        si_pick = rng.choice(len(ls), size=k_rel, replace=False) if len(ls) > k_rel else np.arange(k_rel)
        ti_pick = rng.choice(len(lt), size=k_rel, replace=False) if len(lt) > k_rel else np.arange(k_rel)
        for j, (a_idx, b_idx) in enumerate(zip(si_pick, ti_pick)):
            st_i, sq, sp = ls[int(a_idx)]
            tt_i, tq_, tp_ = lt[int(b_idx)]
            s_plan[st_i].append((slot + j, sq, sp))
            t_plan[tt_i].append((slot + j, tq_, tp_))
        slot += k_rel

    return dict(
        single_texts=single_texts,
        two_texts=two_texts,
        s_plan=s_plan,
        t_plan=t_plan,
        total_toks=int(slot),
        per_rel_stats=per_rel_stats,
    )


def extract_planned_f16(model, tk, texts, plan, layer, use_q, batch=32):
    total = max((s_i for entries in plan.values() for s_i, _, _ in entries), default=-1) + 1
    d = model.args.hidden_size
    out = np.zeros((total, d), dtype=np.float16)
    active_ix = sorted(plan.keys())
    enc = {i: tk._tokenizer(texts[i], add_special_tokens=True)["input_ids"] for i in active_ix}
    by = collections.defaultdict(list)
    for i in active_ix:
        by[len(enc[i])].append(i)
    m = model.model
    for ix in by.values():
        for k in range(0, len(ix), batch):
            b = ix[k : k + batch]
            h = m.embed_tokens(mx.array([enc[i] for i in b]))
            mask = create_attention_mask(h, None)
            for li, ly in enumerate(m.layers[: layer + 1]):
                if li == layer:
                    st = h.astype(mx.float16)
                    break
                h = ly(h, mask, None)
            mx.eval(st)
            a = np.array(st)
            for j, i in enumerate(b):
                for s_i, q_pos, p_pos in plan[i]:
                    out[s_i] = a[j][q_pos if use_q else p_pos]
    return out


def extract_msg_f16(model, tk, texts, layer, batch=32):
    enc = [tk._tokenizer(t, add_special_tokens=True)["input_ids"] for t in texts]
    by = collections.defaultdict(list)
    for i, x in enumerate(enc):
        by[len(x)].append(i)
    out = [None] * len(texts)
    m = model.model
    for ix in by.values():
        for k in range(0, len(ix), batch):
            b = ix[k : k + batch]
            h = m.embed_tokens(mx.array([enc[i] for i in b]))
            mask = create_attention_mask(h, None)
            for li, ly in enumerate(m.layers[: layer + 1]):
                if li == layer:
                    st = h[:, 1:].astype(mx.float16)
                    break
                h = ly(h, mask, None)
            mx.eval(st)
            a = np.array(st)
            for j, i in enumerate(b):
                out[i] = a[j]
    return out


def make_bind_prompt_ids(tk, rel, kz):
    enc = lambda s: tk._tokenizer(s, add_special_tokens=False)["input_ids"]
    pre = enc("Fact:")
    en = enc(" Entity")
    assert len(en) == 1
    post = T0[rel].split("{subject}")[1]
    return pre + en * kz + enc(post), len(pre)


def place_bind(model, tk, items, Z_list, layer, batch=32):
    pairs = [make_bind_prompt_ids(tk, it["relation"], len(z)) for it, z in zip(items, Z_list)]
    ids_l = [p[0] for p in pairs]
    pre_lens = [p[1] for p in pairs]
    by = collections.defaultdict(list)
    for i, x in enumerate(ids_l):
        by[(len(x), pre_lens[i], len(Z_list[i]))].append(i)
    out = [None] * len(items)
    m = model.model
    for (L, pre_len, kz), ix in by.items():
        for k in range(0, len(ix), batch):
            b = ix[k : k + batch]
            cache = make_prompt_cache(model)
            h = m.embed_tokens(mx.array([ids_l[i] for i in b]))
            mask = create_attention_mask(h, cache[0])
            for li, (ly, c) in enumerate(zip(m.layers, cache)):
                if li == layer:
                    h[:, pre_len : pre_len + kz] = mx.array(np.stack([Z_list[i] for i in b])).astype(h.dtype)
                h = ly(h, mask, c)
            z = m.norm(h[:, -1:])
            z = m.embed_tokens.as_linear(z) if model.args.tie_word_embeddings else model.lm_head(z)
            y = mx.argmax(z[:, 0], -1)[:, None]
            seq = [y]
            for _ in range(9):
                y = mx.argmax(model(y, cache=cache)[:, -1:], -1)
                seq.append(y)
            g = np.array(mx.concatenate(seq, 1))
            for j, i in enumerate(b):
                out[i] = tk.decode(g[j].tolist()).split("\n")[0]
    return out


def summarize_bind(ha, hb, items, ci=0.975):
    cl = np.array([it["cluster_id"] for it in items])
    fst = np.array([it["asked_first"] for it in items], dtype=bool)
    yr = np.array([it["is_year"] for it in items], dtype=bool)
    gap = ha - hb
    return dict(
        asked=cm.boot_ci(ha, cl, ci=ci),
        other=cm.boot_ci(hb, cl, ci=ci),
        gap=cm.boot_ci(gap, cl, ci=ci),
        gap_first=cm.boot_ci(gap[fst], cl[fst], ci=ci),
        gap_second=cm.boot_ci(gap[~fst], cl[~fst], ci=ci),
        asked_years=cm.boot_ci(ha[yr], cl[yr], ci=0.95),
        asked_words=cm.boot_ci(ha[~yr], cl[~yr], ci=0.95),
        gap_years=cm.boot_ci(gap[yr], cl[yr], ci=0.95),
        gap_words=cm.boot_ci(gap[~yr], cl[~yr], ci=0.95),
    )


def save_list_f16(path, arr_list, input_hash):
    tmp = Path(str(path) + ".tmp.npz")
    lens = np.array([len(a) for a in arr_list], dtype=np.int32)
    flat = np.concatenate(arr_list).astype(np.float16)
    np.savez(tmp, flat=flat, lens=lens, input_hash=np.array([input_hash]))
    os.replace(tmp, path)


def load_list_f16(path, expected_hash):
    d = np.load(path, allow_pickle=False)
    assert str(d["input_hash"][0]) == expected_hash, f"Hash mismatch loading {path}"
    flat, lens = d["flat"], d["lens"]
    out, cur = [], 0
    for L in lens:
        out.append(flat[cur : cur + int(L)])
        cur += int(L)
    return out


def atomic_write_jsonl(path, rows):
    tmp = Path(str(path) + ".tmp")
    with open(tmp, "w", buffering=1) as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")
    os.replace(tmp, path)


def compute_input_hash(vc, mode, is_smoke, single_ix, two_pairs, val_bind, test_bind):
    payload = json.dumps(
        dict(vc=vc, mode=mode, smoke=is_smoke, single=single_ix, two=two_pairs, val=[it["item_id"] for it in val_bind], test=[it["item_id"] for it in test_bind]),
        separators=(",", ":"),
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--vc", choices=["unseen_values", "all_values"], default="unseen_values")
    ap.add_argument("--mode", choices=["ceilings", "single_fact", "two_fact", "refs"], required=True)
    mg = ap.add_mutually_exclusive_group(required=True)  # E5
    mg.add_argument("--full", action="store_true")
    mg.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-hold-s", type=float, default=1500.0)  # E3: 25 min default
    ap.add_argument("--pause-after-cfgs", type=int, default=0)  # smoke interrupt test hook
    ap.add_argument("--stop-by", default=None)  # Round 6: HH:MM local stop deadline
    ap.add_argument("--min-avail-gb", type=float, default=40.0)  # Round 6: free-RAM floor
    ap.add_argument("--out-subdir", default=None)
    args = ap.parse_args()
    t0 = time.time()
    stop_dt = cm.parse_stop_by(args.stop_by)

    is_smoke = bool(args.smoke)
    mode_str = "smoke" if is_smoke else "full"
    facts = load_facts()
    sp = json.load(open(HERE / "splits_2a.json"))
    bi = json.load(open(HERE / "binding_items.json"))

    if is_smoke:
        mp_set = set(sp["map_pool"])
        vt_set = set(sp["val"]) | set(sp["test"])
        single_ix = sp["smoke_fit"][:120]
        assert all(i in mp_set and i not in vt_set for i in single_ix)
        two_pairs = [(single_ix[j], single_ix[j + 1], j % 2 == 0) for j in range(0, len(single_ix) - 1, 2)]
        val_bind = bi["smoke_bind"][:12]
        test_bind = bi["smoke_bind"][12:24]
        out_dir = HERE / (args.out_subdir or f"results_2a_binding_smoke/{args.vc}_{args.mode}")
    else:
        single_ix = bi["unseen_map_pool"] if args.vc == "unseen_values" else sp["map_pool"]
        two_pairs = bi["two_pairs_unseen"] if args.vc == "unseen_values" else bi["two_pairs_all"]
        val_bind = bi["val_bind"]
        test_bind = bi["test_bind"]
        out_dir = HERE / (args.out_subdir or f"results_2a_binding/{args.vc}_{args.mode}")

    # E5: refuse to overwrite completed full results
    if (not is_smoke) and (out_dir / "test_done.flag").exists():
        raise FileExistsError(f"Refusing to overwrite completed FULL output: {out_dir}")
    if (not is_smoke) and (not args.resume) and (out_dir / "summary.json").exists():
        raise FileExistsError(f"Refusing to overwrite existing FULL output (use --resume if partial): {out_dir}")

    in_hash = compute_input_hash(args.vc, args.mode, is_smoke, single_ix, two_pairs, val_bind, test_bind)
    # E5: print mode, counts, and split hashes BEFORE taking GPU lock
    print(
        f"[PREFLIGHT] run_2a_binding vc={args.vc} run_mode={args.mode} mode={mode_str} smoke={is_smoke} resume={args.resume} "
        f"single={len(single_ix)} two_pairs={len(two_pairs)} val_bind={len(val_bind)} test_bind={len(test_bind)} "
        f"test_bind_hash={bi['test_bind_hash'][:12]} input_hash={in_hash[:12]} out={out_dir}",
        flush=True,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    msg_val = [bind_msg(it) for it in val_bind]
    msg_te = [bind_msg(it) for it in test_bind]
    full_specs, low_specs = cm.build_config_specs()
    all_specs = full_specs + low_specs

    class _TW:
        def __init__(self, t):
            self._tokenizer = t

    def make_rows(items, split_name, corpus, lp, arm, cfg, txts):
        ha = np.array([cm.hit_expd(t, it["object_a"], it["aliases_a"]) for t, it in zip(txts, items)], dtype=float)
        hb = np.array([cm.hit_expd(t, it["object_b"], it["aliases_b"]) for t, it in zip(txts, items)], dtype=float)
        rows = []
        for i, (it, t) in enumerate(zip(items, txts)):
            rows.append(
                dict(
                    item_id=it["item_id"],
                    cluster_id=it["cluster_id"],
                    split=split_name,
                    mode=mode_str,
                    smoke=is_smoke,
                    value_cond=args.vc,
                    corpus=corpus,
                    layer_pair=lp,
                    arm=arm,
                    config=cfg,
                    relation=it["relation"],
                    is_year=it["is_year"],
                    asked_first=it["asked_first"],
                    name_a=it["name_a"],
                    want=it["object_a"],
                    other=it["object_b"],
                    got=t,
                    hit_asked=int(ha[i]),
                    hit_other=int(hb[i]),
                )
            )
        return ha, hb, rows

    with cm.gpu_lock(stop_dt=stop_dt, min_avail_gb=args.min_avail_gb) as lk:
        cm.apply_mlx_caps(cache_gb=2.0, mem_gb=16.0)  # Round 6 caps BEFORE any model load
        if args.mode == "ceilings":
            raw_fh = open(out_dir / "raw.jsonl", "w", buffering=1)
            try:
                pm, tk = cm.load_local_model(cm.RECIPIENT_MODEL)
                en_ids = [tk._tokenizer(m + T0[it["relation"]].split("{subject}")[1], add_special_tokens=False)["input_ids"] for m, it in zip(msg_te, test_bind)]
                by = collections.defaultdict(list)
                for i, x in enumerate(en_ids):
                    by[len(x)].append(i)
                en_txts = [None] * len(en_ids)
                for ix in by.values():
                    for k in range(0, len(ix), 32):
                        b = ix[k : k + 32]
                        c = make_prompt_cache(pm)
                        h = pm.model.embed_tokens(mx.array([en_ids[i] for i in b]))
                        mask = create_attention_mask(h, c[0])
                        for ly, cc in zip(pm.model.layers, c):
                            h = ly(h, mask, cc)
                        z = pm.model.norm(h[:, -1:])
                        z = pm.model.embed_tokens.as_linear(z) if pm.args.tie_word_embeddings else pm.lm_head(z)
                        y = mx.argmax(z[:, 0], -1)[:, None]
                        seq = [y]
                        for _ in range(9):
                            y = mx.argmax(pm(y, cache=c)[:, -1:], -1)
                            seq.append(y)
                        g = np.array(mx.concatenate(seq, 1))
                        for j, i in enumerate(b):
                            en_txts[i] = tk.decode(g[j].tolist()).split("\n")[0]
                ha_en, hb_en, r_en = make_rows(test_bind, "test_bind", "english", "EN", "english", "english", en_txts)
                for r in r_en:
                    raw_fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                summary = dict(mode=mode_str, smoke=is_smoke, english=summarize_bind(ha_en, hb_en, test_bind))
                for lay in (10, 6):
                    PMT = extract_msg_f16(pm, tk, msg_te, lay)
                    tx = place_bind(pm, tk, test_bind, [z.astype(np.float32) for z in PMT], lay)
                    ha_o, hb_o, r_o = make_rows(test_bind, "test_bind", "phi_own", f"phi_own_L{lay}", f"phi_own_L{lay}", f"phi_own_L{lay}", tx)
                    for r in r_o:
                        raw_fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                    summary[f"phi_own_L{lay}"] = summarize_bind(ha_o, hb_o, test_bind)
                summary["phi_own_L10_ok"] = bool(summary["phi_own_L10"]["asked"][0] >= 0.80)
                summary["lock_wait_s"] = lk["lock_wait_s"]
                summary["lock_hold_s"] = round(time.time() - lk["lock_acquired_at"], 2)
                summary["wall_seconds"] = round(time.time() - t0, 2)
                summary["peak_rss_gb"] = cm.check_rss_limit(18.0)
                summary["mlx_peak_gb"] = cm.mlx_peak_gb()
                raw_fh.flush()
                json.dump(summary, open(out_dir / "summary.json", "w"), indent=2)
                open(out_dir / "test_done.flag", "w").write(f"done input_hash={in_hash}\n")
                cm.say(t0, f"[ceilings] phi_own_L10={summary['phi_own_L10']['asked'][0]:.3f} ok={summary['phi_own_L10_ok']} wait={lk['lock_wait_s']}s hold={summary['lock_hold_s']}s rss={summary['peak_rss_gb']}GB mlx={summary['mlx_peak_gb']}GB")
            finally:
                raw_fh.close()

        elif args.mode in ("single_fact", "two_fact"):
            cache_dir = out_dir / "state_cache"
            prog_dir = out_dir / "val_progress"
            cache_dir.mkdir(exist_ok=True)
            prog_dir.mkdir(exist_ok=True)
            stats_path = cache_dir / "stats.npz"
            qmv_path = cache_dir / "qmv.npz"
            qmt_path = cache_dir / "qmt.npz"
            meta_path = cache_dir / "meta.json"

            prog_meta_path = prog_dir / "meta.json"
            common_sha = cm.file_sha256(HERE / "common.py")
            script_sha = cm.file_sha256(__file__)
            existing_prog = list(prog_dir.glob("*.jsonl")) or ([prog_meta_path] if prog_meta_path.exists() else [])
            if existing_prog and not args.resume:  # F3
                raise FileExistsError(f"Refusing to start with existing val_progress/ without --resume: {prog_dir}")
            if existing_prog and args.resume:  # F3
                assert prog_meta_path.exists(), f"Missing {prog_meta_path}; cannot safely resume val_progress/"
                pm_ = json.load(open(prog_meta_path))
                assert pm_["input_hash"] == in_hash, f"val_progress input_hash mismatch: {pm_['input_hash']} != {in_hash}"
                assert pm_["common_sha256"] == common_sha, f"common.py sha256 changed since val_progress started"
                assert pm_["script_sha256"] == script_sha, f"run_2a_binding.py sha256 changed since val_progress started"
            if not prog_meta_path.exists():
                json.dump(dict(input_hash=in_hash, common_sha256=common_sha, script_sha256=script_sha, vc=args.vc, corpus=args.mode, mode=mode_str), open(prog_meta_path, "w"), indent=2)

            have_cache = all(p.exists() for p in (stats_path, qmv_path, qmt_path, meta_path))
            if have_cache and args.resume:
                meta = json.load(open(meta_path))
                assert meta["input_hash"] == in_hash, f"Cache hash mismatch: {meta['input_hash']} != {in_hash}"
                st = cm.LinearStats.load_stats(stats_path, in_hash)
                QMV = load_list_f16(qmv_path, in_hash)
                QMT = load_list_f16(qmt_path, in_hash)
                k_fit_strat = meta["k_fit_stratified"]
                per_rel_stats = meta["per_rel_stats"]
                cm.say(t0, f"[{args.vc}/{args.mode}] Loaded verified cache input_hash={in_hash[:12]} rss={cm.peak_rss_gb()}GB")
                pm, tk = cm.load_local_model(cm.RECIPIENT_MODEL)
            else:
                tq_cpu = _TW(AutoTokenizer.from_pretrained(cm.DONOR_MODEL, local_files_only=True))
                tk_cpu = _TW(AutoTokenizer.from_pretrained(cm.RECIPIENT_MODEL, local_files_only=True))
                plan = build_stratified_token_plan(facts, single_ix, two_pairs, tq_cpu, tk_cpu)
                texts = plan["single_texts"] if args.mode == "single_fact" else plan["two_texts"]
                my_plan = plan["s_plan"] if args.mode == "single_fact" else plan["t_plan"]
                k_fit_strat = plan["total_toks"]
                per_rel_stats = plan["per_rel_stats"]
                cm.say(t0, f"[{args.vc}/{args.mode}] stratified K_fit={k_fit_strat} rels={len(per_rel_stats)}")

                qm, tq = cm.load_local_model(cm.DONOR_MODEL)
                Xq = extract_planned_f16(qm, tq, texts, my_plan, 13, use_q=True)
                assert np.isfinite(Xq).all(), "Non-finite Qwen float16 binding states!"
                QMV = extract_msg_f16(qm, tq, msg_val, 13)
                QMT = extract_msg_f16(qm, tq, msg_te, 13)
                del qm
                mx.clear_cache()
                gc.collect()
                cm.check_rss_limit(18.0)
                cm.say(t0, f"[{args.vc}/{args.mode}] Qwen extracted Xq={Xq.shape} rss={cm.peak_rss_gb()}GB mlx={cm.mlx_peak_gb()}GB")

                pm, tk = cm.load_local_model(cm.RECIPIENT_MODEL)
                Yp = extract_planned_f16(pm, tk, texts, my_plan, 10, use_q=False)
                assert np.isfinite(Yp).all(), "Non-finite Phi float16 binding states!"
                st = cm.LinearStats(Xq, Yp)
                del Xq, Yp
                gc.collect()
                cm.check_rss_limit(18.0)
                st.save_stats(stats_path, in_hash)
                save_list_f16(qmv_path, QMV, in_hash)
                save_list_f16(qmt_path, QMT, in_hash)
                json.dump(dict(input_hash=in_hash, k_fit_stratified=k_fit_strat, per_rel_stats=per_rel_stats, vc=args.vc, corpus=args.mode, mode=mode_str), open(meta_path, "w"), indent=2)
                cm.say(t0, f"[{args.vc}/{args.mode}] Cached stats & states input_hash={in_hash[:12]} rss={cm.peak_rss_gb()}GB mlx={cm.mlx_peak_gb()}GB")

            W_all = cm.fit_all_weights(st, all_specs)
            cm.check_rss_limit(18.0)
            cm.say(t0, f"[{args.vc}/{args.mode}] Fitted 101 configs rss={cm.peak_rss_gb()}GB")

            # Time-sliced VAL sweep (E3)
            done_this_hold = 0
            for spec in all_specs:
                nm = cm.config_name(spec)
                cfg_file = prog_dir / f"{nm}.jsonl"
                if cfg_file.exists():
                    continue
                Zv = [cm.apply_map(v.astype(np.float32), st.mx, st.my, W_all[nm]) for v in QMV]
                tx = place_bind(pm, tk, val_bind, Zv, 10)
                _, _, rows = make_rows(val_bind, "val_bind", args.mode, "L13_to_L10", f"val_{nm}", nm, tx)
                atomic_write_jsonl(cfg_file, rows)
                mx.clear_cache()  # Round 6: clear cache after each config
                done_this_hold += 1
                rss_now = cm.check_rss_limit(18.0)
                n_done = sum(1 for s_ in all_specs if (prog_dir / f"{cm.config_name(s_)}.jsonl").exists())
                if done_this_hold <= 5 or n_done % 20 == 0:
                    cm.say(t0, f"[{args.vc}/{args.mode}] cfg {n_done}/{len(all_specs)} ({nm}) rss={rss_now:.2f}GB {cm.mlx_mem_str()} avail={cm.avail_mem_gb():.1f}GB")
                hold_s = time.time() - lk["lock_acquired_at"]
                if cm.should_stop(stop_dt):
                    cm.say(t0, f"[{args.vc}/{args.mode}] PAUSED_FOR_STOP_BY ({args.stop_by}) completed={n_done}/{len(all_specs)} wait={lk['lock_wait_s']}s hold={hold_s:.1f}s")
                    return
                if (args.pause_after_cfgs > 0 and done_this_hold >= args.pause_after_cfgs and n_done < len(all_specs)) or (hold_s >= args.max_hold_s and n_done < len(all_specs)):
                    cm.say(t0, f"[{args.vc}/{args.mode}] PAUSED_FOR_RESUME completed={n_done}/{len(all_specs)} wait={lk['lock_wait_s']}s hold={hold_s:.1f}s")
                    return

            # Verify ALL 101 configs complete (E4)
            missing = [cm.config_name(s_) for s_ in all_specs if not (prog_dir / f"{cm.config_name(s_)}.jsonl").exists()]
            assert not missing, f"Missing val configs: {missing[:5]}"

            # F1: release lock and pause before test unless current hold is under 300s
            hold_pre_test = time.time() - lk["lock_acquired_at"]
            if hold_pre_test >= 300.0:
                cm.say(t0, f"[{args.vc}/{args.mode}] PAUSED_BEFORE_TEST (F1) all 101 val configs done; hold={hold_pre_test:.1f}s >= 300s")
                return

            # F2: preserve any prior partial raw.jsonl before writing test_started.flag
            raw_path = out_dir / "raw.jsonl"
            t_start_flag = out_dir / "test_started.flag"
            t_done_flag = out_dir / "test_done.flag"
            if t_start_flag.exists() and not t_done_flag.exists():
                if raw_path.exists():
                    n_p = 1
                    while (out_dir / f"raw.partial_{n_p}.jsonl").exists():
                        n_p += 1
                    part_p = out_dir / f"raw.partial_{n_p}.jsonl"
                    os.replace(raw_path, part_p)
                    cm.say(t0, f"[{args.vc}/{args.mode}] [F2] RERUN after partial test; preserved {part_p.name}")
                else:
                    cm.say(t0, f"[{args.vc}/{args.mode}] [F2] RERUN after partial test (no prior raw.jsonl found)")
            with open(t_start_flag, "a") as tfh:
                tfh.write(f"started time={time.time():.1f} input_hash={in_hash}\n")

            val_scores = {}
            raw_fh = open(raw_path, "w", buffering=1)
            try:
                for spec in all_specs:
                    nm = cm.config_name(spec)
                    lines = open(prog_dir / f"{nm}.jsonl").read().splitlines()
                    assert len(lines) == len(val_bind), f"Partial val file for {nm}"
                    hits = []
                    for ln in lines:
                        raw_fh.write(ln + "\n")
                        hits.append(json.loads(ln)["hit_asked"])
                    val_scores[nm] = float(np.mean(hits))

                best_full = max((cm.config_name(s) for s in full_specs), key=lambda n: val_scores[n])
                best_low = max((cm.config_name(s) for s in low_specs), key=lambda n: val_scores[n])

                cells = {}
                for kind_lbl, cfg in [("full", best_full), ("low", best_low)]:
                    Zt = [cm.apply_map(v.astype(np.float32), st.mx, st.my, W_all[cfg]) for v in QMT]
                    tx = place_bind(pm, tk, test_bind, Zt, 10)
                    ha, hb, rows = make_rows(test_bind, "test_bind", args.mode, "L13_to_L10", f"{args.mode}_{kind_lbl}", cfg, tx)
                    for r in rows:
                        raw_fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                    cells[f"{args.mode}_{kind_lbl}"] = dict(cfg=cfg, val_asked=val_scores[cfg], **summarize_bind(ha, hb, test_bind))

                anchors = {}
                if args.mode == "single_fact":
                    for anch in ("ridge_scaled_lam0.1", "rotation"):
                        Zt = [cm.apply_map(v.astype(np.float32), st.mx, st.my, W_all[anch]) for v in QMT]
                        tx = place_bind(pm, tk, test_bind, Zt, 10)
                        ha, hb, rows = make_rows(test_bind, "test_bind", args.mode, "L13_to_L10", f"anchor_{anch}", anch, tx)
                        for r in rows:
                            raw_fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                        anchors[f"anchor_L13_10_{anch}"] = summarize_bind(ha, hb, test_bind)
                    Wr = cm.random_ortho_map(st, seed=99)
                    Zt = [cm.apply_map(v.astype(np.float32), st.mx, st.my, Wr) for v in QMT]
                    tx = place_bind(pm, tk, test_bind, Zt, 10)
                    ha, hb, rows = make_rows(test_bind, "test_bind", args.mode, "L13_to_L10", "random_ortho", "random_ortho", tx)
                    for r in rows:
                        raw_fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                    anchors["random_ortho"] = summarize_bind(ha, hb, test_bind)

                hold_s = round(time.time() - lk["lock_acquired_at"], 2)
                summary = dict(
                    value_cond=args.vc,
                    corpus=args.mode,
                    mode=mode_str,
                    smoke=is_smoke,
                    input_hash=in_hash,
                    k_fit_stratified=k_fit_strat,
                    per_rel_stats=per_rel_stats,
                    best_full_cfg=best_full,
                    best_low_cfg=best_low,
                    val_all_configs=val_scores,
                    cells=cells,
                    anchors=anchors,
                    lock_wait_s=lk["lock_wait_s"],
                    lock_hold_s=hold_s,
                    wall_seconds=round(time.time() - t0, 2),
                    peak_rss_gb=cm.check_rss_limit(18.0),
                    mlx_peak_gb=cm.mlx_peak_gb(),
                )
                raw_fh.flush()
                json.dump(summary, open(out_dir / "summary.json", "w"), indent=2)
                open(out_dir / "test_done.flag", "w").write(f"done input_hash={in_hash}\n")
                cm.say(t0, f"[{args.vc}/{args.mode}] DONE full={best_full}({cells[args.mode+'_full']['asked'][0]:.3f}) low={best_low}({cells[args.mode+'_low']['asked'][0]:.3f}) wait={lk['lock_wait_s']}s hold={hold_s}s rss={summary['peak_rss_gb']}GB mlx={summary['mlx_peak_gb']}GB")
            finally:
                raw_fh.close()

        elif args.mode == "refs":
            raw_fh = open(out_dir / "raw.jsonl", "w", buffering=1)
            try:
                tq_cpu = _TW(AutoTokenizer.from_pretrained(cm.DONOR_MODEL, local_files_only=True))
                tk_cpu = _TW(AutoTokenizer.from_pretrained(cm.RECIPIENT_MODEL, local_files_only=True))
                plan = build_stratified_token_plan(facts, single_ix, two_pairs, tq_cpu, tk_cpu)

                qm, tq = cm.load_local_model(cm.DONOR_MODEL)
                Xq_t7 = extract_planned_f16(qm, tq, plan["two_texts"], plan["t_plan"], 7, use_q=True)
                Xq_t0 = extract_planned_f16(qm, tq, plan["two_texts"], plan["t_plan"], 0, use_q=True)
                Xq_s7 = extract_planned_f16(qm, tq, plan["single_texts"], plan["s_plan"], 7, use_q=True)
                QMT7 = extract_msg_f16(qm, tq, msg_te, 7)
                QMT0 = extract_msg_f16(qm, tq, msg_te, 0)
                del qm
                mx.clear_cache()
                gc.collect()
                cm.check_rss_limit(18.0)

                pm, tk = cm.load_local_model(cm.RECIPIENT_MODEL)
                Yp_t6 = extract_planned_f16(pm, tk, plan["two_texts"], plan["t_plan"], 6, use_q=False)
                Yp_t0 = extract_planned_f16(pm, tk, plan["two_texts"], plan["t_plan"], 0, use_q=False)
                Yp_s6 = extract_planned_f16(pm, tk, plan["single_texts"], plan["s_plan"], 6, use_q=False)

                refs = {}
                for rname, corpus, lp, X, Y, QMT, y_lay in [
                    ("L7_to_L6_two_rs0.1", "two_fact", "L7_to_L6", Xq_t7, Yp_t6, QMT7, 6),
                    ("L0_to_L0_two_rs0.1", "two_fact", "L0_to_L0", Xq_t0, Yp_t0, QMT0, 0),
                    ("L7_to_L6_single_rs0.1", "single_fact", "L7_to_L6", Xq_s7, Yp_s6, QMT7, 6),
                ]:
                    st = cm.LinearStats(X, Y)
                    Wf = cm.fit_all_weights(st, [("ridge_scaled", 0.1, None)])["ridge_scaled_lam0.1"]
                    Zt = [cm.apply_map(v.astype(np.float32), st.mx, st.my, Wf) for v in QMT]
                    tx = place_bind(pm, tk, test_bind, Zt, y_lay)
                    ha, hb, rows = make_rows(test_bind, "test_bind", corpus, lp, f"ref_{rname}", "ridge_scaled_lam0.1", tx)
                    for r in rows:
                        raw_fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                    refs[rname] = summarize_bind(ha, hb, test_bind)
                hold_s = round(time.time() - lk["lock_acquired_at"], 2)
                summary = dict(value_cond=args.vc, mode=mode_str, smoke=is_smoke, input_hash=in_hash, k_fit_stratified=plan["total_toks"], refs=refs, lock_wait_s=lk["lock_wait_s"], lock_hold_s=hold_s, wall_seconds=round(time.time() - t0, 2), peak_rss_gb=cm.check_rss_limit(18.0), mlx_peak_gb=cm.mlx_peak_gb())
                raw_fh.flush()
                json.dump(summary, open(out_dir / "summary.json", "w"), indent=2)
                open(out_dir / "test_done.flag", "w").write(f"done input_hash={in_hash}\n")
                cm.say(t0, f"[{args.vc}/refs] DONE wait={lk['lock_wait_s']}s hold={hold_s}s rss={summary['peak_rss_gb']}GB mlx={summary['mlx_peak_gb']}GB")
            finally:
                raw_fh.close()


if __name__ == "__main__":
    main()
