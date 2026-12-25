"""Part 2A-i: Fair-tuned Semedo communication subspace sweep on bare-name transfer + spelling diagnostic.

Implements ALL AUDIT_r1-r4 rulings (A1-A8, C2, C4, C5, C8, C9, D2, D4, E1-E7):
  - E1: Reports BOTH raw AND prefix-stripped echo metrics (strip output & target, re-run norm() after strip).
        0.95 validity gate uses stripped score on val.
  - E2: Keeps batch=48 (optimal for 65 length groups).
  - E3: Time-sliced resume (--max-hold-s default 1500s = 25 min). Releases lock cleanly after current config;
        atomic per-config val_progress/<cfg>.jsonl; skips completed configs, redoes partial ones.
        Optional --pause-after-cfgs N for deterministic interrupt-and-resume smoke proof.
  - E4: Winner selection ONLY after all 101 configs have complete val rows (fixed config order for ties).
        Test runs ONCE in its own final stage (guarded by test_done.flag).
        Cached sufficient stats + extracted eval tensors verified by SHA-256 of fit inputs.
  - E5: Explicit --full or --smoke required (mutually exclusive). Refuses to overwrite completed full results.
        Prints mode, counts, and split hashes BEFORE taking GPU lock. Writes `mode` and `smoke` into every row.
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
neu = lambda f: f"The next line is about {f['subject']}."

LP_MAP = {
    "L0_to_L0": (0, 0, False),
    "L7_to_L6": (7, 6, False),
    "L13_to_L10_1state": (13, 10, True),
}

ECHO_CANDIDATES = [
    ("echo_v1", "\nRepeat only the exact name of the entity above:"),
    ("echo_v2", "\nExact name of the entity above:"),
    ("echo_v3", "\nEntity name:"),
]


def load_facts():
    facts = [json.loads(l) for l in open(EXP / "deep_name/data/facts.jsonl")]
    ours = {cm.norm(re.sub(r"\(.*?\)", "", json.loads(l)["name"])) for l in open(EXP / "concept_gap/entities.jsonl")}
    return [f for f in facts if cm.norm(re.sub(r"^the (novel|film|book) ", "", f["subject"])) not in ours]


def off(tk, t):
    return tk._tokenizer(t, return_offsets_mapping=True)["offset_mapping"]


def nametok(tk, t, x):
    a = t.rindex(x)
    return [i for i, (u, v) in enumerate(off(tk, t)) if v > a and u < a + len(x) and v > u]


def ques(f):
    t, x = T0[f["relation"]], f["subject"]
    x = x[0].upper() + x[1:] if t.startswith("{") else x
    return "Fact: " + fill(t, x), x


def states_aligned_f16(model, tk, texts, layer, pick, batch=64):
    enc = [tk._tokenizer(t)["input_ids"] for t in texts]
    out = [None] * len(texts)
    by = collections.defaultdict(list)
    for i, e in enumerate(enc):
        by[len(e)].append(i)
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
                out[i] = a[j][pick[i]]
    return out


def generate_splice(model, tk, ids_list, pos_list, Z=None, layer=None, n_new=10, batch=48):
    N = len(ids_list)
    txt = [None] * N
    by = collections.defaultdict(list)
    for i in range(N):
        key = (len(ids_list[i]),) if Z is None else (len(ids_list[i]), pos_list[i], len(Z[i]))
        by[key].append(i)
    m = model.model
    for key, ix in by.items():
        for k in range(0, len(ix), batch):
            b = ix[k : k + batch]
            cache = make_prompt_cache(model)
            h = m.embed_tokens(mx.array([ids_list[i] for i in b]))
            mask = create_attention_mask(h, cache[0])
            for li, (ly, c) in enumerate(zip(m.layers, cache)):
                if Z is not None and li == layer:
                    p_, q_ = key[1], key[2]
                    h[:, p_ - q_ + 1 : p_ + 1] = mx.array(np.stack([Z[i] for i in b])).astype(h.dtype)
                h = ly(h, mask, c)
            z = m.norm(h[:, -1:])
            z = m.embed_tokens.as_linear(z) if model.args.tie_word_embeddings else model.lm_head(z)
            y = mx.argmax(z[:, 0], -1)[:, None]
            seq = [y]
            for _ in range(n_new - 1):
                y = mx.argmax(model(y, cache=cache)[:, -1:], -1)
                seq.append(y)
            g = np.array(mx.concatenate(seq, 1))
            for j, i in enumerate(b):
                txt[i] = tk.decode(g[j].tolist()).split("\n")[0]
    return txt


def hole_qa(tk, f, k):
    en1 = tk._tokenizer(" Entity", add_special_tokens=False)["input_ids"]
    enc = lambda s: tk._tokenizer(s, add_special_tokens=False)["input_ids"]
    a, b = T0[f["relation"]].split("{subject}")
    a = ("Fact: " + a[:1].upper() + a[1:]).rstrip()
    p = enc(a)
    return p + en1 * k + enc(b), len(p) + k - 1


def hole_echo(tk, k, suffix):
    en1 = tk._tokenizer(" Entity", add_special_tokens=False)["input_ids"]
    enc = lambda s: tk._tokenizer(s, add_special_tokens=False)["input_ids"]
    p = enc("Fact:")
    return p + en1 * k + enc(suffix), len(p) + k - 1


def get_fit_texts_and_picks(facts, fit_ix, one_state, tq, tk_p):
    if one_state:
        fit_texts = [neu(facts[i]) + "\nFact: " + facts[i]["subject"] for i in fit_ix]
        pq = [nametok(tq, t, facts[i]["subject"])[-1:] for t, i in zip(fit_texts, fit_ix)]
        pp = [nametok(tk_p, t, facts[i]["subject"])[-1:] for t, i in zip(fit_texts, fit_ix)]
    else:
        fit_texts = [neu(facts[i]) + "\nFact: " + fill(T0[facts[i]["relation"]], facts[i]["subject"]) + f" {facts[i]['object']}." for i in fit_ix]
        pq, pp = [], []
        for t in fit_texts:
            a = t.index("\nFact:") + 6
            eq = {v: j for j, (u, v) in enumerate(off(tq, t)) if v > a and v > u}
            ep = {v: j for j, (u, v) in enumerate(off(tk_p, t)) if v > a and v > u}
            c = sorted(set(eq) & set(ep))
            pq.append([eq[v] for v in c])
            pp.append([ep[v] for v in c])
    return fit_texts, pq, pp


def compute_input_hash(lp, fit_ix, val_ix, test_ix, is_smoke):
    payload = json.dumps(dict(lp=lp, smoke=is_smoke, fit=fit_ix, val=val_ix, test=test_ix), separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def save_list_f16(path, arr_list, input_hash):
    tmp = Path(str(path) + ".tmp.npz")
    lens = np.array([len(a) for a in arr_list], dtype=np.int32)
    flat = np.concatenate(arr_list).astype(np.float16)
    np.savez(tmp, flat=flat, lens=lens, input_hash=np.array([input_hash]))
    os.replace(tmp, path)


def load_list_f16(path, expected_hash):
    d = np.load(path, allow_pickle=False)
    assert str(d["input_hash"][0]) == expected_hash, f"Hash mismatch loading {path}"
    flat = d["flat"]
    lens = d["lens"]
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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lp", choices=list(LP_MAP.keys()), required=True)
    mg = ap.add_mutually_exclusive_group(required=True)  # E5
    mg.add_argument("--full", action="store_true")
    mg.add_argument("--smoke", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--max-hold-s", type=float, default=1500.0)  # E3: 25 min default
    ap.add_argument("--pause-after-cfgs", type=int, default=0)  # smoke interrupt test hook
    ap.add_argument("--stop-by", default=None)  # Round 6: HH:MM local stop deadline
    ap.add_argument("--min-avail-gb", type=float, default=40.0)  # Round 6: free-RAM floor
    ap.add_argument("--out-subdir", default=None)  # optional override for smoke resume test
    args = ap.parse_args()
    t0 = time.time()
    stop_dt = cm.parse_stop_by(args.stop_by)

    is_smoke = bool(args.smoke)
    mode_str = "smoke" if is_smoke else "full"
    x_lay, y_lay, one_state = LP_MAP[args.lp]
    facts = load_facts()
    sp = json.load(open(HERE / "splits_2a.json"))

    if is_smoke:
        mp_set = set(sp["map_pool"])
        vt_set = set(sp["val"]) | set(sp["test"])
        fit_ix, val_ix, test_ix = sp["smoke_fit"], sp["smoke_val"], sp["smoke_test"]
        assert all(i in mp_set and i not in vt_set for i in fit_ix + val_ix + test_ix)
        out_dir = HERE / (args.out_subdir or f"results_2a_names_smoke/{args.lp}")
    else:
        fit_ix, val_ix, test_ix = sp["map_pool"], sp["val"], sp["test"]
        out_dir = HERE / (args.out_subdir or f"results_2a_names/{args.lp}")

    # E5: refuse to overwrite completed full results
    if (not is_smoke) and (out_dir / "test_done.flag").exists():
        raise FileExistsError(f"Refusing to overwrite completed FULL output: {out_dir}")
    if (not is_smoke) and (not args.resume) and (out_dir / "summary.json").exists():
        raise FileExistsError(f"Refusing to overwrite existing FULL output (use --resume if partial): {out_dir}")

    in_hash = compute_input_hash(args.lp, fit_ix, val_ix, test_ix, is_smoke)
    # E5: print mode, counts, and split hashes BEFORE taking the GPU lock
    print(
        f"[PREFLIGHT] run_2a_names lp={args.lp} mode={mode_str} smoke={is_smoke} resume={args.resume} "
        f"fit={len(fit_ix)} val={len(val_ix)} test={len(test_ix)} "
        f"val_hash={sp['val_hash'][:12]} test_hash={sp['test_hash'][:12]} input_hash={in_hash[:12]} out={out_dir}",
        flush=True,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "state_cache"
    prog_dir = out_dir / "val_progress"
    cache_dir.mkdir(exist_ok=True)
    prog_dir.mkdir(exist_ok=True)
    stats_path = cache_dir / "stats.npz"
    mv_path = cache_dir / "mv.npz"
    mt_path = cache_dir / "mt.npz"
    pt_path = cache_dir / "pt.npz"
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
        assert pm_["script_sha256"] == script_sha, f"run_2a_names.py sha256 changed since val_progress started"
    if not prog_meta_path.exists():
        json.dump(dict(input_hash=in_hash, common_sha256=common_sha, script_sha256=script_sha, lp=args.lp, mode=mode_str), open(prog_meta_path, "w"), indent=2)

    full_specs, low_specs = cm.build_config_specs()
    all_specs = full_specs + low_specs
    echo_probe_ix = fit_ix[: min(80, len(fit_ix))]

    def make_rows(ix_list, split_name, arm, cfg, qa_txts, echo_txts=None):
        rows = []
        for idx, (i, qg) in enumerate(zip(ix_list, qa_txts)):
            f = facts[i]
            row = dict(
                item_id=f"2ai_{i}",
                cluster_id=f["subject"],
                split=split_name,
                mode=mode_str,
                smoke=is_smoke,
                layer_pair=args.lp,
                arm=arm,
                config=cfg,
                relation=f["relation"],
                is_year=f["object"].isdigit(),
                want=f["object"],
                aliases=f["aliases"],
                got=qg,
                hit=cm.hit_expd(qg, f["object"], f["aliases"]),
            )
            if echo_txts is not None:
                row.update(echo_raw=echo_txts[idx], **cm.spelling_metrics(echo_txts[idx], f["subject"]))
            rows.append(row)
        return rows

    class _TW:
        def __init__(self, t):
            self._tokenizer = t

    with cm.gpu_lock(stop_dt=stop_dt, min_avail_gb=args.min_avail_gb) as lk:
        cm.apply_mlx_caps(cache_gb=2.0, mem_gb=16.0)  # Round 6 caps BEFORE any model load
        msg_val = [neu(facts[i]) + "\nFact: " + facts[i]["subject"] for i in val_ix]
        msg_te = [neu(facts[i]) + "\nFact: " + facts[i]["subject"] for i in test_ix]
        tk_p_cpu = _TW(AutoTokenizer.from_pretrained(cm.RECIPIENT_MODEL, local_files_only=True))

        # Step 1: Load or extract+cache aligned stats & eval states (E4 hash check)
        have_cache = all(p.exists() for p in (stats_path, mv_path, mt_path, pt_path, meta_path))
        if have_cache and args.resume:
            meta = json.load(open(meta_path))
            assert meta["input_hash"] == in_hash, f"Cache input_hash mismatch: {meta['input_hash']} != {in_hash}"
            st = cm.LinearStats.load_stats(stats_path, in_hash)
            Mv = load_list_f16(mv_path, in_hash)
            Mt = load_list_f16(mt_path, in_hash)
            Pt = load_list_f16(pt_path, in_hash)
            cm.say(t0, f"[{args.lp}] Loaded verified cache input_hash={in_hash[:12]} rss={cm.peak_rss_gb()}GB")
            pm, tk = cm.load_local_model(cm.RECIPIENT_MODEL)
        else:
            qm, tq = cm.load_local_model(cm.DONOR_MODEL)
            fit_texts, pq, pp = get_fit_texts_and_picks(facts, fit_ix, one_state, tq, tk_p_cpu)
            X_q_list = states_aligned_f16(qm, tq, fit_texts, x_lay, pq)
            pk_val = [nametok(tq, t, facts[i]["subject"])[-1:] if one_state else nametok(tq, t, facts[i]["subject"]) for t, i in zip(msg_val, val_ix)]
            pk_te = [nametok(tq, t, facts[i]["subject"])[-1:] if one_state else nametok(tq, t, facts[i]["subject"]) for t, i in zip(msg_te, test_ix)]
            Mv = states_aligned_f16(qm, tq, msg_val, x_lay, pk_val)
            Mt = states_aligned_f16(qm, tq, msg_te, x_lay, pk_te)
            X_q = np.concatenate(X_q_list)
            assert np.isfinite(X_q).all(), "Non-finite Qwen float16 states!"
            del X_q_list, qm
            mx.clear_cache()
            gc.collect()
            cm.check_rss_limit(18.0)  # E6
            cm.say(t0, f"[{args.lp}] Qwen extracted X_q={X_q.shape} rss={cm.peak_rss_gb()}GB mlx={cm.mlx_peak_gb()}GB")

            pm, tk = cm.load_local_model(cm.RECIPIENT_MODEL)
            Y_p_list = states_aligned_f16(pm, tk, fit_texts, y_lay, pp)
            Y_p = np.concatenate(Y_p_list)
            assert np.isfinite(Y_p).all(), "Non-finite Phi float16 states!"
            del Y_p_list
            assert X_q.shape[0] == Y_p.shape[0]
            pk_te_p = [nametok(tk, t, facts[i]["subject"])[-1:] if one_state else nametok(tk, t, facts[i]["subject"]) for t, i in zip(msg_te, test_ix)]
            Pt = states_aligned_f16(pm, tk, msg_te, y_lay, pk_te_p)
            st = cm.LinearStats(X_q, Y_p)
            del X_q, Y_p
            gc.collect()
            cm.check_rss_limit(18.0)  # E6
            st.save_stats(stats_path, in_hash)
            save_list_f16(mv_path, Mv, in_hash)
            save_list_f16(mt_path, Mt, in_hash)
            save_list_f16(pt_path, Pt, in_hash)
            json.dump(dict(input_hash=in_hash, n_fit_pairs=int(st.n), lp=args.lp, mode=mode_str), open(meta_path, "w"), indent=2)
            cm.say(t0, f"[{args.lp}] Cached stats & states input_hash={in_hash[:12]} rss={cm.peak_rss_gb()}GB mlx={cm.mlx_peak_gb()}GB")

        W_all = cm.fit_all_weights(st, all_specs)
        W_rnd = cm.random_ortho_map(st, seed=42)
        cm.check_rss_limit(18.0)  # E6
        cm.say(t0, f"[{args.lp}] Fitted 101 configs rss={cm.peak_rss_gb()}GB")

        def eval_qa_splice(ix_list, Z):
            hh = [hole_qa(tk, facts[i], len(z)) for i, z in zip(ix_list, Z)]
            return generate_splice(pm, tk, [a for a, _ in hh], [b for _, b in hh], Z, y_lay, n_new=10, batch=48)  # E2

        # Step 2: Time-sliced VAL sweep (E3) — skip finished configs, atomic write per config
        done_this_hold = 0
        for spec in all_specs:
            nm = cm.config_name(spec)
            cfg_file = prog_dir / f"{nm}.jsonl"
            if cfg_file.exists():
                continue
            Z = [cm.apply_map(v.astype(np.float32), st.mx, st.my, W_all[nm]) for v in Mv]
            txts = eval_qa_splice(val_ix, Z)
            rows = make_rows(val_ix, "val", f"val_{nm}", nm, txts)
            atomic_write_jsonl(cfg_file, rows)
            mx.clear_cache()  # Round 6: clear cache after each config
            done_this_hold += 1
            rss_now = cm.check_rss_limit(18.0)  # E6
            n_done = sum(1 for s_ in all_specs if (prog_dir / f"{cm.config_name(s_)}.jsonl").exists())
            if done_this_hold <= 5 or n_done % 20 == 0:
                cm.say(t0, f"[{args.lp}] cfg {n_done}/{len(all_specs)} ({nm}) rss={rss_now:.2f}GB {cm.mlx_mem_str()} avail={cm.avail_mem_gb():.1f}GB")
            hold_s = time.time() - lk["lock_acquired_at"]
            if cm.should_stop(stop_dt):
                cm.say(t0, f"[{args.lp}] PAUSED_FOR_STOP_BY ({args.stop_by}) completed={n_done}/{len(all_specs)} wait={lk['lock_wait_s']}s hold={hold_s:.1f}s")
                return
            if (args.pause_after_cfgs > 0 and done_this_hold >= args.pause_after_cfgs and n_done < len(all_specs)) or (hold_s >= args.max_hold_s and n_done < len(all_specs)):
                cm.say(t0, f"[{args.lp}] PAUSED_FOR_RESUME completed={n_done}/{len(all_specs)} wait={lk['lock_wait_s']}s hold={hold_s:.1f}s")
                return

        # Step 3: Verify ALL 101 configs complete before selection (E4)
        missing = [cm.config_name(s_) for s_ in all_specs if not (prog_dir / f"{cm.config_name(s_)}.jsonl").exists()]
        assert not missing, f"Missing val configs: {missing[:5]}"

        # F1: release lock and pause before test unless current hold is under 300s
        hold_pre_test = time.time() - lk["lock_acquired_at"]
        if hold_pre_test >= 300.0:
            cm.say(t0, f"[{args.lp}] PAUSED_BEFORE_TEST (F1) all 101 val configs done; hold={hold_pre_test:.1f}s >= 300s")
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
                cm.say(t0, f"[{args.lp}] [F2] RERUN after partial test; preserved {part_p.name}")
            else:
                cm.say(t0, f"[{args.lp}] [F2] RERUN after partial test (no prior raw.jsonl found)")
        with open(t_start_flag, "a") as tfh:
            tfh.write(f"started time={time.time():.1f} input_hash={in_hash}\n")

        # Deterministic selection using fixed config order for ties (E4)
        val_acc = {}
        raw_fh = open(raw_path, "w", buffering=1)
        try:
            for spec in all_specs:
                nm = cm.config_name(spec)
                lines = open(prog_dir / f"{nm}.jsonl").read().splitlines()
                assert len(lines) == len(val_ix), f"Partial val file for {nm}: {len(lines)} != {len(val_ix)}"
                hits = []
                for ln in lines:
                    raw_fh.write(ln + "\n")
                    hits.append(json.loads(ln)["hit"])
                val_acc[nm] = float(np.mean(hits))

            full_names = [cm.config_name(s) for s in full_specs]
            low_names = [cm.config_name(s) for s in low_specs]
            best_full = max(full_names, key=lambda n: val_acc[n])
            best_low = max(low_names, key=lambda n: val_acc[n])
            best_low_spec = next(s for s in low_specs if cm.config_name(s) == best_low)
            cm.say(t0, f"[{args.lp}] val best_full={best_full} ({val_acc[best_full]:.3f}) best_low={best_low} ({val_acc[best_low]:.3f}) legacy={val_acc['ridge_scaled_lam0.1']:.3f}")

            # Step 4: Final TEST stage (runs ONCE, E4) + Echo diagnostic (E1)
            echo_sel = {}
            for eid, suf in ECHO_CANDIDATES:
                ids = [tk._tokenizer(f"Fact: {facts[i]['subject']}{suf}", add_special_tokens=False)["input_ids"] for i in echo_probe_ix]
                txts = generate_splice(pm, tk, ids, [0] * len(ids), n_new=16, batch=48)
                echo_sel[eid] = float(np.mean([cm.spelling_metrics(g, facts[i]["subject"])["echo_exact_stripped"] for g, i in zip(txts, echo_probe_ix)]))
            best_echo_id = max(echo_sel, key=echo_sel.get)
            best_echo_suf = dict(ECHO_CANDIDATES)[best_echo_id]

            def eval_qa_en(ix_list):
                ids = [tk._tokenizer(ques(facts[i])[0], add_special_tokens=False)["input_ids"] for i in ix_list]
                return generate_splice(pm, tk, ids, [0] * len(ids), n_new=10, batch=48)

            def eval_echo_en(ix_list):
                ids = [tk._tokenizer(f"Fact: {facts[i]['subject']}{best_echo_suf}", add_special_tokens=False)["input_ids"] for i in ix_list]
                return generate_splice(pm, tk, ids, [0] * len(ids), n_new=16, batch=48)

            def eval_echo_splice(Z):
                hh = [hole_echo(tk, len(z), best_echo_suf) for z in Z]
                return generate_splice(pm, tk, [a for a, _ in hh], [b for _, b in hh], Z, y_lay, n_new=16, batch=48)

            def write_rows(rows):
                for r in rows:
                    raw_fh.write(json.dumps(r, ensure_ascii=False) + "\n")

            en_val_txt = eval_qa_en(val_ix)
            en_val_echo = eval_echo_en(val_ix)
            en_te_echo = eval_echo_en(test_ix)
            en_val_metrics = [cm.spelling_metrics(g, facts[i]["subject"]) for g, i in zip(en_val_echo, val_ix)]
            en_val_echo_raw = float(np.mean([m["echo_exact"] for m in en_val_metrics]))
            en_val_echo_stripped = float(np.mean([m["echo_exact_stripped"] for m in en_val_metrics]))
            spelling_valid = en_val_echo_stripped >= 0.95  # E1: gate uses stripped score
            write_rows(make_rows(val_ix, "val", "english_name_val_echo", "english_name", en_val_txt, en_val_echo))
            en_te_txt = eval_qa_en(test_ix)
            write_rows(make_rows(test_ix, "test", "english_name", "english_name", en_te_txt, en_te_echo))

            def run_te(arm, cfg, W_mat, with_echo=False):
                Z = [cm.apply_map(v.astype(np.float32), st.mx, st.my, W_mat) for v in Mt]
                qa = eval_qa_splice(test_ix, Z)
                ec = eval_echo_splice(Z) if with_echo else None
                rows = make_rows(test_ix, "test", arm, cfg, qa, ec)
                write_rows(rows)
                return np.array([r["hit"] for r in rows], dtype=float)

            h_full = run_te("best_full", best_full, W_all[best_full], with_echo=True)
            h_low = run_te("best_low", best_low, W_all[best_low], with_echo=True)
            h_leg = run_te("legacy_ridge_scaled_0.1", "ridge_scaled_lam0.1", W_all["ridge_scaled_lam0.1"], with_echo=True)
            h_rnd = run_te("random_ortho", "random_ortho", W_rnd, with_echo=False)
            Pt_f32 = [v.astype(np.float32) for v in Pt]
            qa_own = eval_qa_splice(test_ix, Pt_f32)
            ec_own = eval_echo_splice(Pt_f32)
            own_rows = make_rows(test_ix, "test", "phi_own", "phi_own", qa_own, ec_own)
            write_rows(own_rows)
            h_own = np.array([r["hit"] for r in own_rows], dtype=float)

            cl_te = np.array([facts[i]["subject"] for i in test_ix])
            win_fam, win_hp, _ = best_low_spec
            rank_curve_te = {}
            for r in cm.RANK_GRID:
                nm_r = cm.config_name((win_fam, win_hp, r))
                hr = run_te(f"rank_curve_{nm_r}", nm_r, W_all[nm_r], with_echo=False)
                rank_curve_te[str(r)] = cm.boot_ci(hr, cl_te, ci=0.95)

            diff_lf = cm.boot_ci(h_low - h_full, cl_te, ci=0.975)
            diff_reg = cm.boot_ci(h_full - h_leg, cl_te, ci=0.975)
            pass_2ai = bool(diff_lf[0] >= 0.05 and diff_lf[1] > 0.0)
            cm.check_rss_limit(18.0)  # E6
            hold_s = round(time.time() - lk["lock_acquired_at"], 2)

            summary = dict(
                layer_pair=args.lp,
                mode=mode_str,
                smoke=is_smoke,
                input_hash=in_hash,
                n_fit_pairs=int(st.n),
                echo_prompt_selection_map_pool=echo_sel,
                chosen_echo_prompt=best_echo_id,
                english_echo_exact_val_raw=en_val_echo_raw,
                english_echo_exact_val_stripped=en_val_echo_stripped,
                spelling_diagnostic_valid=bool(spelling_valid),
                english_name_test=cm.boot_ci([cm.hit_expd(g, facts[i]["object"], facts[i]["aliases"]) for g, i in zip(en_te_txt, test_ix)], cl_te, ci=0.975),
                best_full_cfg=best_full,
                best_low_cfg=best_low,
                val_best_full=val_acc[best_full],
                val_best_low=val_acc[best_low],
                val_legacy=val_acc["ridge_scaled_lam0.1"],
                val_all_configs=val_acc,
                test_best_full=cm.boot_ci(h_full, cl_te, ci=0.975),
                test_best_low=cm.boot_ci(h_low, cl_te, ci=0.975),
                test_legacy=cm.boot_ci(h_leg, cl_te, ci=0.975),
                test_phi_own=cm.boot_ci(h_own, cl_te, ci=0.975),
                test_random=cm.boot_ci(h_rnd, cl_te, ci=0.975),
                low_minus_full_975=diff_lf,
                full_minus_legacy_975=diff_reg,
                descriptive_rank_curve_test=rank_curve_te,
                PASS=pass_2ai,
                lock_wait_s=lk["lock_wait_s"],
                lock_hold_s=hold_s,
                wall_seconds=round(time.time() - t0, 2),
                peak_rss_gb=cm.peak_rss_gb(),
                mlx_peak_gb=cm.mlx_peak_gb(),
            )
            raw_fh.flush()
            json.dump(summary, open(out_dir / "summary.json", "w"), indent=2)
            open(out_dir / "test_done.flag", "w").write(f"done input_hash={in_hash}\n")
            cm.say(t0, f"[{args.lp}] DONE low-full={diff_lf} PASS={pass_2ai} wait={lk['lock_wait_s']}s hold={hold_s}s rss={summary['peak_rss_gb']}GB mlx={summary['mlx_peak_gb']}GB")
        finally:
            raw_fh.close()


if __name__ == "__main__":
    main()
