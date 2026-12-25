"""Stage 2 (Phi-4-mini ONLY): fit W_{7->6}, Gate G3, val V3 menu, and chunked test evaluation.

Usage:
  .venv/bin/python experiments/pred_residual/stage2_phi_eval.py [--smoke]
R1: loads Phi INSIDE each lock block, frees model + gc + mx.clear_cache() BEFORE releasing lock.
R4: runs BOTH text formats for all 5 deterministic selectors on val; adds winner to test if absent.
R5: enforces B7_TEXT_CONTINUE after a G3 failure.
R6: smoke logs real G3 gate but forces full latent + text path on smoke test.
R7: verifies LOCK.json and refuses overwrite outside smoke.
r7: builds splice vectors per batch from fp16 mapped array (avoids 4GB chunk copy).
"""
import argparse
import collections
import gc
import json
import sys
import time
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models.base import create_attention_mask
from mlx_lm.models.cache import make_prompt_cache
from transformers import AutoTokenizer

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C


def logits_from_h(model, h):
    m = model.model
    z = m.norm(h)
    return m.embed_tokens.as_linear(z) if model.args.tie_word_embeddings else model.lm_head(z)


def fit_w7_to_w6(map_rows, tmp_dir: Path, chunk_size=500):
    pair_meta = json.load(open(tmp_dir / "map_pair_meta.json"))
    assert len(pair_meta) == len(map_rows)
    dx, dy = 2560, C.PHI_HIDDEN_DIM
    sx = np.zeros(dx, dtype=np.float64)
    sy = np.zeros(dy, dtype=np.float64)
    xx = np.zeros((dx, dx), dtype=np.float64)
    xy = np.zeros((dx, dy), dtype=np.float64)
    yy = 0.0
    n_tot = 0

    for ci in range(0, len(map_rows), chunk_size):
        chunk = map_rows[ci:ci + chunk_size]
        pm_chunk = pair_meta[ci:ci + chunk_size]
        X_chunk = np.load(tmp_dir / f"map_q7_{ci}.npy").astype(np.float64)
        with C.acquire_gpu_lock(f"stage2_map_{ci}"):
            t0 = time.time()
            model, tok_mlx = load(C.PHI_MODEL)
            tok = tok_mlx._tokenizer
            m = model.model
            prepped = []
            for r, pm in zip(chunk, pm_chunk):
                assert r["id"] == pm["id"]
                full_ids, start_idx, _, _ = C.tokenize_with_prefix(tok, r["passage"])
                prepped.append((full_ids, start_idx, pm["p_idx"]))
            by_len = collections.defaultdict(list)
            for i, (full_ids, _, _) in enumerate(prepped):
                by_len[len(full_ids)].append(i)
            Y_parts = [None] * len(chunk)
            for L, idxs in by_len.items():
                for k in range(0, len(idxs), 12):
                    b = idxs[k:k + 12]
                    x = mx.array([prepped[i][0] for i in b])
                    h = m.embed_tokens(x)
                    mask = create_attention_mask(h, None)
                    for li in range(6):
                        h = m.layers[li](h, mask, None)
                    mx.eval(h)
                    h_np = np.array(h.astype(mx.float32))
                    del x, h, mask
                    # N1: check BEFORE mx.clear_cache().
                    C.check_mem(mx, f"stage2_map_{ci}")
                    mx.clear_cache()
                    for j, i in enumerate(b):
                        start_idx, p_idx = prepped[i][1], prepped[i][2]
                        abs_idx = [start_idx + pi for pi in p_idx]
                        Y_parts[i] = h_np[j, abs_idx, :]
            Y_chunk = np.concatenate(Y_parts, axis=0).astype(np.float64)
            mem_info = C.check_mem(mx, f"stage2_map_{ci}_end", log=True)
            peak_gb = mem_info["peak"] / 1e9
            del model, tok_mlx, m, Y_parts
            gc.collect()
            mx.clear_cache()
        assert X_chunk.shape[0] == Y_chunk.shape[0]
        n_tot += X_chunk.shape[0]
        sx += X_chunk.sum(axis=0)
        sy += Y_chunk.sum(axis=0)
        xx += X_chunk.T @ X_chunk
        xy += X_chunk.T @ Y_chunk
        yy += float((Y_chunk ** 2).sum())
        print(f"[stage2_map] chunk {ci}..{ci+len(chunk)} total_pairs={n_tot} peak={peak_gb:.2f}GB ({time.time()-t0:.1f}s)", flush=True)
        (tmp_dir / f"map_q7_{ci}.npy").unlink(missing_ok=True)
        del X_chunk, Y_chunk

    (tmp_dir / "map_pair_meta.json").unlink(missing_ok=True)
    W, b = C.ridge_scaled(sx, sy, xx, xy, yy, n_tot, alpha_frac=0.1)
    print(f"[stage2_map] Fitted W_7->6: shape={W.shape}, n_pairs={n_tot}", flush=True)
    return W, b, n_tot


def generate_batch(model, tok, items_specs, mapped_bank=None, mapped_offs=None,
                   batch_size=16, max_new=C.MAX_NEW_TOKENS, label="gen"):
    """B1-asserted batched greedy generator. r7: builds splice vectors per batch from fp16 bank."""
    m = model.model
    out_txt = [None] * len(items_specs)
    by_key = collections.defaultdict(list)
    for i, sp in enumerate(items_specs):
        by_key[(len(sp["ids"]), sp.get("splice_layer"))].append(i)
    t0 = time.time()
    done = 0
    for (L, slayer), idxs in by_key.items():
        for k in range(0, len(idxs), batch_size):
            b = idxs[k:k + batch_size]
            cache = make_prompt_cache(model)
            x = mx.array([items_specs[i]["ids"] for i in b])
            h = m.embed_tokens(x)
            mask = create_attention_mask(h, cache[0])
            for li, (ly, c) in enumerate(zip(m.layers, cache)):
                if slayer is not None and li == slayer:
                    orig_dtype = h.dtype
                    h_np = np.array(h.astype(mx.float32))
                    for j, i in enumerate(b):
                        sp = items_specs[i]
                        p0, p1 = sp["p_start"], sp["p_end"]
                        assert all(t == C.GAP_ID for t in sp["ids"][p0:p1]), f"B1 LEAK in spec {i}"
                        sel_pos = sp["sel_pos"]
                        if sel_pos:
                            it_idx = sp["item_idx"]
                            vecs = mapped_bank[mapped_offs[it_idx]:mapped_offs[it_idx + 1]][sel_pos]
                            h_np[j, [p0 + p for p in sel_pos], :] = vecs.astype(np.float32)
                    h = mx.array(h_np).astype(orig_dtype)
                h = ly(h, mask, c)
            lg = logits_from_h(model, h[:, -1:, :])[:, 0, :]
            y = mx.argmax(lg, axis=-1)[:, None]
            seq = [y]
            for _ in range(max_new - 1):
                lg_step = model(y, cache=cache)[:, -1:, :]
                y = mx.argmax(lg_step, axis=-1)
                seq.append(y)
            g = mx.concatenate(seq, axis=1)
            mx.eval(g)
            g_np = np.array(g)
            for j, i in enumerate(b):
                toks = g_np[j].tolist()
                for eid in (tok.eos_token_id, 200020, 199999):
                    if eid is not None and eid in toks:
                        toks = toks[:toks.index(eid)]
                out_txt[i] = tok.decode(toks).split("\n")[0].strip()
            done += len(b)
            del cache, x, h, mask, lg, y, seq, g
            # N1: check BEFORE mx.clear_cache().
            C.check_mem(mx, f"{label}_gen", log=(done % 600 == 0 or done == len(items_specs)))
            mx.clear_cache()
            if done % 600 == 0 or done == len(items_specs):
                print(f"[{label}] {done}/{len(items_specs)} ({time.time()-t0:.1f}s)", flush=True)
    return out_txt


def build_item_jobs(r, item_idx, sm, sum_by_id_bud, pre_ids, tok, idf, default_idf,
                    chosen_text, alt_text, include_latent, is_val_menu, extra_text_arm=None):
    p_ids = sm["phi_token_ids"]
    p_offs = [tuple(x) for x in sm["phi_offsets"]]
    r["_phi_offs"] = p_offs
    N = sm["N_phi"]
    s_phi = sm["s_phi"]
    s_qwen = sm["s_qwen_on_phi"]
    is_exact = sm["is_exact_offset"]
    suf_ids = tok(f"\nQuestion: {r['question']}\nAnswer:", add_special_tokens=False)["input_ids"]
    p0, p1 = len(pre_ids), len(pre_ids) + N
    state_ids = pre_ids + [C.GAP_ID] * N + suf_ids
    assert sum(1 for t in state_ids[p0:p1] if t != C.GAP_ID) == 0

    specs, metas = [], []

    def add_text(med, sel, bud, sd, sel_pos):
        sel_set = set(sel_pos)
        if med == "text_with_gaps":
            body = [p_ids[i] if i in sel_set else C.GAP_ID for i in range(N)]
            gaps, seps = N - len(sel_pos), 0
        else:
            body, seps = C.build_compact_ids(p_ids, sel_pos)
            gaps = 0
        specs.append({"ids": pre_ids + body + suf_ids})
        metas.append((r, med, sel, bud, sd, N, len(sel_pos), gaps, seps, len(sel_pos), sel_pos, None, None, None, False, None))

    def add_latent(med, sel, bud, sd, sel_pos):
        ex_m = int(sum(is_exact[i] for i in sel_pos))
        specs.append({
            "ids": state_ids, "p_start": p0, "p_end": p1,
            "splice_layer": 6, "item_idx": item_idx, "sel_pos": sel_pos,
        })
        metas.append((r, med, sel, bud, sd, N, len(sel_pos), N - len(sel_pos), 0, 0, sel_pos, ex_m, None, None, True, None))

    def add_summary(bud):
        sr = sum_by_id_bud[(r["id"], bud)]
        # r3: prepend space because PROMPT_PRE ends in 'Text:'; R3: score summary text for answer_in_selection.
        s_toks = tok(" " + sr["truncated_text"], add_special_tokens=False)["input_ids"][:sr["k"]] if sr["truncated_text"] else []
        specs.append({"ids": pre_ids + s_toks + suf_ids})
        metas.append((r, "qwen_summary", "summary", bud, None, N, len(s_toks), 0, 0, len(s_toks), [], None, sr["uncut_phi_tokens"], sr["was_truncated"], False, sr["truncated_text"]))

    if is_val_menu:
        # R4: run BOTH text formats for all 5 deterministic selectors on val.
        if include_latent:
            add_latent("full_latent_L7_L6", "none", 1.0, None, list(range(N)))
        k30 = int(C.PRIMARY_BUDGET * N)
        sel_phi30 = C.select_indices("phi_surprisal", k30, N, s_phi=s_phi, item_id=r["id"])
        for sel in C.DETERMINISTIC_SELECTORS:
            sp = C.select_indices(sel, k30, N, s_phi=s_phi, s_qwen=s_qwen, phi_ids=p_ids, phi_offs=p_offs,
                                  passage=r["passage"], idf=idf, default_idf=default_idf, item_id=r["id"])
            add_text(chosen_text, sel, C.PRIMARY_BUDGET, None, sp)
            add_text(alt_text, sel, C.PRIMARY_BUDGET, None, sp)
        for sd in C.SEEDS_RAND_SECONDARY:
            add_text(chosen_text, "random", C.PRIMARY_BUDGET, sd, C.select_indices("random", k30, N, seed=sd, item_id=r["id"]))
        for sd in (200, 201):
            add_text(chosen_text, "random_span", C.PRIMARY_BUDGET, sd, C.select_indices("random_span", k30, N, seed=sd, ref_sel=sel_phi30, item_id=r["id"]))
        add_summary(C.PRIMARY_BUDGET)
        return specs, metas

    # Anchors
    specs.append({"ids": pre_ids + p_ids + suf_ids})
    metas.append((r, "anchor", "none", 1.0, None, N, N, 0, 0, N, list(range(N)), None, None, None, False, None))

    np_ids = tok(C.PROMPT_NOPASS.format(q=r["question"]), add_special_tokens=False)["input_ids"]
    specs.append({"ids": np_ids})
    metas.append((r, "anchor", "none", 0.0, None, N, 0, 0, 0, 0, [], None, None, None, False, None))

    ti_ids = tok(" " + r["titles_only"], add_special_tokens=False)["input_ids"]
    specs.append({"ids": pre_ids + ti_ids + suf_ids})
    metas.append((r, "anchor_title_only", "none", 0.0, None, N, len(ti_ids), 0, 0, len(ti_ids), [], None, None, None, False, None))

    if include_latent:
        add_latent("full_latent_L7_L6", "none", 1.0, None, list(range(N)))

    # Primary budget b=0.30
    k30 = int(C.PRIMARY_BUDGET * N)
    sel_phi30 = C.select_indices("phi_surprisal", k30, N, s_phi=s_phi, item_id=r["id"])
    already = set()
    for sel in C.DETERMINISTIC_SELECTORS:
        sp = C.select_indices(sel, k30, N, s_phi=s_phi, s_qwen=s_qwen, phi_ids=p_ids, phi_offs=p_offs,
                              passage=r["passage"], idf=idf, default_idf=default_idf, item_id=r["id"])
        if include_latent:
            add_latent("sparse_states_L7_L6", sel, C.PRIMARY_BUDGET, None, sp)
        add_text(chosen_text, sel, C.PRIMARY_BUDGET, None, sp)
        already.add((chosen_text, sel))
        if sel == "phi_surprisal":
            add_text(alt_text, sel, C.PRIMARY_BUDGET, None, sp)
            already.add((alt_text, sel))
    # R4: if the val-winning English arm is not already in the test grid (e.g. alt_text/first_k), add it.
    if extra_text_arm is not None and extra_text_arm not in already and extra_text_arm[0] in ("text_with_gaps", "text_compact"):
        emed, esel = extra_text_arm
        if esel in C.DETERMINISTIC_SELECTORS:
            sp = C.select_indices(esel, k30, N, s_phi=s_phi, s_qwen=s_qwen, phi_ids=p_ids, phi_offs=p_offs,
                                  passage=r["passage"], idf=idf, default_idf=default_idf, item_id=r["id"])
            add_text(emed, esel, C.PRIMARY_BUDGET, None, sp)

    for sd in C.SEEDS_RAND_PRIMARY:
        sp = C.select_indices("random", k30, N, seed=sd, item_id=r["id"])
        if include_latent:
            add_latent("sparse_states_L7_L6", "random", C.PRIMARY_BUDGET, sd, sp)
        add_text(chosen_text, "random", C.PRIMARY_BUDGET, sd, sp)
    for sd in C.SEEDS_SPAN_PRIMARY:
        sp = C.select_indices("random_span", k30, N, seed=sd, ref_sel=sel_phi30, item_id=r["id"])
        if include_latent:
            add_latent("sparse_states_L7_L6", "random_span", C.PRIMARY_BUDGET, sd, sp)
        add_text(chosen_text, "random_span", C.PRIMARY_BUDGET, sd, sp)
    add_summary(C.PRIMARY_BUDGET)

    # Secondary budgets b=0.10, 0.20 (descriptive only, C5)
    for bud in (0.10, 0.20):
        kb = int(bud * N)
        for sel in ("phi_surprisal", "qwen_surprisal"):
            sp = C.select_indices(sel, kb, N, s_phi=s_phi, s_qwen=s_qwen, item_id=r["id"])
            if include_latent:
                add_latent("sparse_states_L7_L6", sel, bud, None, sp)
            add_text(chosen_text, sel, bud, None, sp)
        for sd in C.SEEDS_RAND_SECONDARY:
            sp = C.select_indices("random", kb, N, seed=sd, item_id=r["id"])
            if include_latent:
                add_latent("sparse_states_L7_L6", "random", bud, sd, sp)
            add_text(chosen_text, "random", bud, sd, sp)
        add_summary(bud)

    return specs, metas


def pick_best_val_english(v_raw, chosen_text, alt_text):
    by_arm = collections.defaultdict(lambda: collections.defaultdict(list))
    for r in v_raw:
        if r["budget"] != C.PRIMARY_BUDGET:
            continue
        if r["medium"] in (chosen_text, alt_text, "qwen_summary"):
            by_arm[(r["medium"], r["selector"])][r["id"]].append(r["correct"])
    cands = []
    for (med, sel), by_id in by_arm.items():
        acc = float(np.mean([np.mean(vs) for vs in by_id.values()]))
        cands.append((acc, med, sel))
    cands.sort(key=lambda x: (-x[0], x[1], x[2]))
    return cands[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out-subdir", default=None)
    args = ap.parse_args()

    out_dir, tmp_dir = C.resolve_out_dirs(args.smoke, args.out_subdir)
    C.set_mlx_cache_limit(mx)

    if not args.smoke:
        C.verify_lock()
        C.refuse_overwrite([
            out_dir / "raw_stage2_val.jsonl",
            out_dir / "raw_stage2_test.jsonl",
            out_dir / "stage2_gates.json",
        ])

    gates = json.load(open(out_dir / "stage0_gates.json"))
    action = gates["NEXT_ACTION"]
    if action.startswith("STOP_"):
        print(f"Stage 0 decision is {action}; skipping Stage 2 cleanly.", flush=True)
        return
    g2_passed = (action == "RUN_FULL_STAGE1_STAGE2")
    chosen_text = gates["chosen_text"]
    alt_text = "text_compact" if chosen_text == "text_with_gaps" else "text_with_gaps"

    data = C.verify_and_load_data(smoke=args.smoke)
    tok_cpu = AutoTokenizer.from_pretrained(C.PHI_MODEL, local_files_only=True)
    pre_ids = tok_cpu(C.PROMPT_PRE, add_special_tokens=False)["input_ids"]
    idf, default_idf = C.compute_idf(tok_cpu, data["map_fit"] + data["train"])
    print(f"Stage 2 Phi-4 (smoke={args.smoke}, g2_passed={g2_passed}, chosen_text={chosen_text})", flush=True)

    W = b = None
    n_pairs = 0
    if g2_passed:
        W, b, n_pairs = fit_w7_to_w6(data["map_fit"], tmp_dir, chunk_size=500)

    def load_mapped_l6_fp16(sp_name):
        arr = np.load(tmp_dir / f"{sp_name}_q7_aligned.npy").astype(np.float32)
        offs = np.load(tmp_dir / f"{sp_name}_q7_offsets.npy")
        mapped = (arr @ W + b).astype(np.float16)
        return mapped, offs

    # 1. Val evaluation: Gate G3 + full V3 English menu.
    val_rows = data["val"]
    val_surp = [json.loads(l) for l in open(out_dir / "surprisals_val.jsonl")]
    val_sums = {(r["id"], r["budget"]): r for r in (json.loads(l) for l in open(out_dir / "summaries_val.jsonl"))}
    val_mapped, val_offs = load_mapped_l6_fp16("val") if g2_passed else (None, None)

    v_specs, v_metas = [], []
    for idx, (r, sm) in enumerate(zip(val_rows, val_surp)):
        sp, mt = build_item_jobs(r, idx, sm, val_sums, pre_ids, tok_cpu, idf, default_idf,
                                 chosen_text, alt_text, g2_passed, is_val_menu=True)
        v_specs.extend(sp)
        v_metas.extend(mt)

    with C.acquire_gpu_lock("stage2_val"):
        model, tok_mlx = load(C.PHI_MODEL)
        v_outs = generate_batch(model, tok_mlx._tokenizer, v_specs, val_mapped, val_offs,
                                batch_size=16, max_new=C.MAX_NEW_TOKENS, label="stage2_val")
        mem_val = C.check_mem(mx, "stage2_val_end", log=True)
        peak_val = mem_val["peak"] / 1e9
        del model, tok_mlx
        gc.collect()
        mx.clear_cache()
    print(f"[stage2_val] peak={peak_val:.2f}GB", flush=True)
    del val_mapped, val_offs

    v_raw = []
    for (r, med, sel, bud, sd, N, k, gaps, seps, n_real, sel_pos, ex_m, uncut, wtr, is_st, ov_txt), out in zip(v_metas, v_outs):
        v_raw.append(C.make_raw_row(r, med, sel, bud, sd, N, k, gaps, seps, n_real, sel_pos, ex_m, uncut, wtr, out,
                                    is_state_arm=is_st, override_ais_text=ov_txt))
    C.write_jsonl(out_dir / "raw_stage2_val.jsonl", v_raw)

    best_acc, best_med, best_sel = pick_best_val_english(v_raw, chosen_text, alt_text)
    fe_val = gates["full_english"]
    if g2_passed:
        fl_vals = [row["correct"] for row in v_raw if row["medium"] == "full_latent_L7_L6"]
        fl_acc = 100.0 * float(np.mean(fl_vals))
        g3_pass = bool(fl_acc >= fe_val - 10.0)
    else:
        fl_acc = None
        g3_pass = False

    b7_continue = bool(gates["B7_TEXT_CONTINUE"])
    if args.smoke:
        # R6: smoke logs real gates but forces full latent + text path to test every code path.
        include_latent = True
        run_test = True
        s2_action = "RUN_FULL_TEST_SMOKE_FORCED"
    elif g2_passed and g3_pass:
        include_latent = True
        run_test = True
        s2_action = "RUN_FULL_TEST"
    elif b7_continue:
        # R5: only continue text-only if B7_TEXT_CONTINUE is True.
        include_latent = False
        run_test = True
        s2_action = "RUN_TEXT_ONLY_TEST"
    else:
        include_latent = False
        run_test = False
        s2_action = "STOP_G3_AND_TEXT_FAIL"

    g3_info = {
        "smoke": args.smoke,
        "smoke_forced_full_path": bool(args.smoke),
        "g2_passed": g2_passed,
        "val_full_english": fe_val,
        "val_full_latent_L7_L6": round(fl_acc, 2) if fl_acc is not None else None,
        "G3_PASS": g3_pass,
        "B7_TEXT_CONTINUE": b7_continue,
        "n_map_fit_pairs": n_pairs,
        "run_latent_on_test": include_latent,
        "run_test": run_test,
        "NEXT_ACTION": s2_action,
        "chosen_text": chosen_text,
        "best_english_val_winner": {"medium": best_med, "selector": best_sel, "val_acc": round(100.0 * best_acc, 2)},
    }
    with open(out_dir / "stage2_gates.json", "w") as f:
        json.dump(g3_info, f, indent=2)
    print(json.dumps(g3_info, indent=2), flush=True)

    if not run_test:
        print(f"Stopping cleanly: {s2_action}", flush=True)
        for sp_name in ("val", "test"):
            (tmp_dir / f"{sp_name}_q7_aligned.npy").unlink(missing_ok=True)
            (tmp_dir / f"{sp_name}_q7_offsets.npy").unlink(missing_ok=True)
        return

    # 2. Test evaluation in 500-item chunks; model loaded inside lock, freed before release (R1).
    test_rows = data["test"]
    test_surp = [json.loads(l) for l in open(out_dir / "surprisals_test.jsonl")]
    test_sums = {(r["id"], r["budget"]): r for r in (json.loads(l) for l in open(out_dir / "summaries_test.jsonl"))}
    test_mapped, test_offs = load_mapped_l6_fp16("test") if include_latent else (None, None)

    raw_test_path = out_dir / "raw_stage2_test.jsonl"
    raw_test_path.unlink(missing_ok=True)
    chunk_size = 500
    for ci in range(0, len(test_rows), chunk_size):
        t_specs, t_metas = [], []
        end = min(ci + chunk_size, len(test_rows))
        for idx in range(ci, end):
            sp, mt = build_item_jobs(
                test_rows[idx], idx, test_surp[idx], test_sums, pre_ids, tok_cpu,
                idf, default_idf, chosen_text, alt_text, include_latent, is_val_menu=False,
                extra_text_arm=(best_med, best_sel),
            )
            t_specs.extend(sp)
            t_metas.extend(mt)
        with C.acquire_gpu_lock(f"stage2_test_{ci}"):
            t0 = time.time()
            model, tok_mlx = load(C.PHI_MODEL)
            t_outs = generate_batch(model, tok_mlx._tokenizer, t_specs, test_mapped, test_offs,
                                    batch_size=16, max_new=C.MAX_NEW_TOKENS, label=f"test_{ci}_{end}")
            mem_t = C.check_mem(mx, f"stage2_test_{ci}_{end}_end", log=True)
            peak_gb = mem_t["peak"] / 1e9
            print(f"[stage2_test_{ci}_{end}] {len(t_specs)} gens peak={peak_gb:.2f}GB ({time.time()-t0:.1f}s)", flush=True)
            del model, tok_mlx
            gc.collect()
            mx.clear_cache()
        chunk_raw = []
        for (r, med, sel, bud, sd, N, k, gaps, seps, n_real, sel_pos, ex_m, uncut, wtr, is_st, ov_txt), out in zip(t_metas, t_outs):
            chunk_raw.append(C.make_raw_row(r, med, sel, bud, sd, N, k, gaps, seps, n_real, sel_pos, ex_m, uncut, wtr, out,
                                            is_state_arm=is_st, override_ais_text=ov_txt))
        C.append_jsonl(raw_test_path, chunk_raw)

    for sp_name in ("val", "test"):
        (tmp_dir / f"{sp_name}_q7_aligned.npy").unlink(missing_ok=True)
        (tmp_dir / f"{sp_name}_q7_offsets.npy").unlink(missing_ok=True)

    print("Stage 2 complete.", flush=True)


if __name__ == "__main__":
    main()
