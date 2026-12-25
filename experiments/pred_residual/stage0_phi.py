"""Stage 0 (Phi-4-mini ONLY): surprisals + Gates G1, G2 + B7 val text check.

Usage:
  .venv/bin/python experiments/pred_residual/stage0_phi.py [--smoke]
Never loads Qwen. Acquires atomic GPU lock, releases cleanly in finally.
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C


def logits_from_h(model, h):
    m = model.model
    z = m.norm(h)
    return m.embed_tokens.as_linear(z) if model.args.tie_word_embeddings else model.lm_head(z)


def compute_surprisals_and_layer(model, tok, rows, layer=None, batch_size=8, label="phi", log_every_batches=0):
    """Compute causal surprisal -log P(t_i | 'Text: ', t_<i) and optional entering layer state."""
    prepped = []
    for r in rows:
        full_ids, start_idx, p_ids, p_offs = C.tokenize_with_prefix(tok, r["passage"])
        assert start_idx >= 1, f"start_idx must be >= 1 for {r['id']}"
        prepped.append((full_ids, start_idx, p_ids, p_offs))

    by_len = collections.defaultdict(list)
    for i, (full_ids, _, _, _) in enumerate(prepped):
        by_len[len(full_ids)].append(i)

    surps = [None] * len(rows)
    states = [None] * len(rows) if layer is not None else None
    t0 = time.time()
    done = 0
    nbatch = 0
    m = model.model

    for L, idxs in by_len.items():
        for k in range(0, len(idxs), batch_size):
            b = idxs[k:k + batch_size]
            x = mx.array([prepped[i][0] for i in b])
            h = m.embed_tokens(x)
            mask = create_attention_mask(h, None)
            kept = None
            for li, ly in enumerate(m.layers):
                if layer is not None and li == layer:
                    kept = h.astype(mx.bfloat16)
                h = ly(h, mask, None)
            # M2: eval hidden state first, then compute logits in position chunks of 32.
            if kept is not None:
                mx.eval(h, kept)
                kept_np = np.array(kept.astype(mx.float32))
            else:
                mx.eval(h)
                kept_np = None
            B_sz, L_sz = x.shape
            nll_np = np.empty((B_sz, L_sz - 1), dtype=np.float32)
            for p_start in range(0, L_sz - 1, C.SURPRISAL_POS_CHUNK):
                p_end = min(p_start + C.SURPRISAL_POS_CHUNK, L_sz - 1)
                lg_c = logits_from_h(model, h[:, p_start:p_end, :]).astype(mx.float32)
                lse_c = mx.logsumexp(lg_c, axis=-1, keepdims=True)
                tgt_c = x[:, p_start + 1:p_end + 1]
                nll_c = -mx.take_along_axis(lg_c - lse_c, tgt_c[:, :, None], axis=-1)[:, :, 0]
                mx.eval(nll_c)
                nll_np[:, p_start:p_end] = np.array(nll_c)
                del lg_c, lse_c, tgt_c, nll_c
            del h, kept, mask, x
            done += len(b)
            nbatch += 1
            should_log = (done % 200 == 0 or done == len(rows) or (log_every_batches > 0 and nbatch % log_every_batches == 0))
            # N1: check BEFORE mx.clear_cache() so cache/active spikes cannot hide.
            C.check_mem(mx, f"{label}_surp_b{nbatch}", log=should_log)
            mx.clear_cache()
            for j, i in enumerate(b):
                start_idx = prepped[i][1]
                # nll_np[j, pos-1] is -log P(full_ids[pos] | full_ids[:pos])
                s = nll_np[j, start_idx - 1:].astype(np.float64)
                assert len(s) == len(prepped[i][2]), f"surp len mismatch for {rows[i]['id']}"
                surps[i] = [round(float(v), 5) for v in s]
                if kept_np is not None:
                    states[i] = kept_np[j, start_idx:, :].astype(np.float16)
            if done % 200 == 0 or done == len(rows):
                print(f"[{label}] surprisal {done}/{len(rows)} ({time.time()-t0:.1f}s)", flush=True)
    return prepped, surps, states


def generate_batch(model, tok, items_specs, batch_size=16, max_new=C.MAX_NEW_TOKENS, label="gen", log_every_batches=0):
    """items_specs: list of dicts {ids, splice_layer (opt), splice_pos (opt), splice_vecs (opt)}.

    Always asserts B1 when splice_layer is not None (all passage positions must be GAP_ID).
    """
    m = model.model
    out_txt = [None] * len(items_specs)
    by_key = collections.defaultdict(list)
    for i, sp in enumerate(items_specs):
        by_key[(len(sp["ids"]), sp.get("splice_layer"))].append(i)

    t0 = time.time()
    done = 0
    nbatch = 0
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
                        # B1 hard check inside forward pass
                        p0, p1 = sp["p_start"], sp["p_end"]
                        assert all(t == C.GAP_ID for t in sp["ids"][p0:p1]), f"B1 leak in spec {i}"
                        pos = sp["splice_pos"]
                        if pos:
                            h_np[j, pos, :] = sp["splice_vecs"].astype(np.float32)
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
                # r2: stop Phi on both <|end|> (200020) and <|endoftext|> (199999) plus tok.eos_token_id
                for eid in (tok.eos_token_id, 200020, 199999):
                    if eid is not None and eid in toks:
                        toks = toks[:toks.index(eid)]
                txt = tok.decode(toks).split("\n")[0].strip()
                out_txt[i] = txt
            del cache, x, h, mask, lg, y, seq, g
            done += len(b)
            nbatch += 1
            should_log = (done % 400 == 0 or done == len(items_specs) or (log_every_batches > 0 and nbatch % log_every_batches == 0))
            # N1: check BEFORE mx.clear_cache().
            C.check_mem(mx, f"{label}_gen_b{nbatch}", log=should_log)
            mx.clear_cache()
            if done % 400 == 0 or done == len(items_specs):
                print(f"[{label}] gen {done}/{len(items_specs)} ({time.time()-t0:.1f}s)", flush=True)
    return out_txt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out-subdir", default=None)
    args = ap.parse_args()

    out_dir, tmp_dir = C.resolve_out_dirs(args.smoke, args.out_subdir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    if not args.smoke:
        C.verify_lock()
        C.refuse_overwrite([
            out_dir / "phi_surprisals_val.jsonl",
            out_dir / "phi_surprisals_test.jsonl",
            out_dir / "raw_stage0.jsonl",
            out_dir / "stage0_gates.json",
        ])

    data = C.verify_and_load_data(smoke=args.smoke)
    val_rows = data["val"]
    test_rows = data["test"]
    print(f"Stage 0 Phi-4 only (smoke={args.smoke}): val={len(val_rows)}, test={len(test_rows)}", flush=True)

    t_start = time.time()
    C.set_mlx_cache_limit(mx)
    with C.acquire_gpu_lock("stage0_phi"):
        model, tok_mlx = load(C.PHI_MODEL)
        tok = tok_mlx._tokenizer
        # Verify locked single-token IDs.
        assert tok(" _", add_special_tokens=False)["input_ids"] == [C.GAP_ID]
        assert tok(" ", add_special_tokens=False)["input_ids"] == [C.SPACE_ID]

        # 1. Compute causal Phi surprisals (and L6 states for val Gate G2).
        val_prep, val_s_phi, val_l6 = compute_surprisals_and_layer(model, tok, val_rows, layer=6, batch_size=8, label="phi_val")
        test_prep, test_s_phi, _ = compute_surprisals_and_layer(model, tok, test_rows, layer=None, batch_size=8, label="phi_test")

        # Save Phi surprisals & token metadata for Stage 1/2 and pred-opus recount (C9).
        for sp_name, rows, prep, surps in (("val", val_rows, val_prep, val_s_phi), ("test", test_rows, test_prep, test_s_phi)):
            meta = []
            for r, (_, _, p_ids, p_offs), s in zip(rows, prep, surps):
                meta.append({
                    "id": r["id"],
                    "split": sp_name,
                    "N_phi": len(p_ids),
                    "phi_token_ids": [int(x) for x in p_ids],
                    "phi_offsets": [[int(u), int(v)] for u, v in p_offs],
                    "s_phi": s,
                })
            C.write_jsonl(out_dir / f"phi_surprisals_{sp_name}.jsonl", meta)

        # Attach offsets for raw row construction.
        for r, (_, _, p_ids, p_offs) in zip(val_rows, val_prep):
            r["_phi_ids"] = p_ids
            r["_phi_offs"] = p_offs

        # 2. Build Gate G1 + G2 + B7 val specs (12 gens/item = 4,800 on full val).
        pre_ids = tok(C.PROMPT_PRE, add_special_tokens=False)["input_ids"]
        specs = []
        meta_rows = []
        for idx, r in enumerate(val_rows):
            p_ids = r["_phi_ids"]
            N = len(p_ids)
            suf_ids = tok(f"\nQuestion: {r['question']}\nAnswer:", add_special_tokens=False)["input_ids"]
            s_phi = val_s_phi[idx]
            l6 = val_l6[idx]
            k30 = int(C.PRIMARY_BUDGET * N)

            # Anchor: full_english
            specs.append({"ids": pre_ids + p_ids + suf_ids})
            meta_rows.append((r, "anchor", "none", 1.0, None, N, N, 0, 0, N, list(range(N)), None, False))

            # Anchor: no_passage
            np_ids = tok(C.PROMPT_NOPASS.format(q=r["question"]), add_special_tokens=False)["input_ids"]
            specs.append({"ids": np_ids})
            meta_rows.append((r, "anchor", "none", 0.0, None, N, 0, 0, 0, 0, [], None, False))

            # Anchor: title_only (r3: prepend space because PROMPT_PRE ends with 'Text:')
            ti_ids = tok(" " + r["titles_only"], add_special_tokens=False)["input_ids"]
            specs.append({"ids": pre_ids + ti_ids + suf_ids})
            meta_rows.append((r, "anchor_title_only", "none", 0.0, None, N, len(ti_ids), 0, 0, len(ti_ids), [], None, False))

            # B1 state mask: ALL N passage tokens are GAP_ID (1175)!
            all_gap = [C.GAP_ID] * N
            state_ids = pre_ids + all_gap + suf_ids
            p0, p1 = len(pre_ids), len(pre_ids) + N
            n_real = sum(1 for t in state_ids[p0:p1] if t != C.GAP_ID)

            # G2 ceiling at b=1.00: phi_own_L6 (all 1175 inputs)
            specs.append({
                "ids": state_ids, "p_start": p0, "p_end": p1,
                "splice_layer": 6,
                "splice_pos": [p0 + i for i in range(N)],
                "splice_vecs": l6,
            })
            meta_rows.append((r, "phi_own_L6", "none", 1.0, None, N, N, 0, 0, n_real, list(range(N)), N, True))

            # G2 at b=0.30: phi_surprisal
            sel_phi = C.select_indices("phi_surprisal", k30, N, s_phi=s_phi)
            specs.append({
                "ids": state_ids, "p_start": p0, "p_end": p1,
                "splice_layer": 6,
                "splice_pos": [p0 + i for i in sel_phi],
                "splice_vecs": l6[sel_phi] if sel_phi else np.zeros((0, l6.shape[1]), dtype=l6.dtype),
            })
            meta_rows.append((r, "phi_own_L6", "phi_surprisal", C.PRIMARY_BUDGET, None, N, k30, N - k30, 0, n_real, sel_phi, k30, True))

            # G2 at b=0.30: random (5 seeds, r1: keyed by (seed, item_id))
            for sd in C.SEEDS_RAND_PRIMARY:
                sel_r = C.select_indices("random", k30, N, seed=sd, item_id=r["id"])
                specs.append({
                    "ids": state_ids, "p_start": p0, "p_end": p1,
                    "splice_layer": 6,
                    "splice_pos": [p0 + i for i in sel_r],
                    "splice_vecs": l6[sel_r] if sel_r else np.zeros((0, l6.shape[1]), dtype=l6.dtype),
                })
                meta_rows.append((r, "phi_own_L6", "random", C.PRIMARY_BUDGET, sd, N, k30, N - k30, 0, n_real, sel_r, k30, True))

            # B7 val text check (both formats) at b=0.30, phi_surprisal
            sel_set = set(sel_phi)
            gapped = [p_ids[i] if i in sel_set else C.GAP_ID for i in range(N)]
            specs.append({"ids": pre_ids + gapped + suf_ids})
            meta_rows.append((r, "text_with_gaps", "phi_surprisal", C.PRIMARY_BUDGET, None, N, k30, N - k30, 0, k30, sel_phi, None, False))

            comp, seps = C.build_compact_ids(p_ids, sel_phi)
            specs.append({"ids": pre_ids + comp + suf_ids})
            meta_rows.append((r, "text_compact", "phi_surprisal", C.PRIMARY_BUDGET, None, N, k30, 0, seps, k30, sel_phi, None, False))

        print(f"[stage0] Running {len(specs)} Phi-4 val generations ...", flush=True)
        t_gen = time.time()
        outputs = generate_batch(model, tok, specs, batch_size=16, max_new=C.MAX_NEW_TOKENS, label="stage0_val")
        gen_s = time.time() - t_gen
        print(f"[stage0] {len(specs)} gens in {gen_s:.1f}s ({len(specs)/max(gen_s,1e-6):.1f} gen/s)", flush=True)
        mem_info = C.check_mem(mx, "stage0_end", log=True)
        peak_gb = mem_info["peak"] / 1e9

        # Save raw JSONL
        raw_rows = []
        for (r, med, sel, bud, sd, N, k, gaps, seps, n_real, sel_pos, ex_m, is_st), out in zip(meta_rows, outputs):
            raw_rows.append(C.make_raw_row(
                r, med, sel, bud, sd, N, k, gaps, seps, n_real, sel_pos, ex_m, None, None, out, is_state_arm=is_st
            ))
        C.write_jsonl(out_dir / "raw_stage0.jsonl", raw_rows)

        # P1: free model inside the lock before releasing.
        del model, tok_mlx, tok, val_l6
        gc.collect()
        mx.clear_cache()

    # Evaluate Gates G1, G2, and B7 text check (CPU only).
    def get_scores(med, sel, bud=None):
        by_id = collections.defaultdict(list)
        clusters = {}
        for row in raw_rows:
            if row["medium"] == med and row["selector"] == sel and (bud is None or row["budget"] == bud):
                by_id[row["id"]].append(row["correct"])
                clusters[row["id"]] = row["cluster"]
        ids = sorted(by_id.keys())
        return np.array([np.mean(by_id[i]) for i in ids]), [clusters[i] for i in ids], ids

    fe, cl, _ = get_scores("anchor", "none", 1.0)
    np_, _, _ = get_scores("anchor", "none", 0.0)
    ti, _, _ = get_scores("anchor_title_only", "none", 0.0)
    p100, _, _ = get_scores("phi_own_L6", "none", 1.0)
    p30, _, _ = get_scores("phi_own_L6", "phi_surprisal", C.PRIMARY_BUDGET)
    pr30, _, _ = get_scores("phi_own_L6", "random", C.PRIMARY_BUDGET)
    tg30, _, _ = get_scores("text_with_gaps", "phi_surprisal", C.PRIMARY_BUDGET)
    tc30, _, _ = get_scores("text_compact", "phi_surprisal", C.PRIMARY_BUDGET)

    diff_g1_np = float(100 * (fe.mean() - np_.mean()))
    diff_g1_ti = float(100 * (fe.mean() - ti.mean()))
    g1_pass = bool(diff_g1_np >= 25.0 and diff_g1_ti >= 25.0)

    p30_gap_fe = float(100 * (p30.mean() - fe.mean()))
    p30_vs_rnd = [100 * x for x in C.cluster_bootstrap_ci(p30 - pr30, cl)]
    g2_pass = bool(p30_gap_fe >= -5.0 and p30_vs_rnd[0] >= 5.0 and p30_vs_rnd[1] > 0.0)

    # B7: text format choice & text gate (tie -> text_with_gaps)
    chosen_text = "text_compact" if tc30.mean() > tg30.mean() else "text_with_gaps"
    chosen_arr = tc30 if chosen_text == "text_compact" else tg30
    text_gap_fe = float(100 * (chosen_arr.mean() - fe.mean()))
    text_gate_pass = bool(text_gap_fe >= -10.0)

    # R3: verify answer_in_selection >= 99% at full selection on val.
    full_ais = [row["answer_in_selection"] for row in raw_rows if row["medium"] == "anchor" and row["budget"] == 1.0]
    ais_full_rate = float(np.mean(full_ais))
    assert ais_full_rate >= 0.99, f"R3 answer_in_selection full rate too low: {ais_full_rate:.3f}"

    real_next_action = (
        "STOP_UNINFORMATIVE" if not g1_pass else
        ("RUN_FULL_STAGE1_STAGE2" if g2_pass else
         ("RUN_TEXT_ONLY_STAGE1_STAGE2" if text_gate_pass else "STOP_G2_AND_TEXT_FAIL"))
    )
    # R6: smoke logs real gates but forces the full latent + text path to test every code path.
    next_action = "RUN_FULL_STAGE1_STAGE2" if args.smoke else real_next_action

    summary = {
        "smoke": args.smoke,
        "smoke_forced_full_path": bool(args.smoke),
        "elapsed_s": round(time.time() - t_start, 1),
        "gen_per_sec": round(len(specs) / max(gen_s, 1e-6), 2),
        "n_val": len(val_rows),
        "full_english": round(100 * float(fe.mean()), 2),
        "no_passage": round(100 * float(np_.mean()), 2),
        "title_only": round(100 * float(ti.mean()), 2),
        "ais_full_rate": round(100 * ais_full_rate, 2),
        "G1_diff_no_passage": round(diff_g1_np, 2),
        "G1_diff_title_only": round(diff_g1_ti, 2),
        "G1_PASS": g1_pass,
        "phi_own_L6_100": round(100 * float(p100.mean()), 2),
        "phi_own_L6_30_phi_surprisal": round(100 * float(p30.mean()), 2),
        "phi_own_L6_30_random_5seed": round(100 * float(pr30.mean()), 2),
        "G2_minus_full_english": round(p30_gap_fe, 2),
        "G2_minus_random_ci": [round(x, 2) for x in p30_vs_rnd],
        "G2_PASS": g2_pass,
        "val_text_with_gaps_30": round(100 * float(tg30.mean()), 2),
        "val_text_compact_30": round(100 * float(tc30.mean()), 2),
        "chosen_text": chosen_text,
        "B7_text_minus_full_english": round(text_gap_fe, 2),
        "B7_TEXT_CONTINUE": text_gate_pass,
        "real_NEXT_ACTION": real_next_action,
        "NEXT_ACTION": next_action,
    }
    with open(out_dir / "stage0_gates.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
