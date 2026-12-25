"""Stage 1 (Qwen3-4B ONLY): causal surprisals, budgeted summaries, and (if G2 passed) L7 states.

Usage:
  .venv/bin/python experiments/pred_residual/stage1_qwen_states.py [--smoke]
R1: loads Qwen INSIDE each GPU lock block, deletes model + gc + mx.clear_cache() BEFORE releasing lock.
R2: uses Qwen chat template, keeps all non-empty lines joined with '; ', stops at EOS, cuts to k.
R7: verifies LOCK.json and refuses to overwrite real outputs outside smoke.
"""
import argparse
import collections
import gc
import json
import math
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


def qwen_surprisal_and_l7(model, tok_q, rows, layer=None, batch_size=8, label="qwen", log_every_batches=0):
    prepped = []
    for r in rows:
        full_ids, start_idx, q_ids, q_offs = C.tokenize_with_prefix(tok_q, r["passage"])
        assert start_idx >= 1, f"start_idx must be >= 1 for {r['id']}"
        prepped.append((full_ids, start_idx, q_ids, q_offs))

    by_len = collections.defaultdict(list)
    for i, (full_ids, _, _, _) in enumerate(prepped):
        by_len[len(full_ids)].append(i)

    surps = [None] * len(rows)
    states = [None] * len(rows) if layer is not None else None
    m = model.model
    t0 = time.time()
    done = 0
    nbatch = 0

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
            # N1: check BEFORE mx.clear_cache().
            C.check_mem(mx, f"{label}_surp_b{nbatch}", log=should_log)
            mx.clear_cache()
            for j, i in enumerate(b):
                start_idx = prepped[i][1]
                s = nll_np[j, start_idx - 1:].astype(np.float64)
                assert len(s) == len(prepped[i][2])
                surps[i] = [round(float(v), 5) for v in s]
                if kept_np is not None:
                    states[i] = kept_np[j, start_idx:, :].astype(np.float16)
            if done % 200 == 0 or done == len(rows):
                print(f"[{label}] {done}/{len(rows)} ({time.time()-t0:.1f}s)", flush=True)
    return prepped, surps, states


def generate_summaries_batch(model, tok_q, tok_phi, rows, phi_lens, batch_size=8, label="qwen_sum"):
    """R2: chat template, keep all lines joined with '; ', stop at EOS, then cut to k Phi tokens."""
    m = model.model
    jobs = []
    for r, N_phi in zip(rows, phi_lens):
        for bud in C.BUDGETS:
            k = int(bud * N_phi)
            n_words = max(1, math.floor(C.SUMMARY_WORDS_RATIO * k))
            user_prompt = C.SUMMARY_PROMPT.format(n_words=n_words, passage=r["passage"])
            chat_txt = tok_q.apply_chat_template(
                [{"role": "user", "content": user_prompt}],
                tokenize=False,
                add_generation_prompt=True,
            )
            ids = tok_q(chat_txt, add_special_tokens=False)["input_ids"]
            max_new = max(24, int(2.0 * k))
            jobs.append((r["id"], bud, k, n_words, ids, max_new))

    by_len = collections.defaultdict(list)
    for i, job in enumerate(jobs):
        by_len[len(job[4])].append(i)

    results = [None] * len(jobs)
    t0 = time.time()
    done = 0
    nbatch = 0
    for L, idxs in by_len.items():
        for start in range(0, len(idxs), batch_size):
            b = idxs[start:start + batch_size]
            max_new = max(jobs[i][5] for i in b)
            cache = make_prompt_cache(model)
            x = mx.array([jobs[i][4] for i in b])
            h = m.embed_tokens(x)
            mask = create_attention_mask(h, cache[0])
            for ly, c in zip(m.layers, cache):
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
                rid, bud, k, n_words, _, item_max = jobs[i]
                toks = g_np[j, :item_max].tolist()
                for eid in (tok_q.eos_token_id, 151643, 151645):
                    if eid is not None and eid in toks:
                        toks = toks[:toks.index(eid)]
                decoded = tok_q.decode(toks)
                lines = [ln.strip() for ln in decoded.splitlines() if ln.strip()]
                raw = "; ".join(lines).strip()
                phi_toks = tok_phi(raw, add_special_tokens=False)["input_ids"]
                uncut = len(phi_toks)
                kept_toks = phi_toks[:k]
                was_trunc = int(uncut > k)
                trunc_txt = tok_phi.decode(kept_toks)
                results[i] = {
                    "id": rid,
                    "budget": bud,
                    "k": k,
                    "n_words": n_words,
                    "raw_summary": raw,
                    "uncut_phi_tokens": uncut,
                    "kept_phi_tokens": len(kept_toks),
                    "truncated_text": trunc_txt,
                    "was_truncated": was_trunc,
                }
            done += len(b)
            del cache, x, h, mask, lg, y, seq, g
            # N1: check BEFORE mx.clear_cache().
            C.check_mem(mx, f"{label}_gen", log=(done % 200 == 0 or done == len(jobs)))
            mx.clear_cache()
            if done % 200 == 0 or done == len(jobs):
                print(f"[{label}] {done}/{len(jobs)} ({time.time()-t0:.1f}s)", flush=True)
    return results


def extract_map_fit_l7(tok_phi, map_rows, tmp_dir: Path, chunk_size=500):
    """R1: load Qwen inside lock per chunk, free + gc + clear_cache before releasing lock."""
    pair_meta = []
    for ci in range(0, len(map_rows), chunk_size):
        chunk = map_rows[ci:ci + chunk_size]
        with C.acquire_gpu_lock(f"stage1_map_{ci}"):
            t0 = time.time()
            model, tok_q_mlx = load(C.QWEN_MODEL)
            tok_q = tok_q_mlx._tokenizer
            m = model.model
            prepped = []
            for r in chunk:
                full_ids, start_idx, q_ids, q_offs = C.tokenize_with_prefix(tok_q, r["passage"])
                _, _, p_ids, p_offs = C.tokenize_with_prefix(tok_phi, r["passage"])
                eq = {v: j for j, (u, v) in enumerate(q_offs) if j > 0 and v > u}
                ep = {v: j for j, (u, v) in enumerate(p_offs) if j > 0 and v > u}
                shared = sorted(set(eq) & set(ep))
                q_idx = [eq[v] for v in shared]
                p_idx = [ep[v] for v in shared]
                prepped.append((full_ids, start_idx, q_idx, p_idx))
                pair_meta.append({"id": r["id"], "p_idx": p_idx})

            by_len = collections.defaultdict(list)
            for i, (full_ids, _, _, _) in enumerate(prepped):
                by_len[len(full_ids)].append(i)

            chunk_vecs = [None] * len(chunk)
            for L, idxs in by_len.items():
                for k in range(0, len(idxs), 12):
                    b = idxs[k:k + 12]
                    x = mx.array([prepped[i][0] for i in b])
                    h = m.embed_tokens(x)
                    mask = create_attention_mask(h, None)
                    for li in range(7):
                        h = m.layers[li](h, mask, None)
                    mx.eval(h)
                    h_np = np.array(h.astype(mx.float16))
                    del x, h, mask
                    # N1: check BEFORE mx.clear_cache().
                    C.check_mem(mx, f"stage1_map_{ci}")
                    mx.clear_cache()
                    for j, i in enumerate(b):
                        start_idx, q_idx = prepped[i][1], prepped[i][2]
                        abs_idx = [start_idx + qi for qi in q_idx]
                        chunk_vecs[i] = h_np[j, abs_idx, :]
            arr = np.concatenate(chunk_vecs, axis=0)
            np.save(tmp_dir / f"map_q7_{ci}.npy", arr)
            mem_info = C.check_mem(mx, f"stage1_map_{ci}_end", log=True)
            print(f"[stage1_map] chunk {ci}..{ci+len(chunk)} pairs={arr.shape[0]} peak={mem_info['peak']/1e9:.2f}GB ({time.time()-t0:.1f}s)", flush=True)
            del model, tok_q_mlx, m, chunk_vecs, arr
            gc.collect()
            mx.clear_cache()
    with open(tmp_dir / "map_pair_meta.json", "w") as f:
        json.dump(pair_meta, f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--out-subdir", default=None)
    args = ap.parse_args()

    out_dir, tmp_dir = C.resolve_out_dirs(args.smoke, args.out_subdir)
    tmp_dir.mkdir(parents=True, exist_ok=True)
    C.set_mlx_cache_limit(mx)

    if not args.smoke:
        C.verify_lock()
        C.refuse_overwrite([
            out_dir / "surprisals_val.jsonl",
            out_dir / "surprisals_test.jsonl",
            out_dir / "summaries_val.jsonl",
            out_dir / "summaries_test.jsonl",
        ])

    gates = json.load(open(out_dir / "stage0_gates.json"))
    action = gates["NEXT_ACTION"]
    if action.startswith("STOP_"):
        print(f"Stage 0 decision is {action}; skipping Stage 1 cleanly.", flush=True)
        return
    need_latent = (action == "RUN_FULL_STAGE1_STAGE2")

    data = C.verify_and_load_data(smoke=args.smoke)
    tok_phi = AutoTokenizer.from_pretrained(C.PHI_MODEL, local_files_only=True)
    print(f"Stage 1 Qwen3-4B (smoke={args.smoke}, need_latent={need_latent})", flush=True)

    # 1. val + test surprisals & L7 states (model loaded inside lock, freed before release).
    for sp_name in ("val", "test"):
        rows = data[sp_name]
        phi_meta = [json.loads(l) for l in open(out_dir / f"phi_surprisals_{sp_name}.jsonl")]
        assert [m["id"] for m in phi_meta] == [r["id"] for r in rows]

        with C.acquire_gpu_lock(f"stage1_{sp_name}"):
            model, tok_q_mlx = load(C.QWEN_MODEL)
            tok_q = tok_q_mlx._tokenizer
            layer = 7 if need_latent else None
            q_prep, q_surps, q_states = qwen_surprisal_and_l7(model, tok_q, rows, layer=layer, batch_size=8, label=f"qwen_{sp_name}")
            C.check_mem(mx, f"stage1_{sp_name}_end", log=True)
            del model, tok_q_mlx
            gc.collect()
            mx.clear_cache()

        combined = []
        packed_l7 = []
        for r, pm, (_, _, q_ids, q_offs), qs in zip(rows, phi_meta, q_prep, q_surps):
            p_offs = [tuple(x) for x in pm["phi_offsets"]]
            s_qwen_on_phi = C.project_qwen_surprisal_to_phi(p_offs, q_offs, qs)
            q_map_idx, is_exact = C.align_qwen_to_phi_causal(p_offs, q_offs)
            combined.append({
                "id": r["id"],
                "split": sp_name,
                "N_phi": pm["N_phi"],
                "phi_token_ids": pm["phi_token_ids"],
                "phi_offsets": pm["phi_offsets"],
                "s_phi": pm["s_phi"],
                "s_qwen_on_phi": [round(float(v), 5) for v in s_qwen_on_phi],
                "qwen_offsets": [[int(u), int(v)] for u, v in q_offs],
                "s_qwen_raw": qs,
                "q_map_idx": [int(x) for x in q_map_idx],
                "is_exact_offset": [int(x) for x in is_exact],
            })
        C.write_jsonl(out_dir / f"surprisals_{sp_name}.jsonl", combined)
        if need_latent:
            offsets = [0]
            for c_row, st in zip(combined, q_states):
                aligned = st[c_row["q_map_idx"]]
                packed_l7.append(aligned)
                offsets.append(offsets[-1] + aligned.shape[0])
            np.save(tmp_dir / f"{sp_name}_q7_aligned.npy", np.concatenate(packed_l7, axis=0))
            np.save(tmp_dir / f"{sp_name}_q7_offsets.npy", np.array(offsets, dtype=np.int64))
            del packed_l7, q_states

        # Summaries (chunked by 350 items; model loaded inside lock, freed before release).
        phi_lens = [pm["N_phi"] for pm in phi_meta]
        all_sums = []
        for ci in range(0, len(rows), 350):
            with C.acquire_gpu_lock(f"stage1_sum_{sp_name}_{ci}"):
                model, tok_q_mlx = load(C.QWEN_MODEL)
                tok_q = tok_q_mlx._tokenizer
                all_sums.extend(generate_summaries_batch(
                    model, tok_q, tok_phi, rows[ci:ci + 350], phi_lens[ci:ci + 350],
                    batch_size=8, label=f"sum_{sp_name}_{ci}"
                ))
                C.check_mem(mx, f"stage1_sum_{sp_name}_{ci}_end", log=True)
                del model, tok_q_mlx
                gc.collect()
                mx.clear_cache()
        C.write_jsonl(out_dir / f"summaries_{sp_name}.jsonl", all_sums)
        empty_rate = float(np.mean([s["kept_phi_tokens"] == 0 for s in all_sums]))
        med_ratio = float(np.median([s["kept_phi_tokens"] / max(s["k"], 1) for s in all_sums]))
        print(f"[sum_{sp_name}] empty_rate={empty_rate:.3f}, median_kept_over_k={med_ratio:.3f}", flush=True)

    if need_latent:
        extract_map_fit_l7(tok_phi, data["map_fit"], tmp_dir, chunk_size=500)

    print("Stage 1 complete.", flush=True)


if __name__ == "__main__":
    main()
