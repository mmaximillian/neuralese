"""M4/N2 memory verification test (TRAIN split only; >= 150 distinct sequence lengths).

Do NOT run until Max gives the go-ahead AND pred-opus signs off AUDIT_r5.md patch.
Tests:
  1. Phi-4 surprisal on all 300 train rows (181 distinct lengths), logging every 25 batches.
  2. Phi-4 generator on ALL 181 distinct train lengths: plain English + all-1175 own-L6 state arm,
     logging every 25 batches.
  3. Qwen3-4B surprisal on all 300 train rows (186 distinct lengths), logging every 25 batches.
Enforces mx.set_cache_limit(4 GiB) and N1 active+cache<=20GB, peak<=20GB, rss_max<=30GB before clear_cache().
"""
import gc
import json
import sys
from pathlib import Path

import mlx.core as mx
from mlx_lm import load

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common as C
import stage0_phi as S0
import stage1_qwen_states as S1


def select_distinct_length_train_rows(rows, tok, min_distinct=150):
    seen = set()
    picked = []
    for r in rows:
        full_ids, _, _, _ = C.tokenize_with_prefix(tok, r["passage"])
        L = len(full_ids)
        if L not in seen:
            seen.add(L)
            picked.append(r)
    assert len(seen) >= min_distinct, f"Only {len(seen)} distinct lengths in train (need >= {min_distinct})"
    return picked, len(seen)


def main():
    C.set_mlx_cache_limit(mx)
    data = C.verify_and_load_data(smoke=True)
    train_rows = data["train"]
    report = {}

    # 1. Phi-4 surprisal (all 300 train rows / 181 distinct lengths) + generator (181 plain + 181 state).
    with C.acquire_gpu_lock("test_mem_r5_phi"):
        model, tok_mlx = load(C.PHI_MODEL)
        tok = tok_mlx._tokenizer
        picked, n_dist = select_distinct_length_train_rows(train_rows, tok, 150)
        print(f"[M4/N2 phi] testing all {len(train_rows)} train rows ({n_dist} distinct lengths)", flush=True)
        tr_prep, _, tr_l6 = S0.compute_surprisals_and_layer(
            model, tok, train_rows, layer=6, batch_size=8, label="m4_phi", log_every_batches=25
        )
        mem_phi_surp = C.check_mem(mx, "m4_phi_surp_done", log=True)

        # Map row id -> (p_ids, l6) for the 181 distinct-length rows.
        by_id = {r["id"]: (tr_prep[i][2], tr_l6[i]) for i, r in enumerate(train_rows)}
        pre_ids = tok(C.PROMPT_PRE, add_special_tokens=False)["input_ids"]
        specs = []
        for r in picked:
            p_ids, l6 = by_id[r["id"]]
            N = len(p_ids)
            suf_ids = tok(f"\nQuestion: {r['question']}\nAnswer:", add_special_tokens=False)["input_ids"]
            # Plain English arm
            specs.append({"ids": pre_ids + p_ids + suf_ids})
            # State arm: ALL N passage tokens are GAP_ID (1175), own L6 spliced at layer 6 (B1 enforced).
            p0, p1 = len(pre_ids), len(pre_ids) + N
            specs.append({
                "ids": pre_ids + [C.GAP_ID] * N + suf_ids,
                "p_start": p0,
                "p_end": p1,
                "splice_layer": 6,
                "splice_pos": [p0 + i for i in range(N)],
                "splice_vecs": l6,
            })
        print(f"[M4/N2 phi_gen] testing {len(specs)} prompts ({n_dist} plain + {n_dist} all-1175 state)", flush=True)
        S0.generate_batch(model, tok, specs, batch_size=8, max_new=C.MAX_NEW_TOKENS, label="m4_phi_gen", log_every_batches=25)
        mem_phi_gen = C.check_mem(mx, "m4_phi_gen_done", log=True)

        del model, tok_mlx, tok, tr_l6, by_id
        gc.collect()
        mx.clear_cache()
        report["phi"] = {
            "n_distinct_lengths": n_dist,
            "n_gen_prompts": len(specs),
            "surp_mem": mem_phi_surp,
            "gen_mem": mem_phi_gen,
        }

    # 2. Qwen3-4B surprisal (all 300 train rows / 186 distinct lengths).
    with C.acquire_gpu_lock("test_mem_r5_qwen"):
        model, tok_q_mlx = load(C.QWEN_MODEL)
        tok_q = tok_q_mlx._tokenizer
        picked_q, n_dist_q = select_distinct_length_train_rows(train_rows, tok_q, 150)
        print(f"[M4/N2 qwen] testing all {len(train_rows)} train rows ({n_dist_q} distinct lengths)", flush=True)
        S1.qwen_surprisal_and_l7(model, tok_q, train_rows, layer=7, batch_size=8, label="m4_qwen", log_every_batches=25)
        mem_qwen_surp = C.check_mem(mx, "m4_qwen_surp_done", log=True)

        del model, tok_q_mlx, tok_q
        gc.collect()
        mx.clear_cache()
        report["qwen"] = {"n_distinct_lengths": n_dist_q, "surp_mem": mem_qwen_surp}

    out = C.HERE / "out_smoke_r5" / "mem_test_r5.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w") as f:
        json.dump(report, f, indent=2)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
