#!/usr/bin/env python3
"""Amendment 12 fast pipeline: score Phi base FIRST, then Gemma 3/3 on Phi 0/3, then Qwen + Phi LoRA.

Usage:
  .venv/bin/python experiments/concept_gap/score_phi_first.py --step all
  .venv/bin/python experiments/concept_gap/score_phi_first.py --step phi --limit 5
"""

from __future__ import annotations

import argparse
import gc
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
RAW_DIR = HERE / "raw"
sys.path.insert(0, str(HERE))

import build_entities as be  # reuse exact prompt, normalization, alias_match, GpuLock, model IDs

OBS_CANDIDATES = RAW_DIR / "obs_candidates.jsonl"
OBS_PHI_BASE = RAW_DIR / "obs_phi_base.jsonl"
OBS_GEMMA = RAW_DIR / "obs_gemma_on_phi0.jsonl"
OBS_PHI_UNKNOWN = RAW_DIR / "obs_phi_unknown.jsonl"
OBS_QWEN_PHI_LORA = RAW_DIR / "obs_qwen_phi_lora.jsonl"
BATCH1_PHI_UNKNOWN = RAW_DIR / "b1_phi_unknown.jsonl"


def run_phi_first(limit: int | None = None) -> None:
    from mlx_lm import load as mlx_load

    candidates = be.load_jsonl(OBS_CANDIDATES)
    if limit is not None:
        candidates = candidates[:limit]

    print(f"[obs-phi] Scoring Phi base (LoRA OFF) on {len(candidates)} obscure candidates...", flush=True)
    with be.GpuLock(be.LOCK_DIR):
        t0 = time.time()
        model, tokenizer = mlx_load(be.RECEIVER_ID)
        print(f"[obs-phi] Loaded base {be.RECEIVER_ID} in {time.time() - t0:.1f}s", flush=True)

        rows: list[dict[str, Any]] = []
        dist: Counter[int] = Counter()
        for idx, ent in enumerate(candidates, 1):
            q_recs: list[dict[str, Any]] = []
            score = 0
            for qi, qobj in enumerate(ent["questions"]):
                prompt = be.format_chat(tokenizer, qobj["q"], system_msg=be.SHORT_ANSWER_SYSTEM)
                raw = be.greedy_generate(model, tokenizer, prompt, max_tokens=32)
                ans = be.clean_model_answer(raw)
                ok = be.alias_match(ans, qobj["answer"], qobj.get("aliases", []))
                score += int(ok)
                q_recs.append({
                    "q_idx": qi,
                    "q": qobj["q"],
                    "gold": qobj["answer"],
                    "prompt": prompt,
                    "raw_answer": raw,
                    "clean_answer": ans,
                    "correct": ok,
                })
            dist[score] += 1
            rows.append({
                "id": ent["id"],
                "name": ent["name"],
                "type": ent["type"],
                "tier": ent["tier"],
                "phi_score_base": score,
                "questions": q_recs,
            })
            if idx % 25 == 0 or idx == len(candidates):
                print(
                    f"[obs-phi] {idx}/{len(candidates)} | phi_base_dist={dict(sorted(dist.items()))} | "
                    f"elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )

        del model
        be.clear_mlx()

    out = OBS_PHI_BASE if limit is None else RAW_DIR / "obs_phi_base_smoke.jsonl"
    be.write_jsonl(out, rows)
    print(f"[obs-phi] Saved {len(rows)} rows to {out} | phi0={dist[0]}", flush=True)


def run_gemma_on_phi0(limit: int | None = None) -> None:
    from mlx_lm import load as mlx_load

    cand_map = {r["id"]: r for r in be.load_jsonl(OBS_CANDIDATES)}
    phi_rows = be.load_jsonl(OBS_PHI_BASE)
    phi0_ids = [r["id"] for r in phi_rows if r["phi_score_base"] == 0]
    targets = [cand_map[eid] for eid in phi0_ids if eid in cand_map]
    if limit is not None:
        targets = targets[:limit]

    print(f"[obs-gemma] Checking {len(targets)} Phi 0/3 candidates with Gemma 26B (need 3/3 right)...", flush=True)
    with be.GpuLock(be.LOCK_DIR):
        t0 = time.time()
        model, tokenizer = mlx_load(be.GEMMA_PATH)
        print(f"[obs-gemma] Loaded Gemma in {time.time() - t0:.1f}s", flush=True)

        check_rows: list[dict[str, Any]] = []
        survivors: list[dict[str, Any]] = []

        for idx, ent in enumerate(targets, 1):
            g_score = 0
            q_recs: list[dict[str, Any]] = []
            for qi, qobj in enumerate(ent["questions"]):
                prompt = be.format_chat(tokenizer, qobj["q"], system_msg=be.SHORT_ANSWER_SYSTEM)
                raw = be.greedy_generate(model, tokenizer, prompt, max_tokens=48)
                ans = be.clean_model_answer(raw)
                ok = be.alias_match(ans, qobj["answer"], qobj.get("aliases", []))
                verdict = "MATCH" if ok else "NO_ALIAS"
                judge_raw = ""
                if not ok:
                    ans_norm = be.normalize_text(ans)
                    if ans_norm and ans_norm not in {"unknown", "i don t know", "dont know"}:
                        judge_user = (
                            f"Question: {qobj['q']}\n"
                            f"Gold answer: {qobj['answer']} "
                            f"(aliases: {', '.join(qobj.get('aliases', [])) or 'none'})\n"
                            f"Model answer: {ans}\n\n"
                            "Is the model answer equivalent/correct for this question? "
                            "Reply with ONLY one word: CORRECT or WRONG."
                        )
                        j_prompt = be.format_chat(tokenizer, judge_user)
                        judge_raw = be.greedy_generate(model, tokenizer, j_prompt, max_tokens=16)
                        if "CORRECT" in be.clean_model_answer(judge_raw).upper():
                            ok = True
                            verdict = "JUDGE_CORRECT"
                        else:
                            verdict = "JUDGE_WRONG"
                    else:
                        verdict = "UNKNOWN"
                g_score += int(ok)
                q_recs.append({
                    "q_idx": qi,
                    "q": qobj["q"],
                    "gold": qobj["answer"],
                    "raw_answer": raw,
                    "clean_answer": ans,
                    "correct": ok,
                    "verdict": verdict,
                    "judge_raw": judge_raw,
                })
            rec = {
                "id": ent["id"],
                "name": ent["name"],
                "type": ent["type"],
                "gemma_score": g_score,
                "questions": q_recs,
            }
            check_rows.append(rec)
            if g_score == 3:
                s = dict(ent)
                s["gemma_score"] = 3
                s["phi_score_base"] = 0
                survivors.append(s)
            if idx % 10 == 0 or idx == len(targets):
                print(
                    f"[obs-gemma] {idx}/{len(targets)} | gemma_3of3={len(survivors)} | elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )

        del model
        be.clear_mlx()

    be.write_jsonl(OBS_GEMMA, check_rows)
    be.write_jsonl(OBS_PHI_UNKNOWN, survivors)
    print(f"[obs-gemma] Done! phi_unknown (obs batch, Gemma 3/3): {len(survivors)}/{len(targets)}", flush=True)


def run_qwen_and_phi_lora() -> None:
    import mlx.core as mx
    from mlx.utils import tree_unflatten
    from mlx_lm import load as mlx_load
    from mlx_lm.tuner.utils import linear_to_lora_layers

    # Also find batch 1 entities with phi_base==0 AND gemma_score==3 (alias_match==True on all 3)
    b1_gemma: dict[str, int] = Counter()
    for r in be.load_jsonl(be.GEMMA_RAW_PATH):
        if r.get("alias_match") or r.get("verdict") == "MATCH":
            b1_gemma[r["id"]] += 1
    b1_phi_map = {r["id"]: r for r in be.load_jsonl(be.PHI_RAW_PATH)}
    b1_cand_map = {r["id"]: r for r in be.load_jsonl(be.CANDIDATES_PATH) if not r.get("is_invented")}
    b1_surv: list[dict[str, Any]] = []
    for eid, p in b1_phi_map.items():
        if p["phi_score_base"] == 0 and b1_gemma.get(eid, 0) == 3:
            s = dict(b1_cand_map[eid])
            s["gemma_score"] = 3
            s["phi_score_base"] = 0
            s["phi_score_lora"] = p["phi_score_lora"]
            b1_surv.append(s)
    be.write_jsonl(BATCH1_PHI_UNKNOWN, b1_surv)

    obs_surv = be.load_jsonl(OBS_PHI_UNKNOWN)
    print(f"[qwen+lora] Batch 1 phi_unknown (Gemma 3/3): {len(b1_surv)} | Batch 2 phi_unknown: {len(obs_surv)}", flush=True)

    # 1) Qwen on obs_surv (batch 1 already has qwen_scores.jsonl!)
    with be.GpuLock(be.LOCK_DIR):
        q_model, q_tok = mlx_load(be.SENDER_ID)
        q_scores: dict[str, dict[str, Any]] = {}
        for ent in obs_surv:
            sc = 0
            q_recs = []
            for qi, qobj in enumerate(ent["questions"]):
                prompt = be.format_chat(q_tok, qobj["q"], system_msg=be.SHORT_ANSWER_SYSTEM)
                raw = be.greedy_generate(q_model, q_tok, prompt, max_tokens=32)
                ans = be.clean_model_answer(raw)
                ok = be.alias_match(ans, qobj["answer"], qobj.get("aliases", []))
                sc += int(ok)
                q_recs.append({"q_idx": qi, "q": qobj["q"], "gold": qobj["answer"], "raw_answer": raw, "clean_answer": ans, "correct": ok})
            q_scores[ent["id"]] = {"qwen_score": sc, "questions": q_recs}
        del q_model
        be.clear_mlx()

    # 2) Phi WITH reading LoRA on obs_surv
    with be.GpuLock(be.LOCK_DIR):
        p_model, p_tok = mlx_load(be.RECEIVER_ID)
        cfg = json.loads((be.BRIDGE_CKPT / "config.json").read_text())
        p_model.freeze()
        linear_to_lora_layers(
            p_model,
            num_layers=min(int(cfg["receiver_lora_layers"]), len(p_model.layers)),
            config={
                "rank": cfg["receiver_lora_rank"],
                "scale": cfg["receiver_lora_scale"],
                "dropout": 0.0,
                "keys": ["self_attn.qkv_proj", "self_attn.o_proj", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
            },
        )
        all_w = mx.load(str(be.BRIDGE_CKPT / "adapter.safetensors"))
        recv_items = [(k[len("receiver.") :], v) for k, v in all_w.items() if k.startswith("receiver.")]
        p_model.update(tree_unflatten(recv_items))
        mx.eval(p_model.parameters())

        p_lora_scores: dict[str, dict[str, Any]] = {}
        for ent in obs_surv:
            sc = 0
            q_recs = []
            for qi, qobj in enumerate(ent["questions"]):
                prompt = be.format_chat(p_tok, qobj["q"], system_msg=be.SHORT_ANSWER_SYSTEM)
                raw = be.greedy_generate(p_model, p_tok, prompt, max_tokens=32)
                ans = be.clean_model_answer(raw)
                ok = be.alias_match(ans, qobj["answer"], qobj.get("aliases", []))
                sc += int(ok)
                q_recs.append({"q_idx": qi, "q": qobj["q"], "gold": qobj["answer"], "raw_answer": raw, "clean_answer": ans, "correct": ok})
            p_lora_scores[ent["id"]] = {"phi_score_lora": sc, "questions": q_recs}
        del p_model
        be.clear_mlx()

    merged: list[dict[str, Any]] = []
    for ent in obs_surv:
        eid = ent["id"]
        row = dict(ent)
        row["qwen_score"] = q_scores[eid]["qwen_score"]
        row["qwen_questions"] = q_scores[eid]["questions"]
        row["phi_score_lora"] = p_lora_scores[eid]["phi_score_lora"]
        row["phi_lora_questions"] = p_lora_scores[eid]["questions"]
        merged.append(row)
    be.write_jsonl(OBS_QWEN_PHI_LORA, merged)

    b1_q_map = {r["id"]: r["qwen_score"] for r in be.load_jsonl(be.QWEN_RAW_PATH)}
    total_phi_unknown = len(b1_surv) + len(merged)
    all_types = Counter(r["type"] for r in b1_surv + merged)
    all_qwen = Counter([b1_q_map.get(r["id"], -1) for r in b1_surv] + [r["qwen_score"] for r in merged])
    print(f"[summary] TOTAL phi_unknown = {total_phi_unknown} (batch1={len(b1_surv)}, batch2={len(merged)})")
    print(f"[summary] By type: {dict(sorted(all_types.items()))}")
    print(f"[summary] Qwen score dist on phi_unknown: {dict(sorted(all_qwen.items()))}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", choices=["phi", "gemma", "qwen_lora", "all"], default="all")
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    if args.step in ("phi", "all"):
        run_phi_first(limit=args.limit)
    if args.limit is not None:
        return
    if args.step in ("gemma", "all"):
        run_gemma_on_phi0()
    if args.step in ("qwen_lora", "all"):
        run_qwen_and_phi_lora()


if __name__ == "__main__":
    main()
