#!/usr/bin/env python3
"""Run Amendment 12 Phi-first pipeline on batch 3 (70 species, 40 books, 40 films)."""
from __future__ import annotations

import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
RAW_DIR = HERE / "raw"
sys.path.insert(0, str(HERE))

import build_entities as be

B3_CANDIDATES = RAW_DIR / "b3_candidates.jsonl"
B3_PHI_BASE = RAW_DIR / "b3_phi_base.jsonl"
B3_GEMMA = RAW_DIR / "b3_gemma_on_phi0.jsonl"
B3_PHI_UNKNOWN = RAW_DIR / "b3_phi_unknown.jsonl"
B3_QWEN_PHI_LORA = RAW_DIR / "b3_qwen_phi_lora.jsonl"


def main() -> None:
    import mlx.core as mx
    from mlx.utils import tree_unflatten
    from mlx_lm import load as mlx_load
    from mlx_lm.tuner.utils import linear_to_lora_layers

    candidates = be.load_jsonl(B3_CANDIDATES)
    cand_map = {r["id"]: r for r in candidates}

    # 1) Phi base FIRST
    print(f"[b3-phi] Scoring Phi base on {len(candidates)} batch 3 candidates...", flush=True)
    phi_rows: list[dict[str, Any]] = []
    dist: Counter[int] = Counter()
    with be.GpuLock(be.LOCK_DIR):
        t0 = time.time()
        model, tok = mlx_load(be.RECEIVER_ID)
        for idx, ent in enumerate(candidates, 1):
            sc = 0
            q_recs = []
            for qi, qobj in enumerate(ent["questions"]):
                prompt = be.format_chat(tok, qobj["q"], system_msg=be.SHORT_ANSWER_SYSTEM)
                raw = be.greedy_generate(model, tok, prompt, max_tokens=32)
                ans = be.clean_model_answer(raw)
                ok = be.alias_match(ans, qobj["answer"], qobj.get("aliases", []))
                sc += int(ok)
                q_recs.append({"q_idx": qi, "q": qobj["q"], "gold": qobj["answer"], "raw_answer": raw, "clean_answer": ans, "correct": ok})
            dist[sc] += 1
            phi_rows.append({"id": ent["id"], "name": ent["name"], "type": ent["type"], "phi_score_base": sc, "questions": q_recs})
            if idx % 25 == 0 or idx == len(candidates):
                print(f"[b3-phi] {idx}/{len(candidates)} | dist={dict(sorted(dist.items()))} | {time.time()-t0:.1f}s", flush=True)
        del model
        be.clear_mlx()
    be.write_jsonl(B3_PHI_BASE, phi_rows)

    phi0_ids = [r["id"] for r in phi_rows if r["phi_score_base"] == 0]
    targets = [cand_map[eid] for eid in phi0_ids]
    print(f"[b3-gemma] Checking {len(targets)} Phi 0/3 items with Gemma 26B...", flush=True)

    g_rows: list[dict[str, Any]] = []
    surv: list[dict[str, Any]] = []
    with be.GpuLock(be.LOCK_DIR):
        t0 = time.time()
        model, tok = mlx_load(be.GEMMA_PATH)
        for idx, ent in enumerate(targets, 1):
            g_sc = 0
            q_recs = []
            for qi, qobj in enumerate(ent["questions"]):
                prompt = be.format_chat(tok, qobj["q"], system_msg=be.SHORT_ANSWER_SYSTEM)
                raw = be.greedy_generate(model, tok, prompt, max_tokens=48)
                ans = be.clean_model_answer(raw)
                ok = be.alias_match(ans, qobj["answer"], qobj.get("aliases", []))
                verdict = "MATCH" if ok else "NO_ALIAS"
                judge_raw = ""
                if not ok:
                    an = be.normalize_text(ans)
                    if an and an not in {"unknown", "i don t know", "dont know"}:
                        jp = be.format_chat(
                            tok,
                            f"Question: {qobj['q']}\nGold answer: {qobj['answer']} "
                            f"(aliases: {', '.join(qobj.get('aliases', [])) or 'none'})\n"
                            f"Model answer: {ans}\n\n"
                            "Is the model answer equivalent/correct? Reply with ONLY one word: CORRECT or WRONG."
                        )
                        judge_raw = be.greedy_generate(model, tok, jp, max_tokens=16)
                        if "CORRECT" in be.clean_model_answer(judge_raw).upper():
                            ok = True
                            verdict = "JUDGE_CORRECT"
                        else:
                            verdict = "JUDGE_WRONG"
                    else:
                        verdict = "UNKNOWN"
                g_sc += int(ok)
                q_recs.append({"q_idx": qi, "q": qobj["q"], "gold": qobj["answer"], "raw_answer": raw, "clean_answer": ans, "correct": ok, "verdict": verdict, "judge_raw": judge_raw})
            g_rows.append({"id": ent["id"], "name": ent["name"], "type": ent["type"], "gemma_score": g_sc, "questions": q_recs})
            if g_sc == 3:
                s = dict(ent)
                s["gemma_score"] = 3
                s["phi_score_base"] = 0
                surv.append(s)
            if idx % 10 == 0 or idx == len(targets):
                print(f"[b3-gemma] {idx}/{len(targets)} | gemma_3of3={len(surv)} | {time.time()-t0:.1f}s", flush=True)
        del model
        be.clear_mlx()
    be.write_jsonl(B3_GEMMA, g_rows)
    be.write_jsonl(B3_PHI_UNKNOWN, surv)

    # 3) Qwen + Phi LoRA on b3 survivors
    q_scores: dict[str, dict[str, Any]] = {}
    if surv:
        with be.GpuLock(be.LOCK_DIR):
            qm, qt = mlx_load(be.SENDER_ID)
            for ent in surv:
                sc = 0
                q_recs = []
                for qi, qobj in enumerate(ent["questions"]):
                    p = be.format_chat(qt, qobj["q"], system_msg=be.SHORT_ANSWER_SYSTEM)
                    raw = be.greedy_generate(qm, qt, p, max_tokens=32)
                    ans = be.clean_model_answer(raw)
                    ok = be.alias_match(ans, qobj["answer"], qobj.get("aliases", []))
                    sc += int(ok)
                    q_recs.append({"q_idx": qi, "q": qobj["q"], "gold": qobj["answer"], "raw_answer": raw, "clean_answer": ans, "correct": ok})
                q_scores[ent["id"]] = {"qwen_score": sc, "questions": q_recs}
            del qm
            be.clear_mlx()

        p_lora: dict[str, dict[str, Any]] = {}
        with be.GpuLock(be.LOCK_DIR):
            pm, pt = mlx_load(be.RECEIVER_ID)
            cfg = json.loads((be.BRIDGE_CKPT / "config.json").read_text())
            pm.freeze()
            linear_to_lora_layers(
                pm,
                num_layers=min(int(cfg["receiver_lora_layers"]), len(pm.layers)),
                config={
                    "rank": cfg["receiver_lora_rank"],
                    "scale": cfg["receiver_lora_scale"],
                    "dropout": 0.0,
                    "keys": ["self_attn.qkv_proj", "self_attn.o_proj", "self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"],
                },
            )
            all_w = mx.load(str(be.BRIDGE_CKPT / "adapter.safetensors"))
            pm.update(tree_unflatten([(k[len("receiver."):], v) for k, v in all_w.items() if k.startswith("receiver.")]))
            mx.eval(pm.parameters())
            for ent in surv:
                sc = 0
                q_recs = []
                for qi, qobj in enumerate(ent["questions"]):
                    p = be.format_chat(pt, qobj["q"], system_msg=be.SHORT_ANSWER_SYSTEM)
                    raw = be.greedy_generate(pm, pt, p, max_tokens=32)
                    ans = be.clean_model_answer(raw)
                    ok = be.alias_match(ans, qobj["answer"], qobj.get("aliases", []))
                    sc += int(ok)
                    q_recs.append({"q_idx": qi, "q": qobj["q"], "gold": qobj["answer"], "raw_answer": raw, "clean_answer": ans, "correct": ok})
                p_lora[ent["id"]] = {"phi_score_lora": sc, "questions": q_recs}
            del pm
            be.clear_mlx()

        merged = []
        for ent in surv:
            row = dict(ent)
            row["qwen_score"] = q_scores[ent["id"]]["qwen_score"]
            row["qwen_questions"] = q_scores[ent["id"]]["questions"]
            row["phi_score_lora"] = p_lora[ent["id"]]["phi_score_lora"]
            row["phi_lora_questions"] = p_lora[ent["id"]]["questions"]
            merged.append(row)
        be.write_jsonl(B3_QWEN_PHI_LORA, merged)

    b1 = be.load_jsonl(RAW_DIR / "b1_phi_unknown.jsonl")
    b2 = be.load_jsonl(RAW_DIR / "obs_qwen_phi_lora.jsonl")
    b3 = be.load_jsonl(B3_QWEN_PHI_LORA)
    total = len(b1) + len(b2) + len(b3)
    print(f"[b3-summary] b3 phi0={len(targets)} -> gemma_3of3={len(surv)}")
    print(f"[b3-summary] GRAND TOTAL phi_unknown = {total} (b1={len(b1)}, b2={len(b2)}, b3={len(b3)})")
    print(f"[b3-summary] By type: {dict(sorted(Counter(r['type'] for r in b1 + b2 + b3).items()))}")


if __name__ == "__main__":
    main()
