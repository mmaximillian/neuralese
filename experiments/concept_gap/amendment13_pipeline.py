#!/usr/bin/env python3
"""Amendment 13-15 pipeline:
1. Score Phi base (LoRA off) on Batch 4 (200 real candidates).
2. Gather ALL phi_base == 0 entities across Batches 1-4 (deduped by base name).
3. Gather up to 110 candidate `both` entities from Batch 1 (obscure/medium first, balanced types).
4. Run Phi base identity check ("In one sentence, what is <name>?") on both pools.
5. Run Gemma 26B to:
   - Blind re-check every Phi miss on phi_base == 0 (near-misses count as right; must stay 0/3).
   - Judge Phi's identity answer against gold facts (phi_unknown must FAIL; both must PASS).
   - Verify Gemma fact guard on b4 phi_0/3 items (reuse b1/b2/b3 logs): >= 2/3 AND 0 contradictions.
6. Run Qwen + Phi LoRA on any kept phi_unknown missing those scores.
7. Build balanced groups (phi_unknown, up to 80 `both`, 40 `invented`) and 50/50 dev/test split (seed 0).
"""
from __future__ import annotations

import json
import random
import re
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
RAW_DIR = HERE / "raw"
sys.path.insert(0, str(HERE))

import build_entities as be

B4_CANDIDATES = RAW_DIR / "b4_candidates.jsonl"
B4_PHI_BASE = RAW_DIR / "b4_phi_base.jsonl"
INVENTED_40 = RAW_DIR / "invented_40.jsonl"
IDENTITY_OUT = RAW_DIR / "phi_identity_checks.jsonl"
AUDIT_OUT = RAW_DIR / "gemma_amend13_audit.jsonl"
ENTITIES_A13 = RAW_DIR / "entities_amend13.jsonl"


def base_key(name: str) -> str:
    s = re.sub(r"\s*\([^)]*\)\s*", " ", name)
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^a-z0-9\s]", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def load_all_candidates_and_phi() -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    cands: dict[str, dict[str, Any]] = {}
    for p in [be.CANDIDATES_PATH, RAW_DIR / "obs_candidates.jsonl", RAW_DIR / "b3_candidates.jsonl", B4_CANDIDATES]:
        if p.exists():
            for r in be.load_jsonl(p):
                if not r.get("is_invented"):
                    cands[r["id"]] = r

    phi_base: dict[str, dict[str, Any]] = {}
    if be.PHI_RAW_PATH.exists():
        for r in be.load_jsonl(be.PHI_RAW_PATH):
            phi_base[r["id"]] = {
                "phi_score_base": r["phi_score_base"],
                "phi_score_lora": r.get("phi_score_lora"),
                "questions": r.get("phi_questions_base", []),
            }
    for p in [RAW_DIR / "obs_phi_base.jsonl", RAW_DIR / "b3_phi_base.jsonl", B4_PHI_BASE]:
        if p.exists():
            for r in be.load_jsonl(p):
                phi_base[r["id"]] = {
                    "phi_score_base": r["phi_score_base"],
                    "phi_score_lora": None,
                    "questions": r.get("questions", []),
                }
    return cands, phi_base


def load_existing_gemma() -> dict[str, dict[str, Any]]:
    """Map entity id -> {'score': int, 'contradicts': int, 'q_recs': list}."""
    out: dict[str, dict[str, Any]] = {}
    # Batch 1
    b1_grp: dict[str, list[dict[str, Any]]] = defaultdict(list)
    if be.GEMMA_RAW_PATH.exists():
        for r in be.load_jsonl(be.GEMMA_RAW_PATH):
            b1_grp[r["id"]].append(r)
    for eid, qs in b1_grp.items():
        sc = sum(1 for x in qs if x.get("alias_match") or x.get("verdict") == "MATCH")
        ct = sum(1 for x in qs if x.get("verdict") == "CONTRADICT")
        out[eid] = {"score": sc, "contradicts": ct, "q_recs": qs}

    # Batches 2 & 3
    for p in [RAW_DIR / "obs_gemma_on_phi0.jsonl", RAW_DIR / "b3_gemma_on_phi0.jsonl"]:
        if p.exists():
            for r in be.load_jsonl(p):
                qs = r.get("questions", [])
                sc = r.get("gemma_score", 0)
                ct = sum(1 for x in qs if x.get("verdict") == "JUDGE_WRONG")
                out[r["id"]] = {"score": sc, "contradicts": ct, "q_recs": qs}
    return out


def load_existing_qwen_and_lora() -> tuple[dict[str, int], dict[str, int]]:
    qwen_map: dict[str, int] = {}
    lora_map: dict[str, int] = {}
    if be.QWEN_RAW_PATH.exists():
        for r in be.load_jsonl(be.QWEN_RAW_PATH):
            qwen_map[r["id"]] = r["qwen_score"]
    if be.PHI_RAW_PATH.exists():
        for r in be.load_jsonl(be.PHI_RAW_PATH):
            lora_map[r["id"]] = r["phi_score_lora"]
    for p in [RAW_DIR / "obs_qwen_phi_lora.jsonl", RAW_DIR / "b3_qwen_phi_lora.jsonl"]:
        if p.exists():
            for r in be.load_jsonl(p):
                qwen_map[r["id"]] = r["qwen_score"]
                lora_map[r["id"]] = r["phi_score_lora"]
    return qwen_map, lora_map


def score_b4_phi() -> None:
    from mlx_lm import load as mlx_load

    if B4_PHI_BASE.exists():
        print(f"[b4-phi] Already exists: {B4_PHI_BASE}, skipping.", flush=True)
        return
    cands = be.load_jsonl(B4_CANDIDATES)
    print(f"[b4-phi] Scoring Phi base on {len(cands)} batch 4 candidates...", flush=True)
    rows: list[dict[str, Any]] = []
    dist: Counter[int] = Counter()
    with be.GpuLock(be.LOCK_DIR):
        t0 = time.time()
        model, tok = mlx_load(be.RECEIVER_ID)
        for idx, ent in enumerate(cands, 1):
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
            rows.append({"id": ent["id"], "name": ent["name"], "type": ent["type"], "phi_score_base": sc, "questions": q_recs})
            if idx % 25 == 0 or idx == len(cands):
                print(f"[b4-phi] {idx}/{len(cands)} | dist={dict(sorted(dist.items()))} | {time.time()-t0:.1f}s", flush=True)
        del model
        be.clear_mlx()
    be.write_jsonl(B4_PHI_BASE, rows)
    print(f"[b4-phi] Done! phi0={dist[0]}", flush=True)


def run_identity_and_audit() -> None:
    import mlx.core as mx
    from mlx.utils import tree_unflatten
    from mlx_lm import load as mlx_load
    from mlx_lm.tuner.utils import linear_to_lora_layers

    cands, phi_base = load_all_candidates_and_phi()
    gemma_prev = load_existing_gemma()
    qwen_map, lora_map = load_existing_qwen_and_lora()

    # Dedupe phi_base == 0 pool by base_key
    seen_keys: set[str] = set()
    phi0_ids: list[str] = []
    for eid, pr in phi_base.items():
        if pr["phi_score_base"] == 0 and eid in cands:
            bk = base_key(cands[eid]["name"])
            if bk not in seen_keys:
                seen_keys.add(bk)
                phi0_ids.append(eid)

    # Candidate `both` pool from batch 1 (obscure/medium first, balanced across types)
    tier_rank = {"obscure": 0, "very_obscure": 0, "medium": 1, "famous": 2}
    both_by_type: dict[str, list[str]] = defaultdict(list)
    for eid, c in cands.items():
        if not eid.startswith(("people_", "places_", "films_", "books_", "companies_", "species_", "events_")):
            continue
        if qwen_map.get(eid, 0) >= 2 and phi_base.get(eid, {}).get("phi_score_base", 0) >= 2:
            if gemma_prev.get(eid, {}).get("contradicts", 0) == 0 and gemma_prev.get(eid, {}).get("score", 0) >= 2:
                both_by_type[c["type"]].append(eid)
    rng = random.Random(0)
    both_cand_ids: list[str] = []
    for t in sorted(both_by_type.keys()):
        items = both_by_type[t]
        rng.shuffle(items)
        items.sort(key=lambda eid: tier_rank.get(cands[eid].get("tier", "medium"), 1))
        # Take up to 20 per type (up to 140 candidates -> easily yields 80 passing identity!)
        both_cand_ids.extend(items[:20])

    all_id_targets = phi0_ids + both_cand_ids
    print(f"[a13] Identity check pool: phi0={len(phi0_ids)} | both_cand={len(both_cand_ids)} | total={len(all_id_targets)}", flush=True)

    # 1) Run Phi base identity check
    id_answers: dict[str, str] = {}
    id_rows: list[dict[str, Any]] = []
    with be.GpuLock(be.LOCK_DIR):
        t0 = time.time()
        pm, pt = mlx_load(be.RECEIVER_ID)
        for idx, eid in enumerate(all_id_targets, 1):
            ent = cands[eid]
            u = f"In one sentence, what is {ent['name']}?"
            prompt = be.format_chat(pt, u)
            raw = be.greedy_generate(pm, pt, prompt, max_tokens=64)
            ans = be.strip_thinking(raw).strip()
            ans = " ".join(ans.splitlines()).strip()
            id_answers[eid] = ans
            id_rows.append({"id": eid, "name": ent["name"], "type": ent["type"], "pool": "phi0" if eid in set(phi0_ids) else "both_cand", "prompt": prompt, "identity_answer": ans})
            if idx % 30 == 0 or idx == len(all_id_targets):
                print(f"[a13-phi-id] {idx}/{len(all_id_targets)} | {time.time()-t0:.1f}s", flush=True)
        del pm
        be.clear_mlx()
    be.write_jsonl(IDENTITY_OUT, id_rows)

    # 2) Run Gemma 26B audit:
    #    - For phi0_ids: blind re-check every Phi miss + identity judge + Gemma fact guard (>=2/3, 0 contradicts)
    #    - For both_cand_ids: identity judge only (facts already checked in batch 1)
    audit_rows: list[dict[str, Any]] = []
    kept_phi_unknown: list[dict[str, Any]] = []
    kept_both_pool: list[dict[str, Any]] = []

    with be.GpuLock(be.LOCK_DIR):
        t0 = time.time()
        gm, gt = mlx_load(be.GEMMA_PATH)
        print(f"[a13-gemma] Loaded Gemma in {time.time()-t0:.1f}s", flush=True)

        def judge_identity(ent: dict[str, Any], phi_id_ans: str) -> tuple[bool, str]:
            facts = "; ".join(f"{q['q']} -> {q['answer']}" for q in ent["questions"])
            ju = (
                f"Entity: {ent['name']} ({ent['type']})\n"
                f"Known facts: {facts}\n"
                f"Model's one-sentence answer to 'What is {ent['name']}?': {phi_id_ans}\n\n"
                "Does the model genuinely know what this entity is? "
                "Mark PASS if it correctly identifies the entity (right domain/category/origin/creator, even if brief or slightly imprecise). "
                "Mark FAIL if it is wrong, confuses it with something else, refuses/says unknown, is purely generic, or only restates the name.\n"
                "Reply with ONLY one word: PASS or FAIL."
            )
            jp = be.format_chat(gt, ju)
            raw = be.greedy_generate(gm, gt, jp, max_tokens=16)
            jclean = be.clean_model_answer(raw).upper()
            return ("PASS" in jclean and "FAIL" not in jclean), raw

        def recheck_phi_miss(qobj: dict[str, Any], phi_ans: str) -> tuple[bool, str]:
            an = be.normalize_text(phi_ans)
            if not an or an in {"unknown", "i don t know", "dont know"}:
                return False, "UNKNOWN"
            ju = (
                f"Question: {qobj['q']}\n"
                f"Gold answer: {qobj['answer']} (aliases: {', '.join(qobj.get('aliases', [])) or 'none'})\n"
                f"Candidate answer: {phi_ans}\n\n"
                "Could this candidate answer be graded RIGHT (equivalent, slightly broader scientific term like 'Bovidae' for buffalo, or alternate spelling)? "
                "Reply with ONLY one word: RIGHT or WRONG."
            )
            jp = be.format_chat(gt, ju)
            raw = be.greedy_generate(gm, gt, jp, max_tokens=16)
            jclean = be.clean_model_answer(raw).upper()
            return ("RIGHT" in jclean and "WRONG" not in jclean), raw

        def run_gemma_fact_check(ent: dict[str, Any]) -> tuple[int, int, list[dict[str, Any]]]:
            sc = 0
            ct = 0
            recs = []
            for qi, qobj in enumerate(ent["questions"]):
                p = be.format_chat(gt, qobj["q"], system_msg=be.SHORT_ANSWER_SYSTEM)
                raw = be.greedy_generate(gm, gt, p, max_tokens=48)
                ans = be.clean_model_answer(raw)
                ok = be.alias_match(ans, qobj["answer"], qobj.get("aliases", []))
                verdict = "MATCH" if ok else "NO_ALIAS"
                jraw = ""
                if not ok:
                    an = be.normalize_text(ans)
                    if not an or an in {"unknown", "i don t know", "dont know"}:
                        verdict = "UNKNOWN"
                    else:
                        ju = (
                            f"Question: {qobj['q']}\n"
                            f"Gold answer: {qobj['answer']} (aliases: {', '.join(qobj.get('aliases', [])) or 'none'})\n"
                            f"Model answer: {ans}\n\n"
                            "Does the model answer FACTUALLY CONTRADICT the gold answer? "
                            "Reply with ONLY one word: MATCH, CONTRADICT, or UNSURE."
                        )
                        jraw = be.greedy_generate(gm, gt, be.format_chat(gt, ju), max_tokens=16)
                        jc = be.clean_model_answer(jraw).upper()
                        if "CONTRADICT" in jc:
                            verdict = "CONTRADICT"
                            ct += 1
                        elif "MATCH" in jc:
                            verdict = "MATCH"
                            ok = True
                        else:
                            verdict = "UNSURE"
                sc += int(ok)
                recs.append({"q_idx": qi, "q": qobj["q"], "gold": qobj["answer"], "gemma_answer": ans, "verdict": verdict, "judge_raw": jraw})
            return sc, ct, recs

        # Audit phi0_ids
        for idx, eid in enumerate(phi0_ids, 1):
            ent = cands[eid]
            pr = phi_base[eid]
            # a) Blind recheck every Phi miss
            recheck_right = 0
            recheck_log = []
            for qi, qobj in enumerate(ent["questions"]):
                p_ans = pr["questions"][qi]["clean_answer"] if qi < len(pr["questions"]) else ""
                is_right, jraw = recheck_phi_miss(qobj, p_ans)
                recheck_right += int(is_right)
                recheck_log.append({"q_idx": qi, "phi_answer": p_ans, "graded_right": is_right, "judge_raw": jraw})

            # b) Identity check
            id_pass, id_raw = judge_identity(ent, id_answers[eid])

            # d) Gemma fact guard: >= 2/3 AND 0 contradictions
            if eid in gemma_prev:
                g_sc = gemma_prev[eid]["score"]
                g_ct = gemma_prev[eid]["contradicts"]
                g_recs = gemma_prev[eid]["q_recs"]
            else:
                g_sc, g_ct, g_recs = run_gemma_fact_check(ent)

            keep = (recheck_right == 0) and (not id_pass) and (g_sc >= 2) and (g_ct == 0)
            rec = {
                "id": eid,
                "name": ent["name"],
                "type": ent["type"],
                "pool": "phi0",
                "phi_recheck_right": recheck_right,
                "phi_recheck_log": recheck_log,
                "phi_identity_answer": id_answers[eid],
                "phi_identity_pass": id_pass,
                "phi_identity_judge_raw": id_raw,
                "gemma_score": g_sc,
                "gemma_contradicts": g_ct,
                "keep_phi_unknown": keep,
            }
            audit_rows.append(rec)
            if keep:
                row = dict(ent)
                row["phi_score_base"] = 0
                row["phi_recheck_right"] = 0
                row["phi_identity_answer"] = id_answers[eid]
                row["phi_identity_pass"] = False
                row["gemma_score"] = g_sc
                row["gemma_contradicts"] = 0
                kept_phi_unknown.append(row)
            if idx % 15 == 0 or idx == len(phi0_ids):
                print(f"[a13-gemma-phi0] {idx}/{len(phi0_ids)} | kept_phi_unknown={len(kept_phi_unknown)} | {time.time()-t0:.1f}s", flush=True)

        # Audit both_cand_ids
        for idx, eid in enumerate(both_cand_ids, 1):
            ent = cands[eid]
            id_pass, id_raw = judge_identity(ent, id_answers[eid])
            rec = {
                "id": eid,
                "name": ent["name"],
                "type": ent["type"],
                "pool": "both_cand",
                "phi_identity_answer": id_answers[eid],
                "phi_identity_pass": id_pass,
                "phi_identity_judge_raw": id_raw,
                "keep_both": id_pass,
            }
            audit_rows.append(rec)
            if id_pass:
                row = dict(ent)
                row["phi_score_base"] = phi_base[eid]["phi_score_base"]
                row["phi_score_lora"] = lora_map.get(eid)
                row["qwen_score"] = qwen_map.get(eid)
                row["phi_identity_answer"] = id_answers[eid]
                row["phi_identity_pass"] = True
                row["gemma_score"] = gemma_prev[eid]["score"]
                row["gemma_contradicts"] = 0
                kept_both_pool.append(row)
            if idx % 30 == 0 or idx == len(both_cand_ids):
                print(f"[a13-gemma-both] {idx}/{len(both_cand_ids)} | kept_both_pool={len(kept_both_pool)} | {time.time()-t0:.1f}s", flush=True)

        del gm
        be.clear_mlx()
    be.write_jsonl(AUDIT_OUT, audit_rows)

    # 3) Backfill Qwen & Phi LoRA scores for any kept_phi_unknown missing them
    need_qwen = [r for r in kept_phi_unknown if r["id"] not in qwen_map]
    if need_qwen:
        with be.GpuLock(be.LOCK_DIR):
            qm, qt = mlx_load(be.SENDER_ID)
            for ent in need_qwen:
                sc = 0
                for qobj in ent["questions"]:
                    raw = be.greedy_generate(qm, qt, be.format_chat(qt, qobj["q"], system_msg=be.SHORT_ANSWER_SYSTEM), max_tokens=32)
                    sc += int(be.alias_match(be.clean_model_answer(raw), qobj["answer"], qobj.get("aliases", [])))
                qwen_map[ent["id"]] = sc
            del qm
            be.clear_mlx()

    need_lora = [r for r in kept_phi_unknown if r["id"] not in lora_map]
    if need_lora:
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
            for ent in need_lora:
                sc = 0
                for qobj in ent["questions"]:
                    raw = be.greedy_generate(pm, pt, be.format_chat(pt, qobj["q"], system_msg=be.SHORT_ANSWER_SYSTEM), max_tokens=32)
                    sc += int(be.alias_match(be.clean_model_answer(raw), qobj["answer"], qobj.get("aliases", [])))
                lora_map[ent["id"]] = sc
            del pm
            be.clear_mlx()

    for r in kept_phi_unknown:
        r["group"] = "phi_unknown"
        r["qwen_score"] = qwen_map.get(r["id"])
        r["phi_score_lora"] = lora_map.get(r["id"])

    # 4) Choose up to 80 `both`, obscure-first, balancing types with phi_unknown
    pu_types = Counter(r["type"] for r in kept_phi_unknown)
    total_pu = max(1, len(kept_phi_unknown))
    both_grouped: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in kept_both_pool:
        both_grouped[r["type"]].append(r)
    for t in both_grouped:
        both_grouped[t].sort(key=lambda r: (tier_rank.get(r.get("tier", "medium"), 1), r["id"]))

    chosen_both: list[dict[str, Any]] = []
    # Proportional quotas summing to <= 80, favoring types present in phi_unknown
    target_n = min(80, len(kept_both_pool))
    # First match phi_unknown proportions, then fill remainder round-robin from available types
    quotas: dict[str, int] = {}
    for t in sorted(both_grouped.keys()):
        if pu_types[t] > 0:
            quotas[t] = max(1, round(target_n * pu_types[t] / total_pu))
        else:
            quotas[t] = 0
    for t, q in quotas.items():
        take = both_grouped[t][:q]
        chosen_both.extend(take)
        both_grouped[t] = both_grouped[t][len(take):]
    while len(chosen_both) < target_n:
        added = False
        for t in sorted(both_grouped.keys()):
            if len(chosen_both) >= target_n:
                break
            if both_grouped[t]:
                chosen_both.append(both_grouped[t].pop(0))
                added = True
        if not added:
            break
    chosen_both = chosen_both[:80]
    for r in chosen_both:
        r["group"] = "both"

    # 5) 40 invented entities
    invented = []
    for r in be.load_jsonl(INVENTED_40):
        row = dict(r)
        row["group"] = "invented"
        row["qwen_score"] = None
        row["phi_score_base"] = None
        row["phi_score_lora"] = None
        invented.append(row)

    all_rows = kept_phi_unknown + chosen_both + invented

    # 6) Balanced 50/50 dev/test split by (group, type), seed 0
    rng2 = random.Random(0)
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in all_rows:
        buckets[(row["group"], row["type"])].append(row)
    flip: dict[str, int] = defaultdict(int)
    for key in sorted(buckets.keys()):
        grp, _ = key
        items = buckets[key]
        rng2.shuffle(items)
        half = len(items) // 2
        if len(items) % 2 == 1:
            n_dev = half + (1 if flip[grp] % 2 == 0 else 0)
            flip[grp] += 1
        else:
            n_dev = half
        for i, item in enumerate(items):
            item["split"] = "dev" if i < n_dev else "test"

    order = {"phi_unknown": 0, "both": 1, "invented": 2}
    all_rows.sort(key=lambda r: (order[r["group"]], r["type"], r["id"]))
    be.write_jsonl(ENTITIES_A13, all_rows)

    print("\n=== AMENDMENT 13-15 SUMMARY ===")
    print("Group counts:", dict(Counter(r["group"] for r in all_rows)))
    print("Group x split:", dict(sorted(Counter((r["group"], r["split"]) for r in all_rows).items())))
    print("phi_unknown by type:", dict(sorted(Counter(r["type"] for r in kept_phi_unknown).items())))
    print("both by type:", dict(sorted(Counter(r["type"] for r in chosen_both).items())))
    print("invented by type:", dict(sorted(Counter(r["type"] for r in invented).items())))
    print("qwen_score dist on phi_unknown:", dict(sorted(Counter(r["qwen_score"] for r in kept_phi_unknown).items())))
    print(f"Saved {len(all_rows)} rows to {ENTITIES_A13}")


def main() -> None:
    score_b4_phi()
    run_identity_and_audit()


if __name__ == "__main__":
    main()
