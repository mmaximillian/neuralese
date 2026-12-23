#!/usr/bin/env python3
"""Reproducible builder for experiments/concept_gap/entities.jsonl (steps 2-3).

Steps:
  gemma  - Closed-book Gemma 4 26B fact check on all real candidate questions.
           Drops any question where Gemma contradicts the gold answer.
           An entity must keep all 3 surviving questions.
  qwen   - Closed-book greedy short-answer eval for Qwen3-4B-Instruct-2507.
  phi    - Closed-book greedy short-answer eval for Phi-4-mini-instruct
           WITHOUT reading LoRA (group-defining) and WITH reading LoRA (recorded).
  split  - Assign groups (both / qwen_only / invented), drop intermediate scores,
           and create a balanced 50/50 dev/test split by (group, type), seed 0.
  all    - Run gemma, qwen, phi, split sequentially (each model unloaded before next).

Usage:
  .venv/bin/python experiments/concept_gap/build_entities.py --step all
  .venv/bin/python experiments/concept_gap/build_entities.py --step gemma --limit 5
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import random
import re
import string
import sys
import time
import unicodedata
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
RAW_DIR = HERE / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

CANDIDATES_PATH = HERE / "candidates.jsonl"
GEMMA_PATH = (
    "/Users/guyma/.ollama/models/manifests/hf.co/"
    "HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive/"
    "lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit"
)
SENDER_ID = "Qwen/Qwen3-4B-Instruct-2507"
RECEIVER_ID = "microsoft/Phi-4-mini-instruct"
BRIDGE_CKPT = ROOT / "checkpoints" / "phase2b_full" / "best"
LOCK_DIR = HERE / ".gpu.lock"

GEMMA_RAW_PATH = RAW_DIR / "gemma_check.jsonl"
GEMMA_DROPS_PATH = RAW_DIR / "gemma_drops.jsonl"
GEMMA_SURVIVORS_PATH = RAW_DIR / "gemma_survivors.jsonl"
QWEN_RAW_PATH = RAW_DIR / "qwen_scores.jsonl"
PHI_RAW_PATH = RAW_DIR / "phi_scores.jsonl"
ENTITIES_PRE_STEP4_PATH = RAW_DIR / "entities_step3.jsonl"
ENTITIES_PATH = HERE / "entities.jsonl"

SHORT_ANSWER_SYSTEM = (
    "Answer the question with only the short factual answer (a name, place, year, "
    "or brief phrase). Do not explain. If you do not know, reply 'Unknown'."
)


class GpuLock:
    """Simple directory-based GPU lock matching SPEC.md."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.acquired = False

    def __enter__(self) -> "GpuLock":
        try:
            self.path.mkdir(exist_ok=False)
            self.acquired = True
        except FileExistsError:
            raise RuntimeError(
                f"GPU lock already exists at {self.path}. Wait for the other heavy model "
                "process to finish before running."
            )
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.acquired:
            try:
                self.path.rmdir()
            except OSError:
                pass


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def normalize_text(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    s = "".join(ch for ch in s if not unicodedata.combining(ch))
    s = s.lower().strip()
    s = s.replace("'", "'").replace("'", "'").replace("–", "-").replace("—", "-")
    # Keep alphanumeric, spaces, hyphens, and %
    s = re.sub(r"[^a-z0-9%\s-]", " ", s)
    s = s.replace("-", " ")
    s = re.sub(r"\b(the|a|an)\b", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def strip_thinking(text: str) -> str:
    # Remove Qwen/Gemma thinking blocks if any
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<\|channel\|>thought.*?<channel\|>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = re.sub(r"<\|thought\|>.*?<\|/thought\|>", "", text, flags=re.DOTALL | re.IGNORECASE)
    return text.strip()


def clean_model_answer(text: str) -> str:
    text = strip_thinking(text)
    # Take first non-empty line, strip trailing punctuation
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    ans = lines[0] if lines else ""
    ans = ans.strip().strip("\"'`").rstrip(".")
    return ans


def alias_match(pred: str, gold: str, aliases: list[str] | None = None) -> bool:
    """Return True if prediction matches gold answer or any alias."""
    p_norm = normalize_text(pred)
    if not p_norm or p_norm in {"unknown", "i don t know", "dont know", "n a", "none"}:
        return False
    candidates = [gold] + (aliases or [])
    for c in candidates:
        c_norm = normalize_text(c)
        if not c_norm:
            continue
        if p_norm == c_norm:
            return True
        # Word-boundary containment for concise answers
        if re.search(r"(?:^|\s)" + re.escape(c_norm) + r"(?:\s|$)", p_norm):
            return True
        # Reverse containment only when prediction is not overly short/generic
        if len(p_norm) >= 4 and len(p_norm) >= 0.6 * len(c_norm):
            if re.search(r"(?:^|\s)" + re.escape(p_norm) + r"(?:\s|$)", c_norm):
                return True
    return False


def format_chat(tokenizer: Any, user_msg: str, system_msg: str | None = None) -> str:
    messages: list[dict[str, str]] = []
    if system_msg:
        messages.append({"role": "system", "content": system_msg})
    messages.append({"role": "user", "content": user_msg})
    if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
        try:
            return tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
        except TypeError:
            try:
                return tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
            except Exception:
                # Some templates (e.g. Gemma) reject system role
                merged = f"{system_msg}\n\n{user_msg}" if system_msg else user_msg
                return tokenizer.apply_chat_template(
                    [{"role": "user", "content": merged}],
                    tokenize=False,
                    add_generation_prompt=True,
                )
    return f"{system_msg}\n\nQuestion: {user_msg}\nAnswer:" if system_msg else f"{user_msg}\nAnswer:"


def greedy_generate(model: Any, tokenizer: Any, prompt: str, max_tokens: int = 32) -> str:
    from mlx_lm import generate
    from mlx_lm.sample_utils import make_sampler

    sampler = make_sampler(temp=0.0)
    out = generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, sampler=sampler, verbose=False)
    return out


def clear_mlx() -> None:
    gc.collect()
    try:
        import mlx.core as mx

        mx.clear_cache()
    except Exception:
        pass


def run_gemma(limit: int | None = None) -> None:
    from mlx_lm import load as mlx_load

    candidates = [r for r in load_jsonl(CANDIDATES_PATH) if not r.get("is_invented")]
    if limit is not None:
        candidates = candidates[:limit]

    print(f"[gemma] Checking {len(candidates)} real entities ({len(candidates) * 3} questions)...", flush=True)
    with GpuLock(LOCK_DIR):
        t0 = time.time()
        model, tokenizer = mlx_load(GEMMA_PATH)
        print(f"[gemma] Loaded model in {time.time() - t0:.1f}s", flush=True)

        check_rows: list[dict[str, Any]] = []
        drop_rows: list[dict[str, Any]] = []
        survivor_ids: list[dict[str, Any]] = []

        for idx, ent in enumerate(candidates, 1):
            q_results: list[dict[str, Any]] = []
            contradictions = 0
            for qi, qobj in enumerate(ent["questions"]):
                prompt = format_chat(tokenizer, qobj["q"], system_msg=SHORT_ANSWER_SYSTEM)
                raw = greedy_generate(model, tokenizer, prompt, max_tokens=48)
                ans = clean_model_answer(raw)
                matched = alias_match(ans, qobj["answer"], qobj.get("aliases", []))

                if matched:
                    verdict = "MATCH"
                    judge_raw = ""
                    judge_prompt = ""
                else:
                    ans_norm = normalize_text(ans)
                    if not ans_norm or ans_norm in {"unknown", "i don t know", "dont know"}:
                        verdict = "UNSURE"
                        judge_raw = ""
                        judge_prompt = ""
                    else:
                        judge_user = (
                            f"Question: {qobj['q']}\n"
                            f"Reference answer: {qobj['answer']} "
                            f"(aliases: {', '.join(qobj.get('aliases', [])) or 'none'})\n"
                            f"Candidate answer: {ans}\n\n"
                            "Does the candidate answer FACTUALLY CONTRADICT the reference answer? "
                            "Note: equivalent phrasings, alternate spellings, or saying Unknown do NOT contradict. "
                            "Reply with ONLY one word: MATCH, CONTRADICT, or UNSURE."
                        )
                        judge_prompt = format_chat(tokenizer, judge_user)
                        judge_raw = greedy_generate(model, tokenizer, judge_prompt, max_tokens=16)
                        j_clean = clean_model_answer(judge_raw).upper()
                        if "CONTRADICT" in j_clean:
                            verdict = "CONTRADICT"
                        elif "MATCH" in j_clean:
                            verdict = "MATCH"
                        else:
                            verdict = "UNSURE"

                rec = {
                    "id": ent["id"],
                    "name": ent["name"],
                    "type": ent["type"],
                    "tier": ent["tier"],
                    "q_idx": qi,
                    "q": qobj["q"],
                    "gold": qobj["answer"],
                    "aliases": qobj.get("aliases", []),
                    "prompt": prompt,
                    "raw_answer": raw,
                    "clean_answer": ans,
                    "alias_match": matched,
                    "judge_prompt": judge_prompt,
                    "judge_raw": judge_raw,
                    "verdict": verdict,
                }
                q_results.append(rec)
                check_rows.append(rec)
                if verdict == "CONTRADICT":
                    contradictions += 1
                    drop_rows.append({
                        "id": ent["id"],
                        "name": ent["name"],
                        "type": ent["type"],
                        "q_idx": qi,
                        "q": qobj["q"],
                        "gold": qobj["answer"],
                        "gemma_answer": ans,
                        "judge_raw": judge_raw,
                        "reason": "gemma_contradiction",
                    })

            if contradictions == 0:
                survivor_ids.append(ent)

            if idx % 20 == 0 or idx == len(candidates):
                print(
                    f"[gemma] {idx}/{len(candidates)} entities | "
                    f"survivors={len(survivor_ids)} | dropped_qs={len(drop_rows)} | "
                    f"elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )

        del model
        clear_mlx()

    if limit is None:
        write_jsonl(GEMMA_RAW_PATH, check_rows)
        write_jsonl(GEMMA_DROPS_PATH, drop_rows)
        write_jsonl(GEMMA_SURVIVORS_PATH, survivor_ids)
    else:
        write_jsonl(RAW_DIR / "gemma_check_smoke.jsonl", check_rows)
        write_jsonl(RAW_DIR / "gemma_drops_smoke.jsonl", drop_rows)
    print(f"[gemma] Done. Survivors: {len(survivor_ids)}/{len(candidates)}, dropped questions: {len(drop_rows)}", flush=True)


def _load_real_eval_entities(limit: int | None = None) -> list[dict[str, Any]]:
    candidates = [r for r in load_jsonl(CANDIDATES_PATH) if not r.get("is_invented")]
    if GEMMA_SURVIVORS_PATH.exists():
        surv_ids = {r["id"] for r in load_jsonl(GEMMA_SURVIVORS_PATH)}
        entities = [r for r in candidates if r["id"] in surv_ids]
    else:
        entities = candidates
    if limit is not None:
        entities = entities[:limit]
    return entities


def run_qwen(limit: int | None = None) -> None:
    from mlx_lm import load as mlx_load

    entities = _load_real_eval_entities(limit=limit)
    src_name = GEMMA_SURVIVORS_PATH.name if GEMMA_SURVIVORS_PATH.exists() else CANDIDATES_PATH.name

    print(f"[qwen] Scoring {len(entities)} entities from {src_name}...", flush=True)
    with GpuLock(LOCK_DIR):
        t0 = time.time()
        model, tokenizer = mlx_load(SENDER_ID)
        print(f"[qwen] Loaded {SENDER_ID} in {time.time() - t0:.1f}s", flush=True)

        rows: list[dict[str, Any]] = []
        for idx, ent in enumerate(entities, 1):
            q_recs: list[dict[str, Any]] = []
            score = 0
            for qi, qobj in enumerate(ent["questions"]):
                prompt = format_chat(tokenizer, qobj["q"], system_msg=SHORT_ANSWER_SYSTEM)
                raw = greedy_generate(model, tokenizer, prompt, max_tokens=32)
                ans = clean_model_answer(raw)
                ok = alias_match(ans, qobj["answer"], qobj.get("aliases", []))
                score += int(ok)
                q_recs.append({
                    "q_idx": qi,
                    "q": qobj["q"],
                    "gold": qobj["answer"],
                    "aliases": qobj.get("aliases", []),
                    "prompt": prompt,
                    "raw_answer": raw,
                    "clean_answer": ans,
                    "correct": ok,
                })
            rows.append({
                "id": ent["id"],
                "name": ent["name"],
                "type": ent["type"],
                "tier": ent["tier"],
                "qwen_score": score,
                "questions": q_recs,
            })
            if idx % 25 == 0 or idx == len(entities):
                dist = Counter(r["qwen_score"] for r in rows)
                print(f"[qwen] {idx}/{len(entities)} | score_dist={dict(sorted(dist.items()))} | elapsed={time.time() - t0:.1f}s", flush=True)

        del model
        clear_mlx()

    out_path = QWEN_RAW_PATH if limit is None else RAW_DIR / "qwen_scores_smoke.jsonl"
    write_jsonl(out_path, rows)
    print(f"[qwen] Saved {len(rows)} rows to {out_path}", flush=True)


def _eval_phi_model(model: Any, tokenizer: Any, entities: list[dict[str, Any]], label: str) -> dict[str, dict[str, Any]]:
    t0 = time.time()
    out: dict[str, dict[str, Any]] = {}
    dist: Counter[int] = Counter()
    for idx, ent in enumerate(entities, 1):
        q_recs: list[dict[str, Any]] = []
        score = 0
        for qi, qobj in enumerate(ent["questions"]):
            prompt = format_chat(tokenizer, qobj["q"], system_msg=SHORT_ANSWER_SYSTEM)
            raw = greedy_generate(model, tokenizer, prompt, max_tokens=32)
            ans = clean_model_answer(raw)
            ok = alias_match(ans, qobj["answer"], qobj.get("aliases", []))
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
        out[ent["id"]] = {"score": score, "questions": q_recs}
        if idx % 25 == 0 or idx == len(entities):
            print(f"[{label}] {idx}/{len(entities)} | score_dist={dict(sorted(dist.items()))} | elapsed={time.time() - t0:.1f}s", flush=True)
    return out


def run_phi(limit: int | None = None) -> None:
    import mlx.core as mx
    from mlx.utils import tree_unflatten
    from mlx_lm import load as mlx_load
    from mlx_lm.tuner.utils import linear_to_lora_layers

    entities = _load_real_eval_entities(limit=limit)

    print(f"[phi] Scoring {len(entities)} entities (base AND with reading LoRA)...", flush=True)
    with GpuLock(LOCK_DIR):
        # 1) Base Phi (WITHOUT reading LoRA)
        t0 = time.time()
        model, tokenizer = mlx_load(RECEIVER_ID)
        print(f"[phi] Loaded base {RECEIVER_ID} in {time.time() - t0:.1f}s", flush=True)
        base_res = _eval_phi_model(model, tokenizer, entities, "phi_base")

        # 2) Attach reading LoRA from checkpoints/phase2b_full/best
        cfg = json.loads((BRIDGE_CKPT / "config.json").read_text())
        model.freeze()
        linear_to_lora_layers(
            model,
            num_layers=min(int(cfg["receiver_lora_layers"]), len(model.layers)),
            config={
                "rank": cfg["receiver_lora_rank"],
                "scale": cfg["receiver_lora_scale"],
                "dropout": 0.0,
                "keys": [
                    "self_attn.qkv_proj",
                    "self_attn.o_proj",
                    "self_attn.q_proj",
                    "self_attn.k_proj",
                    "self_attn.v_proj",
                ],
            },
        )
        all_w = mx.load(str(BRIDGE_CKPT / "adapter.safetensors"))
        recv_items = [
            (k[len("receiver.") :], v)
            for k, v in all_w.items()
            if k.startswith("receiver.")
        ]
        if not recv_items:
            raise RuntimeError("No receiver LoRA weights found in adapter.safetensors")
        model.update(tree_unflatten(recv_items))
        mx.eval(model.parameters())
        print(f"[phi] Loaded {len(recv_items)} receiver LoRA tensors from {BRIDGE_CKPT}", flush=True)

        lora_res = _eval_phi_model(model, tokenizer, entities, "phi_lora")

        del model
        clear_mlx()

    rows: list[dict[str, Any]] = []
    for ent in entities:
        eid = ent["id"]
        rows.append({
            "id": eid,
            "name": ent["name"],
            "type": ent["type"],
            "tier": ent["tier"],
            "phi_score_base": base_res[eid]["score"],
            "phi_questions_base": base_res[eid]["questions"],
            "phi_score_lora": lora_res[eid]["score"],
            "phi_questions_lora": lora_res[eid]["questions"],
        })

    out_path = PHI_RAW_PATH if limit is None else RAW_DIR / "phi_scores_smoke.jsonl"
    write_jsonl(out_path, rows)
    print(f"[phi] Saved {len(rows)} rows to {out_path}", flush=True)


def run_split() -> None:
    cand_map = {r["id"]: r for r in load_jsonl(CANDIDATES_PATH) if not r.get("is_invented")}
    surv_ids = {r["id"] for r in load_jsonl(GEMMA_SURVIVORS_PATH)}
    survivors = {eid: cand_map[eid] for eid in surv_ids if eid in cand_map}
    invented = [r for r in load_jsonl(CANDIDATES_PATH) if r.get("is_invented")]
    qwen_map = {r["id"]: r for r in load_jsonl(QWEN_RAW_PATH)}
    phi_map = {r["id"]: r for r in load_jsonl(PHI_RAW_PATH)}

    grouped: list[dict[str, Any]] = []
    dropped_counts: Counter[str] = Counter()

    for eid, ent in survivors.items():
        if eid not in qwen_map or eid not in phi_map:
            dropped_counts["missing_score"] += 1
            continue
        q_sc = qwen_map[eid]["qwen_score"]
        p_base = phi_map[eid]["phi_score_base"]
        p_lora = phi_map[eid]["phi_score_lora"]

        if q_sc >= 2 and p_base >= 2:
            group = "both"
        elif q_sc >= 2 and p_base == 0:
            group = "qwen_only"
        elif q_sc == 0 and p_base >= 2:
            dropped_counts["phi_only"] += 1
            continue
        else:
            dropped_counts[f"intermediate_q{q_sc}_p{p_base}"] += 1
            continue

        row = dict(ent)
        row["group"] = group
        row["qwen_score"] = q_sc
        row["phi_score_base"] = p_base
        row["phi_score_lora"] = p_lora
        grouped.append(row)

    for ent in invented:
        row = dict(ent)
        row["group"] = "invented"
        row["qwen_score"] = None
        row["phi_score_base"] = None
        row["phi_score_lora"] = None
        grouped.append(row)

    # Balanced 50/50 dev/test split by (group, type), seed 0
    rng = random.Random(0)
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in grouped:
        buckets[(row["group"], row["type"])].append(row)

    # For odd-sized buckets, alternate which split gets the extra item across buckets
    # within each group so overall group totals stay maximally balanced.
    group_extra_flip: dict[str, int] = defaultdict(int)
    for key in sorted(buckets.keys()):
        grp, _ = key
        items = buckets[key]
        rng.shuffle(items)
        half = len(items) // 2
        if len(items) % 2 == 1:
            if group_extra_flip[grp] % 2 == 0:
                n_dev = half + 1
            else:
                n_dev = half
            group_extra_flip[grp] += 1
        else:
            n_dev = half
        for i, item in enumerate(items):
            item["split"] = "dev" if i < n_dev else "test"

    # Stable output order
    group_order = {"both": 0, "qwen_only": 1, "invented": 2}
    grouped.sort(key=lambda r: (group_order.get(r["group"], 9), r["type"], r["id"]))

    write_jsonl(ENTITIES_PRE_STEP4_PATH, grouped)
    write_jsonl(ENTITIES_PATH, grouped)

    g_counts = Counter(r["group"] for r in grouped)
    gs_counts = Counter((r["group"], r["split"]) for r in grouped)
    print(f"[split] Group counts: {dict(g_counts)}")
    print(f"[split] Group x split: {dict(sorted(gs_counts.items()))}")
    print(f"[split] Dropped real entities: {dict(sorted(dropped_counts.items()))}")
    print(f"[split] Wrote {len(grouped)} rows to {ENTITIES_PRE_STEP4_PATH} and {ENTITIES_PATH}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--step", choices=["gemma", "qwen", "phi", "split", "all"], default="all")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of real entities for a smoke run")
    args = parser.parse_args()

    if args.step == "gemma":
        run_gemma(limit=args.limit)
    elif args.step == "qwen":
        run_qwen(limit=args.limit)
    elif args.step == "phi":
        run_phi(limit=args.limit)
    elif args.step == "split":
        run_split()
    elif args.step == "all":
        run_gemma(limit=args.limit)
        run_qwen(limit=args.limit)
        run_phi(limit=args.limit)
        if args.limit is None:
            run_split()


if __name__ == "__main__":
    main()
