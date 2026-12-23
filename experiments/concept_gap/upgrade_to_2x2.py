#!/usr/bin/env python3
"""Generate 2 STATED + 2 INFERRED questions (with q_masked + strict checks) for ALL 144 entities.

Uses Qwen/Qwen3-4B-Instruct-2507 (fast local generation) to draft 4 questions strictly
from each entity's final explanation (with all 22 manual overrides recorded honestly as
author_model='manual_override', zero fictional/real hints on invented entities).

Validates every entity:
- >=2 STATED and >=2 INFERRED
- q_masked on every question (contains 'subject', no distinctive name word)
- no gold/alias leak in q or q_masked
- no INFERRED gold/alias leak in explanation (SPEC string check)
Writes raw/entities_2x2_staging.jsonl and raw/questions_2x2_issues.jsonl.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
RAW_DIR = HERE / "raw"
sys.path.insert(0, str(HERE))

import build_entities as be
import generate_questions as gq


def validate_4q(ent: dict[str, Any], exp: str, qs: list[dict[str, Any]]) -> list[str]:
    issues: list[str] = []
    if len(qs) < 4:
        return [f"expected >=4 questions, got {len(qs)}"]
    kinds = [q.get("kind") for q in qs]
    if kinds.count("STATED") < 2 or kinds.count("INFERRED") < 2:
        issues.append(f"bad kinds {kinds}")
    name_toks = gq.distinctive_name_tokens(ent["name"])
    seen_golds: set[str] = set()
    for i, q in enumerate(qs):
        qt = str(q.get("q", "")).strip()
        qm = str(q.get("q_masked", "")).strip()
        gold = str(q.get("gold", "")).strip()
        aliases = [str(a).strip() for a in q.get("aliases", []) if str(a).strip()]
        if not qt or not qm or not gold:
            issues.append(f"q{i}: empty field")
            continue
        gn = gq.norm(gold)
        if gn in seen_golds:
            issues.append(f"q{i}: duplicate gold '{gold}'")
        seen_golds.add(gn)
        if gn in {"yes", "no", "true", "false"}:
            issues.append(f"q{i}: yes/no gold")
        if "subject" not in qm.lower():
            issues.append(f"q{i}: q_masked missing 'subject'")
        for tok in name_toks:
            if gq.contains_phrase(qm, tok):
                issues.append(f"q{i}: mask leak '{tok}'")
        for cand in [gold] + aliases:
            if len(gq.norm(cand)) >= 3 and (gq.contains_phrase(qt, cand) or gq.contains_phrase(qm, cand)):
                issues.append(f"q{i}: answer leak '{cand}'")
        if q.get("kind") == "INFERRED":
            for cand in [gold] + aliases:
                if gq.contains_phrase(exp, cand):
                    issues.append(f"q{i}: INFERRED leak '{cand}' in explanation")
    return issues


def make_prompt(name: str, etype: str, exp: str, retry_note: str = "") -> str:
    extra = f"\nFIX REQUIRED: {retry_note}\n" if retry_note else ""
    return (
        f"Subject: {name} ({etype})\n"
        f"Explanation: {exp}\n"
        f"{extra}\n"
        "Return a JSON array of EXACTLY 4 short-answer question objects:\n"
        "- Items 1 and 2: kind=\"STATED\". The short answer (1-4 words) IS stated in the explanation.\n"
        "- Items 3 and 4: kind=\"INFERRED\". The short answer (1-3 words, NOT yes/no) is NOT in the explanation "
        "and NONE of its aliases appear in the explanation, yet it logically follows from the explanation plus "
        "simple everyday knowledge. A reader without the explanation should NOT be able to guess it easily.\n"
        "- Required keys for every item:\n"
        "  \"q\": question text,\n"
        "  \"q_masked\": same question using ONLY \"the subject\" (or \"the subject's\"), with NO word from the name,\n"
        "  \"gold\": concise answer (1-4 words),\n"
        "  \"aliases\": list of 0-2 short alternative answers,\n"
        "  \"kind\": \"STATED\" or \"INFERRED\".\n"
        "- Never include the gold answer or any alias inside \"q\" or \"q_masked\".\n"
        "- All 4 gold answers must be different.\n"
        "Output ONLY the JSON array."
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    from mlx_lm import generate, load as mlx_load
    from mlx_lm.sample_utils import make_sampler

    ents = [r for r in be.load_jsonl(gq.ENTITIES_IN) if not (r["group"] == "phi_unknown" and r["name"] in gq.AMEND16_DROP)]
    exp_map = {r["id"]: r for r in be.load_jsonl(gq.EXPS_IN)}
    ovr_map = {r["id"]: r for r in be.load_jsonl(gq.OVERRIDES_IN)}
    for eid, ovr in ovr_map.items():
        if eid in exp_map:
            exp_map[eid]["explanation"] = ovr["explanation"]
            exp_map[eid]["word_count"] = len(ovr["explanation"].split())
            exp_map[eid]["author_model"] = "manual_override"

    if args.limit is not None:
        ents = ents[: args.limit]

    print(f"[up2x2] Generating 2 STATED + 2 INFERRED for {len(ents)} entities using Qwen3-4B...", flush=True)
    final_rows: list[dict[str, Any]] = []
    remaining_issues: list[dict[str, Any]] = []

    with be.GpuLock(be.LOCK_DIR):
        t0 = time.time()
        qm, qt = mlx_load(be.SENDER_ID)
        sampler = make_sampler(temp=0.0)
        clean_n = 0

        for idx, ent in enumerate(ents, 1):
            eid = ent["id"]
            exp = exp_map[eid]["explanation"]
            best_qs: list[dict[str, Any]] = []
            best_issues: list[str] = ["no output"]

            for attempt in range(3):
                note = "; ".join(best_issues) if attempt > 0 else ""
                p = be.format_chat(qt, make_prompt(ent["name"], ent["type"], exp, retry_note=note))
                raw = generate(qm, qt, prompt=p, max_tokens=480, sampler=sampler, verbose=False)
                arr = gq.parse_json_array(raw)
                if not arr:
                    best_issues = ["invalid JSON array"]
                    continue
                issues = validate_4q(ent, exp, arr)
                if not issues:
                    best_qs = arr
                    best_issues = []
                    break
                if not best_qs or len(issues) < len(best_issues):
                    best_qs = arr
                    best_issues = issues

            if not best_issues:
                clean_n += 1
            else:
                remaining_issues.append({
                    "id": eid, "name": ent["name"], "group": ent["group"],
                    "explanation": exp, "questions": best_qs, "issues": best_issues,
                })

            final_rows.append({
                "id": eid,
                "name": ent["name"],
                "type": ent["type"],
                "group": ent["group"],
                "split": ent["split"],
                "explanation": exp,
                "author_model": exp_map[eid]["author_model"],
                "explanation_author": exp_map[eid]["author_model"],
                "questions": best_qs,
                "tier": ent.get("tier"),
                "is_invented": bool(ent.get("is_invented")),
                "qwen_score": ent.get("qwen_score"),
                "phi_score_base": ent.get("phi_score_base"),
                "phi_score_lora": ent.get("phi_score_lora"),
                "gemma_score": ent.get("gemma_score"),
                "phi_identity_answer": ent.get("phi_identity_answer"),
                "phi_identity_pass": ent.get("phi_identity_pass"),
                "fact_sheet": ent.get("fact_sheet"),
                "base_questions": ent.get("questions"),
            })

            if idx % 20 == 0 or idx == len(ents):
                print(f"[up2x2] {idx}/{len(ents)} | clean={clean_n} | issues={len(remaining_issues)} | {time.time()-t0:.1f}s", flush=True)

        del qm
        be.clear_mlx()

    hint_fails = []
    for r in final_rows:
        if r["group"] == "invented":
            hits = re.findall(r"\b(fictional|invented|imaginary|made-up|made up|real|nonexistent|fake)\b", r["explanation"], flags=re.I)
            if hits:
                hint_fails.append((r["id"], r["name"], hits))

    be.write_jsonl(RAW_DIR / "entities_2x2_staging.jsonl", final_rows)
    be.write_jsonl(RAW_DIR / "questions_2x2_issues.jsonl", remaining_issues)
    print(f"[up2x2] Done! clean={clean_n}/{len(ents)} | issues={len(remaining_issues)} | invented_hint_fails={len(hint_fails)}")


if __name__ == "__main__":
    main()
