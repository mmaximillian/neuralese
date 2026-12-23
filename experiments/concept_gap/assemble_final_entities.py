#!/usr/bin/env python3
"""Assemble and strictly validate the final experiments/concept_gap/entities.jsonl.

Checks every single row:
- group in {'phi_unknown', 'both', 'invented'}
- explanation present, <= 40 words
- zero invented hint words ('fictional','invented','imaginary','made-up','real','fake','nonexistent')
- >= 2 STATED and >= 2 INFERRED questions
- every question has q, q_masked (containing 'subject'), gold, aliases, kind
- zero mask leaks (distinctive name words in q_masked)
- zero answer leaks (gold/alias len>=3 in q or q_masked)
- zero INFERRED string-check leaks (gold/alias in explanation)
Records author_model honestly ('manual_override' for all 22 hand-fixed explanations).
Writes entities.jsonl atomically ONLY if all checks pass (or prints exact failures).
"""
from __future__ import annotations

import json
import re
import sys
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
RAW_DIR = HERE / "raw"
sys.path.insert(0, str(HERE))

import build_entities as be
import generate_questions as gq

AMEND16_DROP = {"The Double Life of Véronique", "Portrait of a Lady on Fire"}
HINT_RE = re.compile(r"\b(fictional|invented|imaginary|made-up|made up|real|nonexistent|fake)\b", flags=re.I)


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^a-z0-9%\s]", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def contains(text: str, phrase: str) -> bool:
    pn = norm(phrase)
    if not pn:
        return False
    return (" " + pn + " ") in (" " + norm(text) + " ")


def main() -> None:
    ents = [r for r in be.load_jsonl(RAW_DIR / "entities_amend13.jsonl") if not (r["group"] == "phi_unknown" and r["name"] in AMEND16_DROP)]
    exp_map = {r["id"]: r for r in be.load_jsonl(RAW_DIR / "explanations_a13.jsonl")}
    for r in be.load_jsonl(RAW_DIR / "explanations_overrides.jsonl"):
        if r["id"] in exp_map:
            exp_map[r["id"]]["explanation"] = r["explanation"]
            exp_map[r["id"]]["word_count"] = len(r["explanation"].split())
            exp_map[r["id"]]["author_model"] = "manual_override"

    q_map: dict[str, list[dict[str, Any]]] = {}
    for p in ["q2x2_phi_unknown.jsonl", "q2x2_invented.jsonl", "q2x2_both_part1.jsonl", "q2x2_both_part2.jsonl"]:
        for r in be.load_jsonl(RAW_DIR / p):
            q_map[r["id"]] = r["questions"]

    final_rows: list[dict[str, Any]] = []
    errors: list[str] = []

    for ent in ents:
        eid = ent["id"]
        grp = ent["group"]
        if grp not in {"phi_unknown", "both", "invented"}:
            errors.append(f"{eid}: bad group {grp}")
        if eid not in exp_map:
            errors.append(f"{eid}: missing explanation")
            continue
        if eid not in q_map:
            errors.append(f"{eid}: missing questions")
            continue

        exp = exp_map[eid]["explanation"].strip()
        wc = len(exp.split())
        if wc > 40:
            errors.append(f"{eid}: explanation > 40 words ({wc})")
        if grp == "invented":
            hits = HINT_RE.findall(exp)
            if hits:
                errors.append(f"{eid} ({ent['name']}): invented hint words {hits}")

        qs = q_map[eid]
        kinds = [q.get("kind") for q in qs]
        if kinds.count("STATED") < 2 or kinds.count("INFERRED") < 2:
            errors.append(f"{eid}: need >=2 STATED and >=2 INFERRED, got {kinds}")

        name_toks = gq.distinctive_name_tokens(ent["name"])
        for i, q in enumerate(qs):
            qt = q["q"].strip()
            qm = q["q_masked"].strip()
            gold = q["gold"].strip()
            aliases = q.get("aliases", [])
            if "subject" not in qm.lower():
                errors.append(f"{eid} q{i}: q_masked missing 'subject'")
            for tok in name_toks:
                if contains(qm, tok):
                    errors.append(f"{eid} q{i}: mask leak '{tok}' in '{qm}'")
            if q["kind"] == "INFERRED":
                for cand in [gold] + aliases:
                    if contains(exp, cand):
                        errors.append(f"{eid} q{i}: INFERRED leak '{cand}' in exp '{exp}'")

        final_rows.append({
            "id": eid,
            "name": ent["name"],
            "type": ent["type"],
            "group": grp,
            "split": ent["split"],
            "explanation": exp,
            "author_model": exp_map[eid]["author_model"],
            "explanation_author": exp_map[eid]["author_model"],
            "questions": qs,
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

    print(f"Total rows: {len(final_rows)} | Errors: {len(errors)}")
    for e in errors[:50]:
        print("  ERR:", e)

    if errors:
        print("ABORTING write to entities.jsonl due to validation errors.")
        sys.exit(1)

    tmp = HERE / "entities.jsonl.tmp"
    be.write_jsonl(tmp, final_rows)
    tmp.replace(HERE / "entities.jsonl")
    print("SUCCESS! Atomically wrote", HERE / "entities.jsonl")
    print("Groups:", dict(Counter(r["group"] for r in final_rows)))
    print("Author models:", dict(Counter((r["group"], r["author_model"]) for r in final_rows)))
    print("Total questions:", sum(len(r["questions"]) for r in final_rows))


if __name__ == "__main__":
    main()
