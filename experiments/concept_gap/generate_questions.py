#!/usr/bin/env python3
"""Generate STATED (2) and INFERRED (1) questions with q_masked for ALL 144 kept entities.

Uses Gemma 4 26B locally to draft questions strictly from each entity's final explanation
(after dropping the 2 Amendment-16 films and applying the 10 hand-corrected overrides).

Validates every entity:
1. INFERRED string check: no INFERRED gold answer or alias appears in explanation.
2. Mask leak check: no distinctive word from entity name appears in q_masked.
3. Answer leak check: no gold answer or alias (len >= 3) appears in q or q_masked.
Retries once on any validation failure and logs all failures to raw/question_gen_issues.jsonl.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
import time
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
RAW_DIR = HERE / "raw"
sys.path.insert(0, str(HERE))

import build_entities as be

AMEND16_DROP = {"The Double Life of Véronique", "Portrait of a Lady on Fire"}
ENTITIES_IN = RAW_DIR / "entities_amend13.jsonl"
EXPS_IN = RAW_DIR / "explanations_a13.jsonl"
OVERRIDES_IN = RAW_DIR / "explanations_overrides.jsonl"
Q_RAW_OUT = RAW_DIR / "questions_a16_raw.jsonl"
Q_ISSUES_OUT = RAW_DIR / "question_gen_issues.jsonl"
FINAL_ENTITIES_OUT = HERE / "entities.jsonl"

STOP_NAME_WORDS = {
    "the", "and", "for", "with", "from", "into", "over", "under", "his", "her", "its",
    "novel", "film", "movie", "book", "story", "river", "battle", "treaty", "siege",
    "peace", "revolt", "group", "eruption", "island", "mountain", "mount", "lake",
    "great", "little", "new", "old", "day", "night", "winter", "summer", "spring",
    "fall", "city", "port", "town", "works", "company", "state", "war", "world",
    "man", "woman", "girl", "boy", "house", "tree", "star", "sea", "red", "blue",
    "white", "black", "green", "silver", "iron", "salt", "three", "two", "one",
    "last", "first", "quiet", "time", "life", "dead", "lost", "dark", "cold",
    "of", "in", "on", "at", "to", "a", "an",
}


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    s = "".join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r"[^a-z0-9%\s]", " ", s.lower())
    return re.sub(r"\s+", " ", s).strip()


def contains_phrase(text: str, phrase: str) -> bool:
    tn = " " + norm(text) + " "
    pn = norm(phrase)
    if not pn:
        return False
    return (" " + pn + " ") in tn


def distinctive_name_tokens(name: str) -> list[str]:
    clean = re.sub(r"\([^)]*\)", " ", name)
    toks = [t for t in norm(clean).split() if len(t) >= 4 and t not in STOP_NAME_WORDS]
    return toks


def validate_questions(ent: dict[str, Any], exp: str, qs: list[dict[str, Any]]) -> list[str]:
    issues: list[str] = []
    if len(qs) != 3:
        issues.append(f"expected 3 questions, got {len(qs)}")
        return issues
    kinds = [q.get("kind") for q in qs]
    if kinds.count("STATED") != 2 or kinds.count("INFERRED") != 1:
        issues.append(f"bad kinds {kinds}")
    name_toks = distinctive_name_tokens(ent["name"])
    for i, q in enumerate(qs):
        qt = q.get("q", "").strip()
        qm = q.get("q_masked", "").strip()
        gold = str(q.get("gold", "")).strip()
        aliases = [str(a).strip() for a in q.get("aliases", []) if str(a).strip()]
        if not qt or not qm or not gold:
            issues.append(f"q{i}: empty field")
            continue
        if "subject" not in qm.lower():
            issues.append(f"q{i}: q_masked missing 'subject'")
        # Mask leak check
        for tok in name_toks:
            if contains_phrase(qm, tok):
                issues.append(f"q{i}: mask leak '{tok}' in '{qm}'")
        # Answer leak in q or q_masked
        for cand in [gold] + aliases:
            if len(norm(cand)) >= 3 and (contains_phrase(qt, cand) or contains_phrase(qm, cand)):
                issues.append(f"q{i}: answer leak '{cand}'")
        # INFERRED string check against explanation
        if q.get("kind") == "INFERRED":
            for cand in [gold] + aliases:
                if contains_phrase(exp, cand):
                    issues.append(f"q{i}: INFERRED leak '{cand}' in explanation")
    return issues


def parse_json_array(raw: str) -> list[dict[str, Any]] | None:
    raw = be.strip_thinking(raw).strip()
    m = re.search(r"\[.*\]", raw, flags=re.DOTALL)
    if not m:
        return None
    try:
        arr = json.loads(m.group(0))
        if isinstance(arr, list):
            return arr
    except Exception:
        return None
    return None


def make_prompt(name: str, etype: str, exp: str, retry_note: str = "") -> str:
    extra = f"\nIMPORTANT FIX FROM PREVIOUS TRY: {retry_note}\n" if retry_note else ""
    return (
        f"Subject: {name} ({etype})\n"
        f"Explanation: {exp}\n"
        f"{extra}\n"
        "Write EXACTLY 3 short-answer questions in JSON array format:\n"
        "- Questions 1 and 2 have kind=\"STATED\": the exact short answer (1-4 words) IS directly stated in the explanation.\n"
        "- Question 3 has kind=\"INFERRED\": the exact short answer (1-3 words) is NOT written anywhere in the explanation, "
        "and none of its aliases appear in the explanation, yet it logically follows from the explanation plus simple everyday knowledge. "
        "A reader who does NOT have the explanation must NOT be able to guess it easily.\n"
        "- Every question MUST have:\n"
        "  - \"q\": natural question naming the subject if needed.\n"
        "  - \"q_masked\": the exact same question referring ONLY to \"the subject\" (or \"the subject's\"), "
        "containing NO word from the subject's name and NO distinctive title/surname word.\n"
        "  - \"gold\": concise factual answer (1-4 words; never yes/no).\n"
        "  - \"aliases\": list of 0-2 short alternative phrasings (strings).\n"
        "  - \"kind\": \"STATED\" or \"INFERRED\".\n"
        "- Do NOT put the gold answer or any alias inside q or q_masked.\n\n"
        "Output ONLY the valid JSON array, nothing else."
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    from mlx_lm import generate, load as mlx_load
    from mlx_lm.sample_utils import make_sampler

    ents = [r for r in be.load_jsonl(ENTITIES_IN) if not (r["group"] == "phi_unknown" and r["name"] in AMEND16_DROP)]
    exp_map = {r["id"]: r for r in be.load_jsonl(EXPS_IN)}
    ovr_map = {r["id"]: r for r in be.load_jsonl(OVERRIDES_IN)}
    for eid, ovr in ovr_map.items():
        if eid in exp_map:
            exp_map[eid]["explanation"] = ovr["explanation"]
            exp_map[eid]["word_count"] = len(ovr["explanation"].split())
            exp_map[eid]["author_model"] = "gemma-4-26B+manual_override"

    if args.limit is not None:
        ents = ents[: args.limit]

    print(f"[qgen] Generating STATED/INFERRED questions for {len(ents)} entities...", flush=True)
    raw_rows: list[dict[str, Any]] = []
    issue_rows: list[dict[str, Any]] = []
    final_rows: list[dict[str, Any]] = []

    with be.GpuLock(be.LOCK_DIR):
        t0 = time.time()
        gm, gt = mlx_load(be.GEMMA_PATH)
        sampler = make_sampler(temp=0.0)
        ok_count = 0

        for idx, ent in enumerate(ents, 1):
            eid = ent["id"]
            exp = exp_map[eid]["explanation"]
            best_qs: list[dict[str, Any]] = []
            best_issues: list[str] = ["no output"]
            raw_out = ""

            for attempt in range(3):
                note = "; ".join(best_issues) if attempt > 0 else ""
                p = be.format_chat(gt, make_prompt(ent["name"], ent["type"], exp, retry_note=note))
                raw_out = generate(gm, gt, prompt=p, max_tokens=420, sampler=sampler, verbose=False)
                parsed = parse_json_array(raw_out)
                if not parsed:
                    best_issues = ["invalid JSON array"]
                    continue
                issues = validate_questions(ent, exp, parsed)
                if not issues:
                    best_qs = parsed
                    best_issues = []
                    break
                if not best_qs or len(issues) < len(best_issues):
                    best_qs = parsed
                    best_issues = issues

            raw_rows.append({
                "id": eid,
                "name": ent["name"],
                "group": ent["group"],
                "raw_response": raw_out,
                "questions": best_qs,
                "issues": best_issues,
            })
            if not best_issues:
                ok_count += 1
            else:
                issue_rows.append({"id": eid, "name": ent["name"], "group": ent["group"], "explanation": exp, "questions": best_qs, "issues": best_issues})

            # Assemble row matching fixture_entities.jsonl schema (+ metadata)
            out_row = {
                "id": eid,
                "name": ent["name"],
                "type": ent["type"],
                "group": ent["group"],
                "split": ent["split"],
                "explanation": exp,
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
            }
            final_rows.append(out_row)

            if idx % 20 == 0 or idx == len(ents):
                print(
                    f"[qgen] {idx}/{len(ents)} | clean={ok_count} | issues={len(issue_rows)} | {time.time()-t0:.1f}s",
                    flush=True,
                )

        del gm
        be.clear_mlx()

    if args.limit is None:
        be.write_jsonl(Q_RAW_OUT, raw_rows)
        be.write_jsonl(Q_ISSUES_OUT, issue_rows)
        be.write_jsonl(FINAL_ENTITIES_OUT, final_rows)
    else:
        be.write_jsonl(RAW_DIR / "questions_a16_smoke.jsonl", raw_rows)
    print(f"[qgen] Done! clean={ok_count}/{len(ents)}, issues={len(issue_rows)}", flush=True)


if __name__ == "__main__":
    main()
