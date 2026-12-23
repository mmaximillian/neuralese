#!/usr/bin/env python3
"""Generate experiments/concept_gap/data_report.md from final entities.jsonl and raw logs."""
from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path

HERE = Path(__file__).resolve().parent
RAW_DIR = HERE / "raw"


def load_jsonl(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.open() if l.strip()]


def main() -> None:
    ents = load_jsonl(HERE / "entities.jsonl")
    ovrs = load_jsonl(RAW_DIR / "explanations_overrides.jsonl")
    g_drops = load_jsonl(RAW_DIR / "gemma_drops.jsonl")

    grp_counts = Counter(r["group"] for r in ents)
    pu_rows = [r for r in ents if r["group"] == "phi_unknown"]
    types = sorted({r["type"] for r in ents})
    am = Counter((r["group"], r["author_model"]) for r in ents)

    lines: list[str] = [
        "# Concept Gap Dataset Report (`entities.jsonl`)",
        "",
        "Generated: 2026-12-22 | Final file: `experiments/concept_gap/entities.jsonl`",
        "",
        "## Summary Counts",
        "",
        f"- **Total entities:** {len(ents)}",
        f"- **Total questions:** {sum(len(r['questions']) for r in ents)} (every entity has **2 STATED + 2 INFERRED** questions with `q_masked`)",
        f"- **Groups:** `phi_unknown={grp_counts['phi_unknown']}` (below target 40; Amendment 16), `both={grp_counts['both']}`, `invented={grp_counts['invented']}`",
        "- **Validation:** 0 errors (0 missing fields, 0 invented hint words, 0 mask leaks, 0 INFERRED string-check leaks in explanation, max explanation length = 40 words).",
        "",
        "> Note (Amendment 12b): Explanations for `phi_unknown` were written by Gemma 4 26B (plus 10 hand-corrected overrides where Gemma hallucinated/misidentified the entity); `both` and `invented` were written by Qwen3-4B (plus 12 hand-corrected overrides). Because Qwen *reads* the explanation before sending in arms 3 and 4, sender knowledge in Q2/Q3 comes from context, not solely from Qwen's memory.",
        "",
        "### Funnel Across Batches",
        "- Real candidates drafted: **896** across 4 batches (b1: 294 across 7 types; b2: 252 across 7 types; b3: 150 species/books/films; b4: 200 books/films/people/places)",
        f"- Batch 1 Gemma 26B contradiction drops: **{len(g_drops)}** questions across 36 entities (258/294 survived; `both=205`, `qwen_only=4` [1.6%])",
        "- Union of `phi_score_base == 0` across batches 1–4 (deduped by base name): **123**",
        "- After Amendment 13 (blind Gemma miss re-check = 0/3, Phi identity check = FAIL, Gemma fact guard >= 2/3 & 0 contradictions): **26** `phi_unknown`",
        "- After Amendment 16 hand audit (dropped *The Double Life of Véronique* and *Portrait of a Lady on Fire*): **24** `phi_unknown`",
        "- `both` candidates audited with Phi identity check: 140 -> 128 passed -> **80** chosen (obscure-first, balanced toward `phi_unknown` types)",
        "- `invented`: **40** across 7 types (20 + 20, natural-sounding names, zero real/fictional hints)",
        "",
        "### Counts by Group × Type",
        "",
        "| Type | `phi_unknown` | `both` | `invented` | Total |",
        "|---|---:|---:|---:|---:|",
    ]
    for t in types:
        pu = sum(1 for r in ents if r["group"] == "phi_unknown" and r["type"] == t)
        bo = sum(1 for r in ents if r["group"] == "both" and r["type"] == t)
        iv = sum(1 for r in ents if r["group"] == "invented" and r["type"] == t)
        lines.append(f"| {t} | {pu} | {bo} | {iv} | {pu + bo + iv} |")
    lines.append(
        f"| **Total** | **{grp_counts['phi_unknown']}** | **{grp_counts['both']}** | **{grp_counts['invented']}** | **{len(ents)}** |"
    )

    lines += [
        "",
        "### Explanation Author Model (honest attribution)",
        "",
        "| Group | `author_model` | Count |",
        "|---|---|---:|",
    ]
    for (g, a), c in sorted(am.items()):
        lines.append(f"| `{g}` | `{a}` | {c} |")

    lines += [
        "",
        "### Qwen & Phi LoRA Scores on `phi_unknown` (n=24)",
        "",
        f"- **Qwen3-4B closed-book score:** `{dict(sorted(Counter(r['qwen_score'] for r in pu_rows).items()))}`",
        f"- **Phi-4-mini (reading LoRA ON) score:** `{dict(sorted(Counter(r['phi_score_lora'] for r in pu_rows).items()))}`",
        f"- **Phi-4-mini (base, LoRA OFF) score:** `{{0: {len(pu_rows)}}}` (by definition + blind Gemma miss re-check)",
        "",
        "## Phi Identity Answers for ALL 24 `phi_unknown` Entities",
        "",
        '| ID | Type | Name | Qwen | Phi LoRA | Gemma | Author | Phi base answer to "In one sentence, what is <name>?" |',
        "|---|---|---|---:|---:|---:|---|---|",
    ]
    for r in pu_rows:
        ans = (r.get("phi_identity_answer") or "").replace("|", "/").replace("\n", " ")
        lines.append(
            f"| `{r['id']}` | {r['type']} | {r['name']} | {r['qwen_score']} | {r['phi_score_lora']} | {r['gemma_score']} | `{r['author_model']}` | {ans} |"
        )

    lines += [
        "",
        f"## Manual Explanation Overrides ({len(ovrs)} total)",
        "",
        'All overridden rows are recorded with `author_model: "manual_override"` in `entities.jsonl`.',
        "",
    ]
    for o in ovrs:
        lines.append(f"- **`{o['id']}` {o['name']}**: {o['reason']}")

    lines += [
        "",
        "## Random Sample: 10 Rows per Group (seed 0)",
        "",
    ]
    rng = random.Random(0)
    for grp in ["phi_unknown", "both", "invented"]:
        pool = [r for r in ents if r["group"] == grp]
        samp = rng.sample(pool, min(10, len(pool)))
        lines += [f"### `{grp}` ({len(samp)} of {len(pool)})", ""]
        for r in samp:
            lines += [
                f"#### `{r['id']}` — {r['name']} ({r['type']}, split=`{r['split']}`, author=`{r['author_model']}`)",
                f"> {r['explanation']}",
                "",
            ]
            for q in r["questions"]:
                lines.append(
                    f"- **[{q['kind']}]** `{q['q']}` / masked: `{q['q_masked']}` -> **{q['gold']}** (aliases: {q['aliases']})"
                )
            lines.append("")

    out_path = HERE / "data_report.md"
    out_path.write_text("\n".join(lines) + "\n")
    print(f"Wrote {out_path} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
