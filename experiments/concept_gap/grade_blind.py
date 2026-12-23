#!/usr/bin/env python3
"""Blind Gemma 4 26B grader for Q2/Q3 outputs (SPEC + Amendment 11).

Reads `q23_blind_for_gemma.jsonl` seeing ONLY `{question, gold, aliases, answer}`.
Never reads or sees arm IDs, entity IDs, groups, or splits during grading.
After grading, merges grades back into `q23_raw.jsonl` by opaque `blind_id` and
reports both alias-match accuracy, Gemma-grade accuracy, and their disagreement rate.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
import os
from pathlib import Path
import re
import time
from typing import Any, Optional

import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_GEMMA_PATH = Path(
    "/Users/guyma/.ollama/models/manifests/hf.co/HauhauCS/"
    "Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive/"
    "lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit"
)
DEFAULT_RESULTS_DIR = SCRIPT_DIR / "results"
DEFAULT_LOCK = SCRIPT_DIR / ".gpu.lock"

GRADER_SYSTEM = (
    "You are a strict, impartial factual grader. "
    "Decide whether the candidate answer correctly answers the question according to the "
    "gold answer (or any accepted alias). Reply with ONLY 'CORRECT' or 'INCORRECT'."
)


class GpuLock:
    """Advisory mkdir lock; removes only a lock created by this process."""

    def __init__(self, path: Path, enabled: bool = True) -> None:
        self.path = path
        self.enabled = enabled
        self.owned = False

    def __enter__(self) -> "GpuLock":
        if not self.enabled:
            return self
        self.path.parent.mkdir(parents=True, exist_ok=True)
        try:
            os.mkdir(self.path)
            self.owned = True
            (self.path / "owner.txt").write_text(
                f"pid={os.getpid()} script=grade_blind.py started={time.time():.0f}\n"
            )
        except FileExistsError:
            raise RuntimeError(f"GPU lock already held at {self.path}. Refusing to start Gemma.")
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.owned:
            owner_file = self.path / "owner.txt"
            if owner_file.exists():
                owner_file.unlink()
            self.path.rmdir()
            self.owned = False


def build_grader_prompt(item: dict[str, Any]) -> str:
    """Construct grader prompt from ONLY question, gold, aliases, and answer."""
    aliases = item.get("aliases") or []
    alias_str = ", ".join(str(a) for a in aliases) if aliases else "(none)"
    return (
        f"Question: {item['question']}\n"
        f"Gold answer: {item['gold']}\n"
        f"Accepted aliases: {alias_str}\n"
        f"Candidate answer: {item['answer']}\n\n"
        "Is the candidate answer correct? Reply with ONLY CORRECT or INCORRECT."
    )


def parse_grade(raw: str) -> Optional[int]:
    """Parse Gemma's reply into 1 (CORRECT), 0 (INCORRECT), or None (unparseable).

    Strips any Gemma 4 / reasoning channel prefix (`<|channel>thought...<channel|>`
    or `<think>...</think>`) before looking for CORRECT/INCORRECT.
    """
    text = raw
    if "<channel|>" in text:
        text = text.rsplit("<channel|>", 1)[-1]
    elif "</think>" in text:
        text = text.rsplit("</think>", 1)[-1]
    up = text.strip().upper()
    tokens = re.findall(r"\b(?:INCORRECT|CORRECT)\b", up)
    if not tokens:
        return None
    if tokens[0] == "INCORRECT":
        return 0
    if tokens[0] == "CORRECT":
        return 1
    return None


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for line in path.read_text().splitlines():
        s = line.strip()
        if s:
            rows.append(json.loads(s))
    return rows


def run_grading(
    blind_path: Path,
    grades_path: Path,
    model_path: Path,
    limit: Optional[int],
    max_tokens: int,
    use_lock: bool,
) -> list[dict[str, Any]]:
    blind_items = load_jsonl(blind_path)
    if limit is not None and limit > 0:
        blind_items = blind_items[:limit]

    # Strict check: verify blind input does NOT expose arm/entity/group/split
    forbidden = {"arm", "arm_name", "entity_id", "group", "split", "other_entity_id"}
    for i, item in enumerate(blind_items):
        leaked = forbidden & set(item.keys())
        if leaked:
            raise ValueError(f"{blind_path}:{i+1} leaks forbidden keys to blind grader: {sorted(leaked)}")

    print(f"Grading {len(blind_items)} blind items with Gemma: {model_path}")
    t0 = time.perf_counter()
    results: list[dict[str, Any]] = []
    with GpuLock(DEFAULT_LOCK, enabled=use_lock):
        from mlx_lm import generate, load
        from mlx_lm.sample_utils import make_sampler

        model, tokenizer = load(str(model_path))
        sampler = make_sampler(temp=0.0)

        for idx, item in enumerate(blind_items, start=1):
            user_prompt = build_grader_prompt(item)
            if hasattr(tokenizer, "apply_chat_template"):
                tmpl_kwargs: dict[str, Any] = {
                    "tokenize": False,
                    "add_generation_prompt": True,
                }
                try:
                    prompt = tokenizer.apply_chat_template(
                        [
                            {"role": "system", "content": GRADER_SYSTEM},
                            {"role": "user", "content": user_prompt},
                        ],
                        enable_thinking=False,
                        **tmpl_kwargs,
                    )
                except TypeError:
                    prompt = tokenizer.apply_chat_template(
                        [
                            {"role": "system", "content": GRADER_SYSTEM},
                            {"role": "user", "content": user_prompt},
                        ],
                        **tmpl_kwargs,
                    )
            else:
                prompt = f"{GRADER_SYSTEM}\n\n{user_prompt}\n"

            raw = generate(model, tokenizer, prompt=prompt, max_tokens=max_tokens, sampler=sampler, verbose=False)
            grade = parse_grade(raw)
            results.append({
                "blind_id": item["blind_id"],
                "gemma_grade": grade,
                "raw_response": raw.strip(),
            })
            if idx % 20 == 0 or idx == len(blind_items):
                print(f"  Graded {idx}/{len(blind_items)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    grades_path.parent.mkdir(parents=True, exist_ok=True)
    grades_path.write_text("\n".join(json.dumps(r) for r in results) + "\n")
    print(f"Wrote {len(results)} blind grades to {grades_path} in {time.perf_counter() - t0:.1f}s")
    return results


def merge_and_report(
    raw_path: Path,
    grades_path: Path,
    merged_out: Path,
    report_out: Path,
) -> dict[str, Any]:
    raw_rows = load_jsonl(raw_path)
    grade_rows = load_jsonl(grades_path)
    grade_by_id = {g["blind_id"]: g for g in grade_rows}

    merged_rows: list[dict[str, Any]] = []
    n_graded = 0
    n_unparseable = 0
    n_disagree = 0
    by_arm: dict[str, list[tuple[int, int]]] = defaultdict(list)
    by_gk_arm: dict[tuple[str, str, str], list[tuple[int, int]]] = defaultdict(list)

    for r in raw_rows:
        row = dict(r)
        g = grade_by_id.get(row["blind_id"])
        if g is not None:
            row["gemma_grade"] = g["gemma_grade"]
            row["gemma_raw_response"] = g["raw_response"]
            if g["gemma_grade"] is None:
                n_unparseable += 1
            else:
                n_graded += 1
                am = int(row["alias_match"])
                gg = int(g["gemma_grade"])
                if am != gg:
                    n_disagree += 1
                by_arm[str(row["arm"])].append((am, gg))
                by_gk_arm[(row["group"], row["kind"], str(row["arm"]))].append((am, gg))
        merged_rows.append(row)

    arm_report: dict[str, Any] = {}
    for arm_id in sorted(by_arm.keys()):
        pairs = by_arm[arm_id]
        am_vals = [p[0] for p in pairs]
        gg_vals = [p[1] for p in pairs]
        dis = [int(p[0] != p[1]) for p in pairs]
        arm_report[f"arm_{arm_id}"] = {
            "n": len(pairs),
            "alias_match_acc": round(float(np.mean(am_vals)), 4),
            "gemma_grade_acc": round(float(np.mean(gg_vals)), 4),
            "disagreement_rate": round(float(np.mean(dis)), 4),
        }

    gk_report: dict[str, Any] = {}
    for (grp, kind, arm_id), pairs in sorted(by_gk_arm.items()):
        key = f"{grp}/{kind}/arm_{arm_id}"
        gk_report[key] = {
            "n": len(pairs),
            "alias_match_acc": round(float(np.mean([p[0] for p in pairs])), 4),
            "gemma_grade_acc": round(float(np.mean([p[1] for p in pairs])), 4),
            "disagreement_rate": round(float(np.mean([int(p[0] != p[1]) for p in pairs])), 4),
        }

    report = {
        "n_total_rows": len(raw_rows),
        "n_graded": n_graded,
        "n_unparseable": n_unparseable,
        "overall_disagreement_rate": round(n_disagree / n_graded, 4) if n_graded else None,
        "by_arm": arm_report,
        "by_group_kind_arm": gk_report,
    }

    merged_out.parent.mkdir(parents=True, exist_ok=True)
    merged_out.write_text("\n".join(json.dumps(r) for r in merged_rows) + "\n")
    report_out.write_text(json.dumps(report, indent=2))
    print(
        f"Merged {n_graded}/{len(raw_rows)} grades (unparseable={n_unparseable}, "
        f"overall_disagreement={report['overall_disagreement_rate']}) -> {report_out}"
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Blind Gemma 4 26B grader for Q2/Q3")
    parser.add_argument("--results-dir", type=Path, default=DEFAULT_RESULTS_DIR)
    parser.add_argument("--model", type=Path, default=DEFAULT_GEMMA_PATH)
    parser.add_argument("--limit", type=int, default=None, help="Grade only the first N blind items")
    parser.add_argument("--max-tokens", type=int, default=256)
    parser.add_argument("--merge-only", action="store_true", help="Skip Gemma inference; merge existing grades")
    parser.add_argument("--no-lock", action="store_true", help="Do not acquire .gpu.lock")
    args = parser.parse_args()

    blind_path = args.results_dir / "q23_blind_for_gemma.jsonl"
    raw_path = args.results_dir / "q23_raw.jsonl"
    grades_path = args.results_dir / "q23_gemma_grades.jsonl"
    merged_out = args.results_dir / "q23_merged_with_gemma.jsonl"
    report_out = args.results_dir / "q23_grading_report.json"

    if not args.merge_only:
        run_grading(
            blind_path=blind_path,
            grades_path=grades_path,
            model_path=args.model,
            limit=args.limit,
            max_tokens=args.max_tokens,
            use_lock=not args.no_lock,
        )

    merge_and_report(
        raw_path=raw_path,
        grades_path=grades_path,
        merged_out=merged_out,
        report_out=report_out,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
