#!/usr/bin/env python3
"""Generate Qwen3-4B explanations for ALL kept entities (Step 4a).

Per SPEC.md + Amendments:
- Real entities: Qwen writes from its own knowledge.
- Invented entities: Qwen writes from the fact sheet.
- At most 40 words, common concepts only.
- Saves every raw prompt, response, and word count to raw/qwen_explanations.jsonl.

Usage:
  .venv/bin/python experiments/concept_gap/generate_explanations.py
  .venv/bin/python experiments/concept_gap/generate_explanations.py --limit 5
"""

from __future__ import annotations

import argparse
import gc
import json
import re
import time
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
RAW_DIR = HERE / "raw"
RAW_DIR.mkdir(parents=True, exist_ok=True)

INPUT_PATH = RAW_DIR / "entities_step3.jsonl"
OUTPUT_PATH = RAW_DIR / "qwen_explanations.jsonl"
LOCK_DIR = HERE / ".gpu.lock"
SENDER_ID = "Qwen/Qwen3-4B-Instruct-2507"

SYSTEM_MSG = (
    "You write concise, accurate, plain-English explanations using only common concepts. "
    "Output only the explanation sentence(s), with no preamble, no quotes, and no bullet points."
)


class GpuLock:
    def __init__(self, path: Path) -> None:
        self.path = path
        self.acquired = False

    def __enter__(self) -> "GpuLock":
        try:
            self.path.mkdir(exist_ok=False)
            self.acquired = True
        except FileExistsError:
            raise RuntimeError(f"GPU lock already exists at {self.path}.")
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        if self.acquired:
            try:
                self.path.rmdir()
            except OSError:
                pass


def load_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open() as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    with path.open("w") as fh:
        for r in rows:
            fh.write(json.dumps(r, ensure_ascii=False) + "\n")


def clean_explanation(text: str) -> str:
    text = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    text = " ".join(text.strip().split())
    text = text.strip("\"'`")
    return text


def trim_to_40_words(text: str) -> str:
    words = text.split()
    if len(words) <= 40:
        return text
    # Try cutting at the last sentence boundary within 40 words
    chunk = " ".join(words[:40])
    m = re.search(r"^(.*[.!?])", chunk)
    if m and len(m.group(1).split()) >= 12:
        return m.group(1).strip()
    return chunk.rstrip(",;:") + "."


def format_chat(tokenizer: Any, user_msg: str, system_msg: str) -> str:
    messages = [
        {"role": "system", "content": system_msg},
        {"role": "user", "content": user_msg},
    ]
    try:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
    except TypeError:
        return tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )


def singular_type(t: str) -> str:
    mapping = {
        "people": "person",
        "places": "place",
        "films": "film",
        "books": "book",
        "companies": "company",
        "species": "species",
        "events": "historical event",
    }
    return mapping.get(t, t)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    from mlx_lm import generate, load as mlx_load
    from mlx_lm.sample_utils import make_sampler

    entities = load_jsonl(INPUT_PATH)
    if args.limit is not None:
        entities = entities[: args.limit]

    print(f"[explain] Generating Qwen explanations for {len(entities)} entities...", flush=True)
    with GpuLock(LOCK_DIR):
        t0 = time.time()
        model, tokenizer = mlx_load(SENDER_ID)
        sampler = make_sampler(temp=0.0)
        print(f"[explain] Loaded {SENDER_ID} in {time.time() - t0:.1f}s", flush=True)

        rows: list[dict[str, Any]] = []
        over_40 = 0
        for idx, ent in enumerate(entities, 1):
            tlabel = singular_type(ent["type"])
            if ent.get("is_invented"):
                user_msg = (
                    f"Using ONLY the fact sheet below, write a factual explanation of {ent['name']} "
                    f"({tlabel}) in 2 short sentences (at most 35 words). Use simple, common concepts. "
                    f"Do NOT call it fictional or made-up, and do NOT add any facts not in the sheet.\n\n"
                    f"Fact sheet: {ent['fact_sheet']}"
                )
            else:
                user_msg = (
                    f"Write a factual explanation of {ent['name']} ({tlabel}) in 2 short sentences "
                    f"(at most 35 words). Use only simple, common concepts so someone who has never "
                    f"heard of it understands what it is and 2-3 key facts about it."
                )

            prompt = format_chat(tokenizer, user_msg, SYSTEM_MSG)
            raw = generate(model, tokenizer, prompt=prompt, max_tokens=72, sampler=sampler, verbose=False)
            exp = clean_explanation(raw)
            raw_wc = len(exp.split())
            if raw_wc > 40:
                over_40 += 1
                exp = trim_to_40_words(exp)
            wc = len(exp.split())

            rows.append({
                "id": ent["id"],
                "name": ent["name"],
                "type": ent["type"],
                "group": ent["group"],
                "split": ent["split"],
                "is_invented": bool(ent.get("is_invented")),
                "prompt": prompt,
                "raw_response": raw,
                "explanation": exp,
                "raw_word_count": raw_wc,
                "word_count": wc,
                "trimmed": raw_wc > 40,
            })

            if idx % 20 == 0 or idx == len(entities):
                print(
                    f"[explain] {idx}/{len(entities)} | trimmed={over_40} | elapsed={time.time() - t0:.1f}s",
                    flush=True,
                )

        del model
        gc.collect()
        try:
            import mlx.core as mx

            mx.clear_cache()
        except Exception:
            pass

    out_path = OUTPUT_PATH if args.limit is None else RAW_DIR / "qwen_explanations_smoke.jsonl"
    write_jsonl(out_path, rows)
    print(f"[explain] Saved {len(rows)} explanations to {out_path} (trimmed={over_40})", flush=True)


if __name__ == "__main__":
    main()
