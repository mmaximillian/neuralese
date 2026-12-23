#!/usr/bin/env python3
"""Amendment 12b explanation generator for ALL kept entities in entities_amend13.jsonl.

- phi_unknown: Gemma 4 26B writes the explanation (at most 40 words, common concepts only).
- both:        Qwen 3-4B writes the explanation from its own knowledge (at most 40 words).
- invented:    Qwen 3-4B writes the explanation from the fact sheet (at most 40 words, not 'fictional').

Saves every raw prompt, response, and word count to raw/explanations_a13.jsonl.
"""
from __future__ import annotations

import argparse
import gc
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

INPUT_PATH = RAW_DIR / "entities_amend13.jsonl"
OUTPUT_PATH = RAW_DIR / "explanations_a13.jsonl"

SYSTEM_MSG = (
    "You write concise, accurate, plain-English explanations using only common concepts. "
    "Output only the explanation sentence(s), with no preamble, no quotes, and no bullet points."
)


def clean_exp(text: str) -> str:
    text = be.strip_thinking(text)
    text = " ".join(text.strip().split())
    return text.strip("\"'`")


def trim_40(text: str) -> str:
    words = text.split()
    if len(words) <= 40:
        return text
    chunk = " ".join(words[:40])
    m = re.search(r"^(.*[.!?])", chunk)
    if m and len(m.group(1).split()) >= 12:
        return m.group(1).strip()
    return chunk.rstrip(",;:") + "."


def singular(t: str) -> str:
    return {
        "people": "person",
        "places": "place",
        "films": "film",
        "books": "book",
        "companies": "company",
        "species": "species",
        "events": "historical event",
    }.get(t, t)


def make_user_prompt(ent: dict[str, Any]) -> str:
    tl = singular(ent["type"])
    if ent["group"] == "invented":
        return (
            f"Using ONLY the fact sheet below, write a factual explanation of {ent['name']} ({tl}) "
            f"in 2 short sentences (at most 35 words). Use simple, common concepts. "
            f"Do NOT call it fictional or made-up, and do NOT add new facts.\n\n"
            f"Fact sheet: {ent['fact_sheet']}"
        )
    return (
        f"Write a factual explanation of {ent['name']} ({tl}) in 2 short sentences "
        f"(at most 35 words). Use only simple, common concepts so someone who has never "
        f"heard of it understands what it is and 2-3 clear facts about it."
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None)
    args = parser.parse_args()

    from mlx_lm import generate, load as mlx_load
    from mlx_lm.sample_utils import make_sampler

    entities = be.load_jsonl(INPUT_PATH)
    if args.limit is not None:
        entities = entities[: args.limit]

    phi_unk = [e for e in entities if e["group"] == "phi_unknown"]
    qwen_ents = [e for e in entities if e["group"] in ("both", "invented")]
    print(f"[exp-a13] Total={len(entities)} | Gemma(phi_unknown)={len(phi_unk)} | Qwen(both+invented)={len(qwen_ents)}", flush=True)

    out_map: dict[str, dict[str, Any]] = {}
    sampler = make_sampler(temp=0.0)

    # 1) Gemma for phi_unknown
    if phi_unk:
        with be.GpuLock(be.LOCK_DIR):
            t0 = time.time()
            gm, gt = mlx_load(be.GEMMA_PATH)
            trimmed = 0
            for idx, ent in enumerate(phi_unk, 1):
                u = make_user_prompt(ent)
                p = be.format_chat(gt, u, system_msg=SYSTEM_MSG)
                raw = generate(gm, gt, prompt=p, max_tokens=80, sampler=sampler, verbose=False)
                exp = clean_exp(raw)
                rwc = len(exp.split())
                if rwc > 40:
                    trimmed += 1
                    exp = trim_40(exp)
                out_map[ent["id"]] = {
                    "id": ent["id"],
                    "name": ent["name"],
                    "group": ent["group"],
                    "author_model": "gemma-4-26B",
                    "prompt": p,
                    "raw_response": raw,
                    "explanation": exp,
                    "raw_word_count": rwc,
                    "word_count": len(exp.split()),
                    "trimmed": rwc > 40,
                }
                if idx % 15 == 0 or idx == len(phi_unk):
                    print(f"[exp-gemma] {idx}/{len(phi_unk)} | trimmed={trimmed} | {time.time()-t0:.1f}s", flush=True)
            del gm
            be.clear_mlx()

    # 2) Qwen for both + invented
    if qwen_ents:
        with be.GpuLock(be.LOCK_DIR):
            t0 = time.time()
            qm, qt = mlx_load(be.SENDER_ID)
            trimmed = 0
            for idx, ent in enumerate(qwen_ents, 1):
                u = make_user_prompt(ent)
                p = be.format_chat(qt, u, system_msg=SYSTEM_MSG)
                raw = generate(qm, qt, prompt=p, max_tokens=80, sampler=sampler, verbose=False)
                exp = clean_exp(raw)
                rwc = len(exp.split())
                if rwc > 40:
                    trimmed += 1
                    exp = trim_40(exp)
                out_map[ent["id"]] = {
                    "id": ent["id"],
                    "name": ent["name"],
                    "group": ent["group"],
                    "author_model": "qwen3-4B",
                    "prompt": p,
                    "raw_response": raw,
                    "explanation": exp,
                    "raw_word_count": rwc,
                    "word_count": len(exp.split()),
                    "trimmed": rwc > 40,
                }
                if idx % 20 == 0 or idx == len(qwen_ents):
                    print(f"[exp-qwen] {idx}/{len(qwen_ents)} | trimmed={trimmed} | {time.time()-t0:.1f}s", flush=True)
            del qm
            be.clear_mlx()

    rows = [out_map[e["id"]] for e in entities if e["id"] in out_map]
    out_p = OUTPUT_PATH if args.limit is None else RAW_DIR / "explanations_a13_smoke.jsonl"
    be.write_jsonl(out_p, rows)
    print(f"[exp-a13] Saved {len(rows)} explanations to {out_p}", flush=True)


if __name__ == "__main__":
    main()
