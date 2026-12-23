"""Prepare strictly disjoint calibration sentences and held-out test sets for Exp A.

Outputs (under experiments/stranger/data/):
  - calibration_en.json: 5,000 train sentences + 500 cal_val sentences (for Ridge lambda selection)
  - test_set.json: 50 held-out Blind Q&A items + 20 held-out Recon passages + Oakridge/Voyager sidebars

Programmatically verifies ZERO shared article titles and ZERO shared 8-grams between
all calibration sentences and all held-out test passages.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import random
import re

from datasets import load_dataset

OUT_DIR = Path(__file__).resolve().parent / "data"

OAKRIDGE_PASSAGE = (
    "Oakridge Prep has two seats remaining for the Fall 2027 cohort. "
    "Base tuition is $14,800 per year, with a 16% sibling discount bringing "
    "net tuition to $12,432. Tours are available Tuesday at 2:00 PM."
)
OAKRIDGE_QUESTION = "What is the net tuition after the sibling discount, and when are tours available?"

VOYAGER_PASSAGE = (
    "In 1977, Voyager 1 launched carrying a 12-inch gold-plated copper phonograph record "
    "curated by Carl Sagan's committee. It encodes greetings in 55 languages, 90 minutes "
    "of music including Bach and Blind Willie Johnson, and 115 analog images designed to "
    "outlast human civilization by a billion years."
)


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+", text.strip())
    return [p.strip() for p in parts if p.strip()]


def _ngrams(text: str, n: int = 8) -> set[tuple[str, ...]]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    if len(words) < n:
        return set()
    return {tuple(words[i : i + n]) for i in range(len(words) - n + 1)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare strictly disjoint Exp A datasets")
    parser.add_argument("--n-cal", type=int, default=5000)
    parser.add_argument("--n-cal-val", type=int, default=500)
    parser.add_argument("--n-test-qa", type=int, default=50)
    parser.add_argument("--n-test-recon", type=int, default=20)
    parser.add_argument("--cal-seed", type=int, default=2026)
    parser.add_argument("--test-seed", type=int, default=42)
    args = parser.parse_args()

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    ds_train = load_dataset("rajpurkar/squad", split="train")
    ds_val = load_dataset("rajpurkar/squad", split="validation")

    # 1) Build held-out test set first from SQuAD validation split (seed=42)
    rng_test = random.Random(args.test_seed)
    val_indices = list(range(len(ds_val)))
    rng_test.shuffle(val_indices)

    test_qa: list[dict] = []
    test_recon: list[dict] = []
    seen_qa_contexts: set[str] = set()
    seen_recon_contexts: set[str] = set()
    test_titles: set[str] = set()
    test_8grams: set[tuple[str, ...]] = set()

    for idx in val_indices:
        if len(test_qa) >= args.n_test_qa and len(test_recon) >= args.n_test_recon:
            break
        row = ds_val[idx]
        passage = row["context"].strip()
        w_cnt = len(passage.split())
        if w_cnt < 25 or w_cnt > 95:
            continue
        title = row.get("title", "").strip().lower()
        answers = row["answers"]["text"]

        if answers and len(test_qa) < args.n_test_qa and passage not in seen_qa_contexts:
            ans = answers[0].strip()
            if ans:
                seen_qa_contexts.add(passage)
                test_titles.add(title)
                test_8grams.update(_ngrams(passage, 8))
                test_qa.append({
                    "id": f"qa_{len(test_qa):03d}",
                    "title": row.get("title", ""),
                    "passage": passage,
                    "question": row["question"].strip(),
                    "answer": ans,
                    "all_answers": list(dict.fromkeys(a.strip() for a in answers if a.strip())),
                })

        if len(test_recon) < args.n_test_recon and passage not in seen_recon_contexts:
            seen_recon_contexts.add(passage)
            test_titles.add(title)
            test_8grams.update(_ngrams(passage, 8))
            test_recon.append({
                "id": f"recon_{len(test_recon):03d}",
                "title": row.get("title", ""),
                "passage": passage,
            })

    test_8grams.update(_ngrams(OAKRIDGE_PASSAGE, 8))
    test_8grams.update(_ngrams(VOYAGER_PASSAGE, 8))

    # 2) Build calibration pool from SQuAD train split (single sentences, 8-24 words, 0 overlap!)
    rng_cal = random.Random(args.cal_seed)
    tr_indices = list(range(len(ds_train)))
    rng_cal.shuffle(tr_indices)

    needed = args.n_cal + args.n_cal_val
    cal_sentences: list[str] = []
    cal_titles: set[str] = set()
    seen_sent: set[str] = set()

    for idx in tr_indices:
        if len(cal_sentences) >= needed:
            break
        row = ds_train[idx]
        title = row.get("title", "").strip().lower()
        if title in test_titles:
            continue
        for sent in _split_sentences(row["context"]):
            words = sent.split()
            if len(words) < 8 or len(words) > 24:
                continue
            key = sent.lower()
            if key in seen_sent:
                continue
            if _ngrams(sent, 8) & test_8grams:
                continue
            seen_sent.add(key)
            cal_titles.add(title)
            cal_sentences.append(sent)
            if len(cal_sentences) >= needed:
                break

    assert len(cal_sentences) == needed, f"Only collected {len(cal_sentences)}/{needed} calibration sentences"

    # Explicit disjointness proof
    title_overlap = cal_titles & test_titles
    ngram_overlap = set()
    for s in cal_sentences:
        ngram_overlap.update(_ngrams(s, 8) & test_8grams)
    assert len(title_overlap) == 0, f"Title overlap detected: {title_overlap}"
    assert len(ngram_overlap) == 0, f"8-gram overlap detected: {len(ngram_overlap)}"

    cal_payload = {
        "cal_seed": args.cal_seed,
        "n_train": args.n_cal,
        "n_val": args.n_cal_val,
        "shared_titles_with_test": 0,
        "shared_8grams_with_test": 0,
        "train_sentences": cal_sentences[: args.n_cal],
        "val_sentences": cal_sentences[args.n_cal : needed],
    }
    test_payload = {
        "test_seed": args.test_seed,
        "n_qa": len(test_qa),
        "n_recon": len(test_recon),
        "qa": test_qa,
        "recon": test_recon,
        "sidebars": {
            "oakridge": {"passage": OAKRIDGE_PASSAGE, "question": OAKRIDGE_QUESTION},
            "voyager": {"passage": VOYAGER_PASSAGE},
        },
    }

    (OUT_DIR / "calibration_en.json").write_text(json.dumps(cal_payload, indent=2))
    (OUT_DIR / "test_set.json").write_text(json.dumps(test_payload, indent=2))
    print(
        f"Prepared disjoint Exp A data in {OUT_DIR}:\n"
        f"  calibration_en.json: {len(cal_payload['train_sentences'])} train + {len(cal_payload['val_sentences'])} cal_val\n"
        f"  test_set.json:       {len(test_qa)} Q&A + {len(test_recon)} Recon\n"
        f"  Disjointness proof:  0 shared titles, 0 shared 8-grams"
    )


if __name__ == "__main__":
    main()
