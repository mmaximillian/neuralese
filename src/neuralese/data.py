"""Datasets and evaluation metrics for Glass-Box Neuralese training.

Loads ungated `rajpurkar/squad` to construct a balanced multi-task mixture:
- 50% Blind Factual Q&A (sender reads passage; receiver sees ONLY latent tokens + question)
- 50% Passage Reconstruction (dense token-level supervision to pack full semantics into [PING]s)

Also provides held-out litmus tests (Oakridge Prep tuition call + Voyager 1 Platonic Dial)
and lightweight token-F1 / ROUGE-L evaluators.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import random
import re
from typing import Any, Literal

from datasets import load_dataset

TaskType = Literal["qa", "recon", "blend_superpose", "blend_delta", "blend_contra"]

WITNESS_A = (
    "I saw a dark red Honda Accord with license plate 7KTR-419 pull up near Pier 4 at 9:15 PM. "
    "A tall man in a green jacket loaded a silver briefcase into the trunk and drove south."
)
WITNESS_B = (
    "Dashcam footage logged the red Honda Accord (7KTR-419) crossing the North Bay Bridge "
    "tollbooth 12 miles north at 9:18 PM. The solo driver wore a green jacket and paid cash in lane 3."
)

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


@dataclass
class NeuraleseSample:
    task: TaskType
    passage: str
    prompt: str
    target: str
    passage_b: str = ""
    blend_k: int = 24


def format_sender_input(passage: str) -> str:
    """Pass raw passage text into the frozen sender so every token state is clean content."""
    return passage.strip()


def build_chat_parts(receiver_tokenizer: Any, prompt: str) -> tuple[list[int], list[int], int]:
    """Split receiver chat template around the latent memory slot.

    Produces:
      prefix_ids: `<|user|>` (or equivalent opening user header)
      suffix_ids: `\\n{prompt}<|end|><|assistant|>`
      stop_id:    token ID for `<|end|>` (falls back to `eos_token_id`)
    """
    marker = "<<<NEURALESE_SLOT>>>"
    rendered = receiver_tokenizer.apply_chat_template(
        [{"role": "user", "content": f"{marker}\n{prompt}"}],
        tokenize=False,
        add_generation_prompt=True,
    )
    prefix_str, suffix_str = rendered.split(marker, 1)
    prefix_ids = receiver_tokenizer.encode(prefix_str, add_special_tokens=False)
    suffix_ids = receiver_tokenizer.encode(suffix_str, add_special_tokens=False)

    # Prefer assistant turn-end token (`<|end|>`) if present in vocab.
    end_ids = receiver_tokenizer.encode("<|end|>", add_special_tokens=False)
    if len(end_ids) == 1:
        stop_id = int(end_ids[0])
    else:
        eos = getattr(receiver_tokenizer, "eos_token_id", 0)
        stop_id = int(eos[0] if isinstance(eos, (list, tuple)) else eos)

    return prefix_ids, suffix_ids, stop_id


def load_squad_mixture(
    sender_tokenizer: Any,
    n_train_qa: int = 1200,
    n_train_recon: int = 1200,
    n_val_qa: int = 60,
    n_val_recon: int = 20,
    max_passage_tokens: int = 180,
    seed: int = 42,
) -> tuple[list[NeuraleseSample], list[NeuraleseSample], list[NeuraleseSample]]:
    """Build train mixture, held-out blind Q&A val set, and held-out recon val set."""
    rng = random.Random(seed)
    ds_train = load_dataset("rajpurkar/squad", split="train")
    ds_val = load_dataset("rajpurkar/squad", split="validation")

    def _collect(split: Any, max_qa: int, max_recon: int) -> tuple[list[NeuraleseSample], list[NeuraleseSample]]:
        indices = list(range(len(split)))
        rng.shuffle(indices)
        qa_samples: list[NeuraleseSample] = []
        recon_samples: list[NeuraleseSample] = []
        seen_passages: set[str] = set()

        for idx in indices:
            if len(qa_samples) >= max_qa and len(recon_samples) >= max_recon:
                break
            row = split[idx]
            passage = row["context"].strip()
            tok_len = len(sender_tokenizer.encode(passage, add_special_tokens=False))
            if tok_len < 30 or tok_len > max_passage_tokens:
                continue

            answers = row["answers"]["text"]
            if answers and len(qa_samples) < max_qa:
                ans = answers[0].strip()
                if ans:
                    qa_samples.append(
                        NeuraleseSample(
                            task="qa",
                            passage=passage,
                            prompt=f"Answer concisely based on the memory above.\nQuestion: {row['question'].strip()}",
                            target=ans,
                        )
                    )

            if passage not in seen_passages and len(recon_samples) < max_recon:
                seen_passages.add(passage)
                recon_samples.append(
                    NeuraleseSample(
                        task="recon",
                        passage=passage,
                        prompt="Reconstruct the passage stored in memory above accurately.",
                        target=passage,
                    )
                )

        return qa_samples, recon_samples

    train_qa, train_recon = _collect(ds_train, n_train_qa, n_train_recon)
    val_qa, val_recon = _collect(ds_val, n_val_qa, n_val_recon)

    train_all = train_qa + train_recon
    rng.shuffle(train_all)
    return train_all, val_qa, val_recon


def _make_synthetic_contradictions(n: int, rng: random.Random) -> list[NeuraleseSample]:
    """Generate diverse witness/contract/schedule contradiction pairs for α+β training."""
    vehicles = [
        ("silver Toyota Camry", "4MNP-821"), ("black Ford F-150", "9BZT-304"),
        ("blue Subaru Outback", "2KLP-772"), ("white Honda Civic", "6RQX-115"),
        ("green Volvo XC60", "8WVN-509"), ("gray Tesla Model 3", "3JHC-640"),
        ("maroon Mazda CX-5", "5DFG-288"), ("navy BMW X3", "7TYR-931"),
    ]
    places_a = ["Harbor Pier 2", "Oak Street Station", "Westside Depot", "Mercer Plaza", "Union Terminal", "Cedar Park"]
    places_b = ["North Ridge Bridge", "Airport Tollbooth", "Summit Overpass", "Eastbrook Tunnel", "Highland Gate", "Bayview Ferry"]
    clothes = ["yellow raincoat", "navy hoodie", "tan trench coat", "red baseball cap", "black leather jacket", "gray fleece"]
    items = ["aluminum suitcase", "blue duffel bag", "locked pelican case", "brown parcel box", "canvas satchel"]
    orgs = ["Apex Bio", "Vanguard Logistics", "Crestview Academy", "Helios Solar", "Northstar Clinic", "Meridian Freight"]
    roles = ["CFO", "operations lead", "admissions director", "dispatch manager", "procurement officer"]

    out: list[NeuraleseSample] = []
    for i in range(n):
        kind = i % 3
        if kind == 0:
            veh, plate = rng.choice(vehicles)
            pa, pb = rng.choice(places_a), rng.choice(places_b)
            hr = rng.randint(7, 11)
            m1 = rng.randint(10, 45)
            m2 = m1 + rng.randint(2, 4)
            miles = rng.randint(10, 22)
            cloth = rng.choice(clothes)
            item = rng.choice(items)
            pass_a = (
                f"Witness A reported a {veh} (plate {plate}) stopped at {pa} at {hr}:{m1:02d} PM. "
                f"A driver in a {cloth} placed a {item} in the trunk."
            )
            pass_b = (
                f"Camera logs recorded the {veh} ({plate}) passing {pb}, {miles} miles away, at {hr}:{m2:02d} PM. "
                f"The driver wore a {cloth} and paid cash."
            )
            out.append(
                NeuraleseSample(
                    task="blend_contra",
                    passage=pass_a,
                    passage_b=pass_b,
                    prompt="Answer concisely based on the memory above.\nQuestion: Identify any contradiction or impossibility between the two accounts.",
                    target=(
                        f"Timeline impossibility for the {veh} ({plate}): reported at {pa} at {hr}:{m1:02d} PM "
                        f"and {miles} miles away at {pb} just {m2 - m1} minutes later ({hr}:{m2:02d} PM)."
                    ),
                    blend_k=24,
                )
            )
        elif kind == 1:
            org = rng.choice(orgs)
            role = rng.choice(roles)
            p1 = rng.randint(8, 25) * 1000
            p2 = p1 + rng.randint(4, 12) * 1000
            day1, day2 = rng.sample(["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"], 2)
            pass_a = f"Memo A from the {org} {role} states the approved contract price is ${p1:,} with final delivery scheduled for {day1}."
            pass_b = f"Memo B for {org} lists a binding invoice of ${p2:,} and explicitly states delivery was moved to {day2}."
            out.append(
                NeuraleseSample(
                    task="blend_contra",
                    passage=pass_a,
                    passage_b=pass_b,
                    prompt="Answer concisely based on the memory above.\nQuestion: What conflicts exist between the two memos?",
                    target=f"Price and schedule conflict for {org}: Memo A cites ${p1:,} on {day1}, while Memo B cites ${p2:,} on {day2}.",
                    blend_k=24,
                )
            )
        else:
            veh, plate = rng.choice(vehicles)
            pa, pb = rng.choice(places_a), rng.choice(places_b)
            cloth = rng.choice(clothes)
            lane = rng.randint(1, 6)
            pass_a = f"Account A saw a {veh} ({plate}) parked near {pa} driven by someone in a {cloth}."
            pass_b = f"Account B confirms the {veh} ({plate}) driven by someone in a {cloth}, and adds that it crossed {pb} using express lane {lane} paying cash."
            out.append(
                NeuraleseSample(
                    task="blend_delta",
                    passage=pass_a,
                    passage_b=pass_b,
                    prompt="Answer concisely based on the memory above.\nQuestion: What new information is unique to the second account?",
                    target=f"It crossed {pb} in express lane {lane} and paid cash.",
                    blend_k=24,
                )
            )
    return out


def build_fusion_samples(
    sender_tokenizer: Any,
    n_split_superpose: int = 800,
    n_split_delta: int = 400,
    n_synthetic: int = 600,
    max_passage_tokens: int = 120,
    seed: int = 42,
) -> tuple[list[NeuraleseSample], list[NeuraleseSample]]:
    """Build real split-SQuAD + synthetic contradiction/delta fusion train & val sets."""
    rng = random.Random(seed + 99)
    ds_train = load_dataset("rajpurkar/squad", split="train")
    indices = list(range(len(ds_train)))
    rng.shuffle(indices)

    split_sup: list[NeuraleseSample] = []
    split_del: list[NeuraleseSample] = []

    for idx in indices:
        if len(split_sup) >= n_split_superpose and len(split_del) >= n_split_delta:
            break
        row = ds_train[idx]
        passage = row["context"].strip()
        tok_len = len(sender_tokenizer.encode(passage, add_special_tokens=False))
        if tok_len < 45 or tok_len > max_passage_tokens:
            continue
        # Split cleanly at a sentence boundary near the midpoint.
        sents = [s.strip() for s in re.split(r"(?<=[.!?])\s+", passage) if s.strip()]
        if len(sents) < 2:
            continue
        mid = len(sents) // 2
        part_a = " ".join(sents[:mid])
        part_b = " ".join(sents[mid:])
        if (
            len(sender_tokenizer.encode(part_a, add_special_tokens=False)) < 16
            or len(sender_tokenizer.encode(part_b, add_special_tokens=False)) < 16
        ):
            continue
        answers = row["answers"]["text"]
        if answers and len(split_sup) < n_split_superpose:
            ans = answers[0].strip()
            if ans:
                split_sup.append(
                    NeuraleseSample(
                        task="blend_superpose",
                        passage=part_a,
                        passage_b=part_b,
                        prompt=f"Answer concisely based on the memory above.\nQuestion: {row['question'].strip()}",
                        target=ans,
                        blend_k=24,
                    )
                )
        elif len(split_del) < n_split_delta:
            split_del.append(
                NeuraleseSample(
                    task="blend_delta",
                    passage=part_a,
                    passage_b=part_b,
                    prompt="Reconstruct the unique details from the second memory above.",
                    target=part_b,
                    blend_k=24,
                )
            )

    synth_all = _make_synthetic_contradictions(n_synthetic + 40, rng)
    val_fusion = synth_all[:40]
    train_fusion = split_sup + split_del + synth_all[40:]
    rng.shuffle(train_fusion)
    return train_fusion, val_fusion


def _normalize_text(s: str) -> list[str]:
    s = s.lower()
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    s = re.sub(r"[^a-z0-9\s]", " ", s)
    return s.split()


def token_f1(prediction: str, ground_truth: str) -> float:
    """Standard SQuAD token-level F1 score."""
    pred_toks = _normalize_text(prediction)
    gold_toks = _normalize_text(ground_truth)
    if not pred_toks and not gold_toks:
        return 1.0
    if not pred_toks or not gold_toks:
        return 0.0
    common = sum((Counter(pred_toks) & Counter(gold_toks)).values())
    if common == 0:
        return 0.0
    prec = common / len(pred_toks)
    rec = common / len(gold_toks)
    return 2.0 * prec * rec / (prec + rec)


def contains_answer(prediction: str, ground_truth: str) -> float:
    """1.0 if normalized ground truth appears inside normalized prediction."""
    p = " ".join(_normalize_text(prediction))
    g = " ".join(_normalize_text(ground_truth))
    return 1.0 if (g and g in p) else 0.0


def rouge_l_f1(prediction: str, reference: str) -> float:
    """Lightweight word-level ROUGE-L F1 for measuring verbatim vs. Platonic gist."""
    a = _normalize_text(prediction)
    b = _normalize_text(reference)
    if not a or not b:
        return 0.0
    # Dynamic programming LCS (O(len(a)*len(b)), fast for <=200 words).
    prev = [0] * (len(b) + 1)
    for wa in a:
        curr = [0] * (len(b) + 1)
        for j, wb in enumerate(b, 1):
            if wa == wb:
                curr[j] = prev[j - 1] + 1
            else:
                curr[j] = prev[j] if prev[j] >= curr[j - 1] else curr[j - 1]
        prev = curr
    lcs = prev[-1]
    if lcs == 0:
        return 0.0
    prec = lcs / len(a)
    rec = lcs / len(b)
    return 2.0 * prec * rec / (prec + rec)
