"""Phase 3C: 10-Hop Cross-Model Neuralese Telephone (Qwen3-4B <-> Phi-4-mini).

Compares 10 alternating cross-vendor hops (Qwen3 -> Phi-4 -> Qwen3 -> ...):
  Track 1 (English Telephone):
    Alternating Phi-4 and Qwen3 relay the message in natural language (greedy, temp=0).
  Track 2 (Neuralese Telephone, s=1):
    ZERO English between hops! Hop 0 encodes text into Phi-4 embedding space via
    Forward Bridge (Qwen3->Phi-4); odd hops pass the continuous packet directly
    through Phi-4's transformer layers + Reverse Bridge (Phi-4->Qwen3); even hops
    pass the continuous packet directly through Qwen3's layers + Forward Bridge.
  Track 3 (Compressed Neuralese Telephone, s=2):
    Same 10-hop zero-English relay after 2x compression at Hop 0.

At every hop h = 0..10, an external side-tap reads out the packet (NEVER fed back
into the relay) to measure:
  - Atomic key-fact retention %
  - ROUGE-L reconstruction vs. original passage
  - Cosine similarity to Hop-0 semantic embedding
  - Joint 2D PCA trajectory coordinates `(x_h, y_h)` for visualization
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time
from typing import Any

import mlx.core as mx
import numpy as np

from .bridge import rms_normalize
from .data import (
    OAKRIDGE_PASSAGE,
    VOYAGER_PASSAGE,
    WITNESS_A,
    format_sender_input,
    load_squad_mixture,
    rouge_l_f1,
)
from .models import DualModelConfig, NeuraleseSystem

ROOT_DIR = Path(__file__).resolve().parents[2]
FWD_CKPT_DEFAULT = ROOT_DIR / "checkpoints" / "phase2b_full" / "best"
REV_CKPT_DEFAULT = ROOT_DIR / "checkpoints" / "phase3_reverse_phi4_qwen3" / "best"
RESULTS_PATH = ROOT_DIR / "results" / "phase3_telephone.json"

HANDCRAFTED_PASSAGES: list[dict[str, Any]] = [
    {
        "id": "voyager_1",
        "title": "Voyager 1 Golden Record",
        "passage": VOYAGER_PASSAGE,
        "facts": ["1977", "voyager", "12", "gold", "carl sagan", "55", "90", "bach", "115", "billion"],
    },
    {
        "id": "oakridge_prep",
        "title": "Oakridge Prep Tuition Call",
        "passage": OAKRIDGE_PASSAGE,
        "facts": ["oakridge", "2027", "14,800", "16%", "12,432", "tuesday", "2:00"],
    },
    {
        "id": "witness_pier4",
        "title": "Pier 4 Witness Report",
        "passage": WITNESS_A,
        "facts": ["red", "honda", "7ktr-419", "pier 4", "9:15", "green", "briefcase", "south"],
    },
    {
        "id": "meridian_sla",
        "title": "Meridian Cloud SLA",
        "passage": (
            "Meridian Cloud guarantees 99.95% uptime across its Frankfurt and Oregon clusters "
            "for an annual fee of $82,000. Incident credits trigger after 14 minutes of downtime, "
            "and SOC 2 Type II audit reports are delivered every October."
        ),
        "facts": ["meridian", "99.95%", "frankfurt", "oregon", "82,000", "14", "soc 2", "october"],
    },
]


def fact_retention(text: str, facts: list[str]) -> float:
    low = text.lower()
    if not facts:
        return 0.0
    hits = sum(1 for f in facts if f.lower() in low)
    return hits / float(len(facts))


def semantic_embed(fwd_system: NeuraleseSystem, text: str) -> np.ndarray:
    """Mean normalized hidden state from frozen Qwen3-4B for trajectory tracking."""
    clean = text.strip() or "empty"
    ids = mx.array([fwd_system.sender_tokenizer.encode(clean, add_special_tokens=False)[:220]], dtype=mx.int32)
    _, h = fwd_system.encode_sender_states(ids)
    v = mx.mean(h[0].astype(mx.float32), axis=0)
    v = v / (mx.sqrt(mx.sum(v * v)) + 1e-8)
    mx.eval(v)
    return np.array(v, dtype=np.float32)


def pca_2d(vectors: np.ndarray) -> np.ndarray:
    """Project [N, D] vectors to 2D via exact SVD centered on row 0 (origin)."""
    centered = vectors - vectors.mean(axis=0, keepdims=True)
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    proj = centered @ vt[:2].T
    # Shift so origin (row 0) sits cleanly at (0, 0) for clear visual comparison
    proj = proj - proj[0:1, :]
    return proj.astype(np.float32)


def load_system(ckpt_dir: Path) -> NeuraleseSystem:
    cfg_raw = json.loads((ckpt_dir / "config.json").read_text())
    cfg = DualModelConfig(**cfg_raw)
    cfg.grad_checkpoint = False
    sys = NeuraleseSystem.from_pretrained(cfg)
    sys.load_trainable(ckpt_dir)
    return sys


def run_english_telephone(
    fwd: NeuraleseSystem,
    rev: NeuraleseSystem,
    passage: str,
    n_hops: int,
) -> list[str]:
    """10-hop natural-language relay alternating Phi-4 (odd) and Qwen3 (even)."""
    history = [passage]
    cur = passage
    relay_prompt = (
        "Relay the message above to the next agent in your own words in 1-2 concise sentences, "
        "preserving all important details."
    )
    for hop in range(1, n_hops + 1):
        # Odd hop: Phi-4 relays (fwd.receiver is Phi-4). Even hop: Qwen3 relays (rev.receiver is Qwen3).
        active_sys = fwd if (hop % 2 == 1) else rev
        cur = active_sys.generate_from_soft_tokens(
            None,
            prompt_text=relay_prompt,
            max_tokens=110,
            temperature=0.0,
            use_chat_template=True,
            english_passage=cur,
        ).strip()
        history.append(cur)
    return history


def run_neuralese_telephone(
    fwd: NeuraleseSystem,
    rev: NeuraleseSystem,
    passage: str,
    n_hops: int,
    initial_stride: int = 1,
) -> tuple[list[str], int]:
    """10-hop ZERO-ENGLISH continuous latent relay alternating Qwen3 <-> Phi-4.

    Hop 0: Qwen3 reads original text -> Forward Bridge -> P_0 (Phi-4 embedding space).
    Hop 1, 3, 5, 7, 9: Phi-4 runs directly on P_{h-1} -> Reverse Bridge -> P_h (Qwen3 space).
    Hop 2, 4, 6, 8, 10: Qwen3 runs directly on P_{h-1} -> Forward Bridge -> P_h (Phi-4 space).

    At each hop, an external observer side-taps `P_h` to English for measurement ONLY;
    decoded text is never fed back into the relay.
    """
    recon_prompt = "Reconstruct the passage stored in memory above accurately."
    ids = mx.array([fwd.sender_tokenizer.encode(format_sender_input(passage), add_special_tokens=False)], dtype=mx.int32)
    packet, _ = fwd.encode_packet(ids, stride=initial_stride)
    packet = rms_normalize(packet) * fwd.bridge.receiver_embed_rms
    mx.eval(packet)
    n_vecs = int(packet.shape[1])

    # Side-tap Hop 0 (packet lives in Phi-4 space -> fwd.receiver decodes it)
    tap0 = fwd.generate_from_soft_tokens(
        packet,
        prompt_text=recon_prompt,
        max_tokens=110,
        temperature=0.0,
        use_chat_template=True,
    ).strip()
    taps = [tap0]

    for hop in range(1, n_hops + 1):
        if hop % 2 == 1:
            # Odd hop: packet is in Phi-4 space -> Phi-4 thinks -> Reverse Bridge -> Qwen3 space
            packet, _ = rev.encode_packet_from_embeddings(packet, stride=1)
            packet = rms_normalize(packet) * rev.bridge.receiver_embed_rms
            mx.eval(packet)
            tap = rev.generate_from_soft_tokens(
                packet,
                prompt_text=recon_prompt,
                max_tokens=110,
                temperature=0.0,
                use_chat_template=True,
            ).strip()
        else:
            # Even hop: packet is in Qwen3 space -> Qwen3 thinks -> Forward Bridge -> Phi-4 space
            packet, _ = fwd.encode_packet_from_embeddings(packet, stride=1)
            packet = rms_normalize(packet) * fwd.bridge.receiver_embed_rms
            mx.eval(packet)
            tap = fwd.generate_from_soft_tokens(
                packet,
                prompt_text=recon_prompt,
                max_tokens=110,
                temperature=0.0,
                use_chat_template=True,
            ).strip()
        taps.append(tap)

    return taps, n_vecs


def main() -> None:
    parser = argparse.ArgumentParser(description="Phase 3C: 10-Hop Cross-Model Neuralese Telephone")
    parser.add_argument("--fwd-ckpt", type=Path, default=FWD_CKPT_DEFAULT)
    parser.add_argument("--rev-ckpt", type=Path, default=REV_CKPT_DEFAULT)
    parser.add_argument("--hops", type=int, default=10)
    parser.add_argument("--n-squad", type=int, default=4)
    parser.add_argument("--out", type=Path, default=RESULTS_PATH)
    args = parser.parse_args()

    print("=" * 80)
    print("PHASE 3C · 10-HOP CROSS-MODEL NEURALESE TELEPHONE (Qwen3-4B <-> Phi-4-mini)")
    print("=" * 80)
    t0 = time.perf_counter()

    fwd = load_system(args.fwd_ckpt)
    rev = load_system(args.rev_ckpt)
    print(f"Loaded Forward (Qwen3->Phi-4) & Reverse (Phi-4->Qwen3) bridges in {time.perf_counter() - t0:.1f}s")

    # Build evaluation corpus: 4 handcrafted fact-dense passages + N held-out SQuAD validation passages
    corpus = list(HANDCRAFTED_PASSAGES)
    if args.n_squad > 0:
        _, val_qa, _ = load_squad_mixture(
            fwd.sender_tokenizer, n_train_qa=10, n_train_recon=10, n_val_qa=30, n_val_recon=5, max_passage_tokens=90
        )
        seen = set()
        added = 0
        for s in val_qa:
            if s.passage in seen:
                continue
            seen.add(s.passage)
            # Extract ground-truth answer + distinctive capitalized/numeric tokens as atomic facts
            ans_words = [w.strip(".,;:()\"'") for w in s.target.split() if len(w.strip(".,;:()\"'")) >= 3]
            extra_nums = [w.strip(".,;:()\"'") for w in s.passage.split() if any(c.isdigit() for c in w)][:4]
            facts = list(dict.fromkeys(ans_words + extra_nums)) or [s.target]
            corpus.append({
                "id": f"squad_val_{added + 1}",
                "title": f"Held-Out SQuAD #{added + 1}",
                "passage": s.passage,
                "facts": facts,
                "question": s.prompt,
                "answer": s.target,
            })
            added += 1
            if added >= args.n_squad:
                break

    per_passage: list[dict[str, Any]] = []
    agg = {
        track: {
            "rouge_l": [[] for _ in range(args.hops + 1)],
            "fact_retention": [[] for _ in range(args.hops + 1)],
            "cos_to_origin": [[] for _ in range(args.hops + 1)],
        }
        for track in ("english", "neuralese_s1", "neuralese_s2")
    }

    for item in corpus:
        p0 = item["passage"]
        facts = item["facts"]
        print(f"\n--- [{item['id']}] {item['title']} ({len(facts)} key facts) ---", flush=True)

        eng_hops = run_english_telephone(fwd, rev, p0, args.hops)
        n1_hops, n1_vecs = run_neuralese_telephone(fwd, rev, p0, args.hops, initial_stride=1)
        n2_hops, n2_vecs = run_neuralese_telephone(fwd, rev, p0, args.hops, initial_stride=2)

        # Embed origin + all 3 tracks jointly for clean 2D PCA trajectory
        v_origin = semantic_embed(fwd, p0)
        vecs_eng = [semantic_embed(fwd, txt) for txt in eng_hops]
        vecs_n1 = [semantic_embed(fwd, txt) for txt in n1_hops]
        vecs_n2 = [semantic_embed(fwd, txt) for txt in n2_hops]

        all_vecs = np.stack([v_origin] + vecs_eng + vecs_n1 + vecs_n2, axis=0)
        coords = pca_2d(all_vecs)
        h_len = args.hops + 1
        c_eng = coords[1 : 1 + h_len]
        c_n1 = coords[1 + h_len : 1 + 2 * h_len]
        c_n2 = coords[1 + 2 * h_len : 1 + 3 * h_len]

        track_payload: dict[str, Any] = {}
        for tname, texts, vecs, xy in [
            ("english", eng_hops, vecs_eng, c_eng),
            ("neuralese_s1", n1_hops, vecs_n1, c_n1),
            ("neuralese_s2", n2_hops, vecs_n2, c_n2),
        ]:
            rows = []
            for h in range(h_len):
                rl = rouge_l_f1(texts[h], p0)
                fr = fact_retention(texts[h], facts)
                cos0 = float(np.dot(vecs[h], v_origin))
                agg[tname]["rouge_l"][h].append(rl)
                agg[tname]["fact_retention"][h].append(fr)
                agg[tname]["cos_to_origin"][h].append(cos0)
                rows.append({
                    "hop": h,
                    "speaker": "Origin" if h == 0 else ("Phi-4" if h % 2 == 1 else "Qwen3"),
                    "rouge_l": round(rl, 4),
                    "fact_retention": round(fr, 4),
                    "cos_to_origin": round(cos0, 4),
                    "pca_x": round(float(xy[h, 0]), 4),
                    "pca_y": round(float(xy[h, 1]), 4),
                    "text": texts[h],
                })
            track_payload[tname] = rows
            print(
                f"  {tname:13s} | Hop 0 -> 5 -> {args.hops}: "
                f"Facts {rows[0]['fact_retention']*100:4.0f}% -> {rows[min(5, args.hops)]['fact_retention']*100:4.0f}% -> {rows[-1]['fact_retention']*100:4.0f}% | "
                f"ROUGE-L {rows[0]['rouge_l']:.2f} -> {rows[min(5, args.hops)]['rouge_l']:.2f} -> {rows[-1]['rouge_l']:.2f} | "
                f"Cos0 {rows[-1]['cos_to_origin']:.3f}",
                flush=True,
            )

        per_passage.append({
            "id": item["id"],
            "title": item["title"],
            "passage": p0,
            "facts": facts,
            "n_vecs_s1": n1_vecs,
            "n_vecs_s2": n2_vecs,
            "tracks": track_payload,
        })

    # Compute mean curves across all passages
    summary: dict[str, list[dict[str, Any]]] = {}
    print("\n" + "=" * 80)
    print("MEAN 10-HOP TELEPHONE CURVES ACROSS ALL PASSAGES")
    print("=" * 80)
    for tname in ("english", "neuralese_s1", "neuralese_s2"):
        curve = []
        for h in range(args.hops + 1):
            curve.append({
                "hop": h,
                "rouge_l": round(float(np.mean(agg[tname]["rouge_l"][h])), 4),
                "fact_retention": round(float(np.mean(agg[tname]["fact_retention"][h])), 4),
                "cos_to_origin": round(float(np.mean(agg[tname]["cos_to_origin"][h])), 4),
            })
        summary[tname] = curve
        print(
            f"  {tname:13s} | "
            f"Hop 0 (Facts={curve[0]['fact_retention']*100:5.1f}%, RL={curve[0]['rouge_l']:.3f}) -> "
            f"Hop 5 (Facts={curve[min(5, args.hops)]['fact_retention']*100:5.1f}%, RL={curve[min(5, args.hops)]['rouge_l']:.3f}) -> "
            f"Hop {args.hops} (Facts={curve[-1]['fact_retention']*100:5.1f}%, RL={curve[-1]['rouge_l']:.3f}, Cos0={curve[-1]['cos_to_origin']:.3f})"
        )

    payload = {
        "fwd_ckpt": str(args.fwd_ckpt),
        "rev_ckpt": str(args.rev_ckpt),
        "n_hops": args.hops,
        "n_passages": len(per_passage),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "summary": summary,
        "passages": per_passage,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(payload, indent=2))
    print(f"\nSaved 10-Hop Telephone results to {args.out} ({payload['elapsed_s']}s total).")


if __name__ == "__main__":
    main()
