# Neuralese — Research & Build Plan (Path A+)

**Working Title:** *Glass-Box Neuralese: Rosetta-Anchored Cross-Model Latent Communication with Causal Wiretapping*
**Model Pair (100% Zero-Token / Ungated):** `Qwen/Qwen3-4B-Instruct-2507` (Alibaba, Apache 2.0) → `microsoft/Phi-4-mini-instruct` (Microsoft, MIT)
**Hardware:** Apple M4 Max (128 GB Unified Memory) · MLX 0.33 / `mlx-lm` 0.32

---

## 1. Phase 1 Empirical Findings (Completed)

Before scaling training, we ran six controlled experiments on held-out SQuAD validation articles (`Blind Floor = 6.7% contains / 11.4% F1`, `Full English Oracle = 73.3% contains / 41.7% F1`):

| Experiment | Training | Unseen SQuAD F1 | Unseen `contains` | Voyager 1 Recon (ROUGE-L) | Finding |
|---|---:|---:|---:|---:|---|
| Blind Floor (no passage) | 0s | 11.4% | 6.7% | 0.03 | Lower bound |
| Karpathy 4-Sample Overfit (both 4B frozen) | 40s | — | 100% (train) | 1.00 (train) | `loss: 4.45 → 0.0073`; exact verbatim transfer across strictly frozen heterogeneous models |
| Random-Init Layer-0 Perceiver (frozen) | 15m (3k ex) | 19.0% | 10.0% | 0.12 | Cold-start posterior collapse at unconditional perplexity (`~2.3`) |
| Random-Init + 32-Layer Phi-4 LoRA | 11m (1.2k ex) | 17.3% | 8.0% | 0.13 | Flatlined across `k=1..32`; ruled out frozen receiver as sole cause |
| Random-Init Flamingo 8-Layer XAttn (frozen) | 15m (800 ex) | 20.3% | 10.0% | 0.10 | Zero Step-0 spike (`‖g‖=6.0`), still cold-start limited at 800 examples |
| **Zero-SGD Rosetta Stone (`W_rosetta`, 1:1)** | **3.3s (0 steps)** | **38.9%** | **60.0%** | **0.88** | **93% of full-English F1 & 82% of accuracy with ZERO gradient steps** |
| Zero-SGD Rosetta + Surprisal Drop (`k=16`) | 3.3s (0 steps) | 13.4% | 8.0% | 0.12 | INT4 = FP16 identically, but dropping tokens breaks syntax |
| Full English Oracle Ceiling | — | **41.7%** | **73.3%** | **1.00** | Upper bound (`Phi-4` reading raw English) |

---

## 2. Chosen Architecture: Path A+ (Rosetta-Anchored Universal Wire + Multi-Layer Distillation)

Why **Path A+** beats pure KV-cache translation (*C2C/XKV*):
- **$O(N)$ universal protocol:** One canonical semantic embedding manifold instead of $N^2$ pairwise 32-layer KV translators coupled to layer/head counts.
- **Drop-in production serving:** Uses standard `inputs_embeds` supported natively by `vLLM`, `SGLang`, and `MLX`—delivering **4×–16× receiver prefill FLOP & KV-memory savings** with zero custom attention kernels.
- **Glass-Box by construction:** Because wire packets remain anchored on an aligned semantic manifold, any auditor can zero-shot wiretap (`P @ E_phi^T`), run concept probes, or causally steer (`P + λ Δv`) in ~1 ms.
- **Fast convergence via training-only multi-layer supervision:** Borrows Path B's multi-depth gradient highway *only during training* by matching frozen Phi-4's internal hidden states at **layers 8, 16, 24, and 32** between `Phi-4(English)` and `Phi-4(Neuralese)`.

```
Input Passage X (L tokens)
   ├──► Qwen3 embed_tokens(X) @ W_rosetta_weighted  ──► E_ros ∈ ℝ^(B × L × 3072)
   └──► Qwen3 hidden states (layers 24 + 36)        ──► H_qwen ∈ ℝ^(B × L × 2560)
             │
             ▼
Strided Local-Window Contextual Packer (stride s ∈ {2, 4, 8, 16})
   • Window i covers tokens [i·s .. (i+1)·s − 1]
   • Learns sharp intra-window Rosetta anchor + contextual multi-token residual Δ(H_qwen)
   • Optional INT8 / INT4 straight-through quantization
             │
             ▼
╔════════════════════════════════════════════════════════════════════════╗
║  CANONICAL GLASS-BOX WIRE: P ∈ ℝ^(B × ⌈L/s⌉ × 3072)                   ║
║  • Zero-shot Wiretap (`P @ E_phi^T`), SAE, Causal Surgery (`steer`)    ║
║  • Witness Fusion (`superpose α+β`, `SLERP`, `delta β−α`)              ║
╚════════════════════════════════════════════════════════════════════════╝
             │
             ▼
Receiver: Phi-4-mini (Layer 0 `inputs_embeds`, + optional lightweight Reading LoRA)
   • Training loss: Gold CE + Logit KL + Multi-Layer Hidden Alignment (L8, L16, L24, L32)
```

---

## 3. Phase 2–4 Roadmap

### Phase 2A — Weighted `W_rosetta` & Strided Compression Proof (Today)
1. **Weighted Closed-Form `W_rosetta`:** Upweight digits (`0–9`), currency/punctuation (`$`, `%`, `:`, `,`), and core ASCII English vocabulary 10× in Ridge regression so numbers (`$12,432`, `1977`, `55`, `115`) transfer accurately at Step 0.
2. **Strided Packer + Multi-Layer Distillation (`stride = 2` & `stride = 4` smoke test):** Verify on 64–96 token chunks that `2×` and `4×` compression cleanly preserve **45–65%+ unseen SQuAD `contains`** (breaking well above the `10%` cold-start wall!) before launching a long run.

### Phase 2B — Multi-Stride + INT4/8 + Witness Fusion Results (Completed, 50.3 min on M4 Max)
Trained `1,100 steps × 4 grad_accum = 4,400 examples` warm-started from Phase 2A across `strides = [1, 2, 4, 8, 16]`, 35% INT8/INT4 quant noise, and 2,000 Witness Fusion (`α + β` / `β − α`) pairs → `checkpoints/phase2b_full/best`:

| Compression & Precision | Blind Q&A F1 | Exact `contains` | Unseen Recon ROUGE-L | Held-Out Fusion F1 |
|---|---:|---:|---:|---:|
| `stride = 1` FP16 (1×) | **69.7%** | **64.0%** | **0.978** | — |
| `stride = 2` FP16 (2×) | **63.1%** | **48.0%** | **0.837** | — |
| `stride = 2` INT4 (2×, 4-bit) | **55.1%** | **36.0%** | **0.781** | — |
| `stride = 4` FP16 (4×) | **45.2%** | **32.0%** | **0.569** | **87.3%** |
| `stride = 4` INT4 (4×, 4-bit) | **40.5%** | **32.0%** | **0.425** | — |
| `stride = 8` FP16 (8×) | **36.8%** | **28.0%** | **0.429** | — |
| `stride = 16` FP16 (16×) | **21.0%** | **12.0%** | **0.230** | — |

- **Oakridge Prep (`stride = 1`, 0 English tokens):** `'$12,432 and Tuesday at 2:00 PM'` (exact!)
- **Voyager 1 (`stride = 8`, 10 vectors):** `ROUGE-L = 0.60` (*"In 1977, Voyager 1 launched carrying a gold-plated copper disc, curated by Carl Sagan, with greetings in 55 languages…"*).
- **Witness Fusion (`α + β`, 24 fused vectors, 0 text concat):** `Fusion F1` jumped **`4.1% → 87.3%`**, surfacing unseen timeline impossibilities directly from `normalize(α + β)`.

### Phase 3 — Glass-Box Wiretap, Causal Surgery & Bidirectional 10-Hop Relay (Completed)

#### Exp 3A · Glass-Box Linear Wiretap Probes (`results/phase3_wiretap_surgery.json`)
Closed-form Ridge probes reading **directly off the compressed wire** (zero text decoding, zero receiver pass!) evaluated on BOTH In-Distribution held-out splits and a **Zero-Overlap OOD Paraphrase Stress-Test** (unseen domains & vocabulary):

| Concept | `s=2` FP16 (ID / OOD AUROC) | `s=4` FP16 (ID / OOD AUROC) | **`s=4` INT4 (16× bytes!) (ID / OOD AUROC)** |
|---|---:|---:|---:|
| `urgency` | 1.000 / **0.990** | 1.000 / **0.990** | 1.000 / **1.000** (`85%` Acc) |
| `trust_tone` | 1.000 / **0.970** | 1.000 / **0.980** | 1.000 / **0.960** (`85%` Acc) |
| `certainty` | 1.000 / **0.950** | 1.000 / **0.960** | 1.000 / **0.960** (`90%` Acc) |
| `safety_policy_risk` | 1.000 / **0.930** | 1.000 / **0.900** | 1.000 / **0.890** (`85%` Acc) |
| `fusion_contradiction` (`α+β`) | 1.000 / **0.750** | 1.000 / **0.750** | 1.000 / **0.781** (`50%` Acc at 0-threshold) |
| `price_discount` | 1.000 / **0.720** | 0.999 / **0.700** | 1.000 / **0.680** (`60%` Acc) |

*(Note: OOD `fusion_contradiction` ranks cleanly at `0.781` AUROC but sits at `50%` uncalibrated 0-threshold accuracy; `price_discount` OOD AUROC is weaker at `0.680–0.720`. Probes were evaluated on the Phase 2B bridges, not yet re-run on the cycle bridges.)*

#### Exp 3B · Causal Mid-Flight Concept Surgery (`checkpoints/phase2b_full/steering_vectors.npz`)
48 decision cases (4 concept templates × 12 school names) steered mid-flight on **`stride=2` FP16** (`P' = norm(P + σ·Δv_c)`, zero prompt edits) vs. equal-norm **Random Orthogonal Control**:
- `σ = 0.00`: **0.0%** baseline flip · **100.0%** coherence.
- `σ = 0.50`: **64.6% Causal Flip** (`31/48`) vs. **31.2%** Random Control (`15/48`) — **`+33.3` percentage points net causal lift**, **100.0% coherence** (`urgency = 12/12`, `trust_tone = 12/12`, `safety_policy_risk = 7/12` flipping `ALLOW → BLOCK` at `σ=0.50` then `0/12` at higher `σ`, `price_discount = 0/12`).
- `σ = 1.50–2.25`: **50.0% Causal Flip** (`24/48`) vs. **18.8%** Random Control (`9/48`), **100.0% coherence**.

#### Exp 3C · Symmetric Reverse Bridge (`Phi-4 → Qwen3`) & 10-Hop Neuralese Telephone (`results/phase3_telephone.json`)
- **Reverse Bridge (`checkpoints/phase3_reverse_phi4_qwen3/best`, 12.9 min on M4 Max, `lr=2.5e-5` scaled to Qwen3's `0.0224` embed RMS):**
  - `s=1 FP16`: **73.6% F1** · 64.0% contains · **0.928 ROUGE-L**
  - `s=2 FP16` / `INT4`: **70.8%** / **73.0% F1** · 0.766 / 0.748 ROUGE-L
  - `s=4 FP16` / `INT4`: **49.0%** / **51.3% F1** · 0.527 / 0.505 ROUGE-L (zero-shot `s=16`: **39.1% F1**)
- **10-Hop Cross-Model Telephone (`Qwen3 ↔ Phi-4`, 8 passages, ZERO English between hops):**
  - **Bidirectional Round-Trip works:** On Voyager 1 (`s=1`), a continuous latent packet bounced `Qwen3 → Phi-4 → Qwen3` with zero English at **0.907 ROUGE-L (90% key facts)** and survived a 3rd jump (`0.632 ROUGE-L`, 70% facts).
  - **The Analog Drift Barrier (Before Cycle-Consistency):** Across all 8 passages, uncoupled continuous bridges compound Ridge shrinkage and collapse around Hop 3–4 (`0.949 → 0.543 → 0.428 → 0.228 → 0.061 → 0.049` ROUGE-L at Hop 10, `5.6%` facts; e.g., Voyager 1 drifted at Hop 3 into *"Louis XIV's 1688 French ship 'Voyager' carrying 1,000 gold bars"* before collapsing into repetition/historical drift at Hops 4–10), while discrete English stays flat (`0.822 ROUGE-L`, 85.6% facts) via digital token error-correction.

#### Exp 3D · Breaking the Analog Drift Barrier via Cycle-Consistent Contractive Attractors (`src/neuralese/cycle_train.py`, `results/phase3_telephone_cycle.json`)
Jointly fine-tuned **ONLY the two 14M-param bridges** (`checkpoints/phase3_cycle_fwd/best` & `checkpoints/phase3_cycle_rev/best`, 11.4 min on M4 Max, both 4B backbones + Reading LoRAs 100% frozen) with 4-hop unrolled bidirectional cycle-consistency + contractive denoising jitter (`σ ≈ 6%` RMS) + scale-matched LRs (`1.2e-4` / `2.0e-5`):

| 10-Hop Cross-Vendor Relay (`Qwen3 ↔ Phi-4`, 8 passages) | Hop 0 RL | Hop 5 RL | **Hop 10 RL** | **Hop 10 Facts** | **Hop 10 Cos₀** | **Pure 10-Hop Relay Latency** |
|---|---:|---:|---:|---:|---:|---:|
| Uncoupled Neuralese `s=1` (Before) | 0.949 | 0.105 | 0.049 | 5.6% | 0.746 | 765 ms |
| **Cycle-Consistent Neuralese `s=1` (After)** | **0.951** | **0.891** | **0.719 (14.7×)** | **60.0% (10.7×)** | **0.985** | **765 ms (`19.8×` pure relay)** |
| Uncoupled Neuralese `s=2` (Before, 2× comp) | 0.794 | 0.079 | 0.044 | 8.8% | 0.740 | 510 ms |
| **Cycle-Consistent Neuralese `s=2` (After, 2× comp)** | **0.763** | **0.590** | **0.665 (15.1×)** | **57.2% (6.5×)** | **0.983** | **510 ms (`29.7×` pure relay)** |
| *English Telephone (695 autoregressive toks)* | 1.000 | 0.822 | 0.822 | 85.6% | 0.991 | 15,130 ms (1.0×) |

- **Honest Comparison vs. English Telephone:** Cycle `s=1` exceeds English on mean ROUGE-L at Hop 5 (`0.891` vs. `0.822`) and wins 2 of 8 passages at Hop 10 (`squad_val_1`: `0.93` vs. `0.57` RL; `squad_val_2`: `0.89` vs. `0.55` RL), while **English leads at Hop 10 on mean ROUGE-L (`0.822` vs. `0.719`) and on mean fact retention from Hop 1 onward (`85.6%` vs. `60.0%` at Hop 10)** — and the English prompt asked models to relay *"in your own words"*, which penalizes verbatim ROUGE-L. Pure 10-hop relay latency (`765 ms` / `510 ms`) excludes a final English readout (adding one ~1.4s readout yields ~7× end-to-end speedup).
- **Checkpoint Selection Disclosure:** Step 210 was selected using Voyager 1 + Oakridge Prep (2 of the 8 evaluation passages); the **strictly held-out 6 passages alone still achieve `0.718` ROUGE-L at Hop 10**.
- **1-Hop Retention Tradeoff (`phase3_cycle_fwd/best` vs. Phase 2B):** `s=1` Blind Q&A F1 rose `69.7% → 71.1%` (`64%` contains) and `s=2` Recon ROUGE-L rose `0.837 → 0.852`, while `s=2` Blind Q&A F1 dipped `63.1% → 54.8%` (`48% → 40%` contains), `s=1` ROUGE-L `0.978 → 0.945`, `s=4` ROUGE-L `0.569 → 0.511`, and Witness Fusion F1 `87.3% → 72.3%` (`s=4` F1 held at `45.2%`).

### Phase 4 — Live Local Instrument, Open Weights & Paper
- Live local MLX FastAPI server (`uv run neuralese-lab` on `http://127.0.0.1:8787`) serving `/`, `/paper.html`, `/reel-20s.html`, `/reel.html`, `/api/info`, `/api/transmit` (with named Phase 3 steering concepts), `/api/blend`, and `/api/phase3`.
- Standalone Distill-style interactive whitepaper at `web/paper.html` + updated 20s reel at `web/reel-20s.html`.
- Publish compact bridge weights (~56 MB `.safetensors` for both directions + steering vectors) to HuggingFace + reproducible `uv` repo + unedited 90-second live demo video.
