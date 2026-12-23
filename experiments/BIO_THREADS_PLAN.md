# Bio-Inspired Neuralese Research Plan — Multi-Thread Tandem Roadmap

*Drafted 2026-12-23 after completing & auditing Phases 1–3D and Experiments A, C, D, E, and F (`experiments/TELEPATHY_MAP.md`). Designed so each thread can be assigned to an independent **Claude Opus + Gemini Helium High tandem pair** (Builder + Adversarial Auditor) running in isolated directories under shared GPU discipline.*

---

## Why Pivot to Biological Mechanisms?
Across six experiments on `Qwen3-4B-Instruct`, `Phi-4-mini-instruct`, and `Llama-3.1-8B-Instruct`, we mapped the real limits of naive activation-copying:
1. **Plain English still beats continuous latent messages on discrete facts** (`97.8%` vs. `85.3%` loop in Exp F), and `WORTH IT` failed (`13.2%` states saved) because bare-name Message 1 only hit `41%`.
2. **Full-space linear maps garble names and break mid-layer binding** (`L13→L10` failed binding despite Phi's own Layer 10 scoring `93.0%`).
3. **Frozen models cannot cram a brand-new fact or backstory into one passive state** (`1.2%` in Exp D; `15.0%` attention knockout in Exp E v1).
4. **Word-layer cross-lingual alignment fails** (`16.4%` Spanish→English in Exp A `H3-5k`).
5. **The brightest genuine positive was receiver-side metacognition** (Exp F v2: Phi's mid-layer linear check detected misread messages at **`0.848`** AUROC, beating a matched 32-candidate sender by **`+0.126`** and crushing simple first-token probability `0.571`).

Systems neuroscience shows **evolution already hit every one of these walls**—and solved them via five distinct mechanisms: **epistemic prediction-error monitoring (N400/ACC)**, **private-vs.-shared communication subspaces (Semedo et al.)**, **fast-weight hippocampal indexing (TEM / MIMO memory prostheses)**, **predictive-residual coding (Friston / Hasson)**, and **event-boundary situation models (Baldassano / Hasson / Zacks)**.

---

## Tandem-Pair Operating Protocol (All Threads)

Every thread is owned by a **paired Claude Opus + Gemini Helium High team** (mirroring the `t2kj` + `t2pw` workflow that caught every leak and overclaim in Exp A–F):

| Rule | Specification |
| :--- | :--- |
| **Directory Isolation** | Each pair writes **only** inside its own `experiments/<thread>/` folder. Never edit `src/`, `web/`, `PLAN.md`, or another thread's directory. |
| **Role Split** | **Builder** writes `SPEC.md`, prepares data/code, runs GPU jobs, saves raw per-item JSONLs. **Adversarial Auditor** attacks `SPEC.md` *before* any GPU run (must sign off on floors, clustering, leakage, and sample sizes), independently recounts every verdict directly from raw JSONLs without reusing Builder's analysis code, and writes the *"What We Cannot Claim"* redlines. |
| **Pre-Registration** | Freeze `SPEC.md`, exact thresholds, and `sha256` of sorted held-out test IDs **before any model run**. Smoke runs touch `train` only (enforced in code). |
| **Stage 0 Ceiling Gate** | Every cross-model thread runs a cheap **same-model ceiling gate first** (Phi-4-mini or Qwen3-4B alone). If same-model fails, stop cleanly without wasting GPU on cross-model maps. |
| **Practical Bar Always Shown** | Every neural arm sits next to **same-budget plain English** and/or **simplest zero-probe baseline** (e.g., raw token probability/entropy). |
| **Shared GPU Lock** | All pairs share `experiments/concept_gap/.gpu.lock` (`mkdir`-based atomic lock). One heavy MLX GPU process at a time (`≤ 20 GB` RAM; message all active pairs before loading Gemma 4 26B). Pairs do CPU prep, spec reviews, and raw-log audits while waiting. |
| **Local Models (Zero Download)** | `Qwen/Qwen3-4B-Instruct-2507` (36L, d=2560), `microsoft/Phi-4-mini-instruct` (32L, d=3072), `/Users/guyma/code/curiosities/uor/vendor/meta-llama-3.1-8b-instruct` (32L, d=4096), plus Gemma 4 26B MLX 4-bit (shared). |

---

## The Five Research Threads

### Thread 1 — Plain-Text "N400" Metacognitive Escalation Router
- **Folder:** `experiments/n400_router/` | **Priority:** **#1 (Highest immediate production value)** | **Compute:** ~15–25 min M4 Max
- **Neuroscience Anchor:** **N400 / ACC Epistemic Monitoring & Conversational Repair** (Kutas & Federmeier; Dingemanse; Clark & Brennan). In Exp F v2, a tiny linear mid-layer probe beat first-token confidence dramatically (`0.786–0.848` vs. `0.571`) and beat a matched sender (`+0.126`).
- **Core Question:** On **plain-text, real-world open-ended QA** (not Plato's Key completion templates), does a lightweight mid-layer linear *"am I lost?"* probe on a small local model (`Phi-4-mini`, replicated on `Qwen3-4B`) beat **first-token probability, full-answer sequence entropy, verbalized self-confidence, and surface/length features** at routing queries between *answer locally* vs. *escalate to a larger model (`Llama-3.1-8B` / `Gemma-4-26B`)*?
- **Secondary Bio-Twist (Targeted Slot Repair — P600):** Can the same hidden state classify **failure mode** (*never heard of entity* vs. *known entity, missing specific detail* vs. *false premise / unanswerable*), letting the small model issue a targeted micro-query instead of forwarding the whole prompt?
- **Data & Controls:** 1,500+ diverse real-world questions across 3 disjoint regimes (factual recall like TriviaQA/PopQA, multi-hop/reasoning, and unanswerable/false-premise questions), split strictly by entity/topic with `sha256` logged. Cross-domain OOD test (train probe on Regime A+B, test on unseen Regime C!).
- **Verdicts (Pre-Registered):**
  1. **BEATS CONFIDENCE:** Probe AUROC beats `max(first_token_prob, seq_entropy, verbalized_conf, surface)` by **`≥ +0.05`** (95% CI > 0) on both in-domain and OOD test splits.
  2. **SAVES REAL COST:** In a live local→big-model router, achieves **`≥ 90%` of big-model accuracy while escalating `≤ 40%` of queries**, beating confidence-based routing at the exact same escalation budget (paired CI > 0).
- **Kill Criterion:** If sequence entropy or verbalized confidence ties/beats the probe within `0.03` AUROC on real open-ended questions, stop and report that simple logprobs already suffice on plain text.

---

### Thread 2 — Semedo Communication Subspaces & Lossy-English Continuous Payloads
- **Folder:** `experiments/comm_subspace/` | **Priority:** **#2 (Most direct architectural fix for neuralese)** | **Compute:** ~20–30 min M4 Max
- **Neuroscience Anchor:** **Inter-Areal Communication Subspaces** (Semedo et al., *Neuron* 2019–2025: V1→V2 transmits through a low-dimensional shared subspace orthogonal to private local variance) + **Preserved Neural Manifolds** (Safaie et al., *Nature* 2023; Haxby hyperalignment) + **Dual-Stream Neuromodulation**.
- **Two-Part Design:**
  - **Part 2A — Private-vs.-Shared Subspace Filtering (Fixes Exp D & F Walls):** Replace full-rank Ridge/Procrustes (`2560 → 3072`) with **Reduced-Rank Regression (RRR)** and **Regularized CCA / Shared Response Model** sweeping rank `r ∈ {16, 32, 64, 128, 256, 512, full}` on two exact Exp D/F failure cases:
    1. **Exp F bare-name garbling** (`41.1%` at `L0`, `33.7%` at `L7` vs. `79.6%` English) — plus `t2pw`'s name-spelling diagnostic to separate garbled spelling from unrecognized entities!
    2. **Exp D `L13→L10` two-fact binding collapse** (`~0` gap despite Phi's own L10 scoring `93.0%`), fitting on multi-fact texts and stripping private variance!
  - **Part 2B — Continuous Payloads Where Discrete English Is Lossy (Dual-Stream Test):** Stop competing with English on discrete facts. Pair **plain text** (for discrete propositions) with a **tiny continuous side-channel (`k ∈ {1, 4}` vectors)** carrying **calibrated multi-hypothesis uncertainty / soft probability distributions** (e.g., Model A's exact posterior over 8–10 ambiguous diagnoses/hypotheses or continuous numeric/spatial distributions), pitted head-to-head against a **same-token-budget plain-English summary** (`k` tokens)!
- **Stage 0 Gate:** For Part 2B, verify same-model (`Phi-4 → Phi-4`) continuous soft-distribution transfer beats `k`-token English first before any cross-model run.
- **Verdicts:**
  - **2A PASS:** Low-rank RRR/CCA beats full-rank Ridge/Procrustes by `≥ +5` pts on bare-name accuracy or rescues `L13→L10` binding to `≥ 50%` (paired CI > 0) on strictly fresh test facts.
  - **2B PASS:** Dual-stream continuous side-channel beats same-token-budget plain English on downstream decision accuracy / KL / Brier score (paired CI > 0).

---

### Thread 3 — Hippocampal Fast-Weight Engram Transfer (`ΔW` Across Aligned Subspaces)
- **Folder:** `experiments/fast_engram/` | **Priority:** **#3 (Most novel & ambitious moonshot)** | **Compute:** ~25–40 min M4 Max
- **Neuroscience Anchor:** **Complementary Learning Systems & Tolman-Eichenbaum Machine** (Whittington & Behrens, *Cell* 2020: slow neocortical structure + fast-weight hippocampal associative index) + **Deadwyler, Hampson & Berger's Hippocampal Memory Prosthesis** (transferring CA3→CA1 episodic memory codes between donor and recipient animals).
- **Core Question:** Exp D proved 1 frozen vector recalls a *memorized* entity (`58.8%`) but carries `1.2%` of a *just-read* fact because frozen Transformers lack fast weights. Can Model A (`Qwen3-4B`) write a **brand-new invented entity + fact** into a **rank-1 associative MLP fast-weight update (`ΔW_qwen = v_q k_q^T`)** (ROME/MEMIT-style closed-form key-value write — zero multi-step SGD!), **project that rank-1 matrix through pre-computed neutral input/output alignment maps** (`k_phi = M_in(k_q)`, `v_phi = M_out(v_q)` → `ΔW_phi = v_phi k_phi^T`, **zero training on Model B!**), and inject `ΔW_phi` into `Phi-4-mini` so Phi answers bare-name queries about the brand-new entity *without ever reading an explanation*?
- **Stage 0 Gate (Phi-4 ONLY — Critical!):** Before any cross-model mapping, prove a single closed-form rank-1 MLP write `ΔW_phi` writes a novel invented entity cleanly into `Phi-4-mini`: **≥ 70% recall** on bare-name queries, **≥ 50% paraphrase generalization** (different question wording!), and **< 5% collateral accuracy drop** on 100 unrelated real facts! If Stage 0 fails, stop cleanly.
- **Cross-Model Arms & Controls (100+ disjoint invented entities):**
  - `unmodified_phi` (floor), `random_rotated_ΔW`, `wrong_entity_ΔW` (same relation, different invented entity), `transferred_ΔW_qwen_to_phi` (Primary), `phi_own_ΔW` (ceiling), `english_explanation` (practical bar), plus **collateral-damage check** on 100 real facts and **multi-engram stacking** (`1, 5, 20` simultaneous transferred engrams!).
- **Verdict:** **PASS** if `transferred_ΔW` beats `max(unmodified, random_ΔW, wrong_entity_ΔW)` by **`≥ +30` pts** (CI > 0) on held-out novel entities **AND** paraphrase recall beats floor by `≥ +20` pts **AND** collateral damage on real facts is **`< 5%`**.

---

### Thread 4 — Predictive-Residual Protocol (Sending ONLY Prediction Errors)
- **Folder:** `experiments/pred_residual/` | **Priority:** **#4 (Direct unblock for Exp F's `WORTH IT` failure)** | **Compute:** ~20–30 min M4 Max
- **Neuroscience Anchor:** **Predictive Coding** (Rao & Ballard; Friston) + **Anticipatory Speaker–Listener Coupling** (Uri Hasson). Brains never resend an entire 20-token statement on a 1-bit alarm; both sides run a shared prior, and **only sparse high-surprise prediction errors** cross the wire.
- **Core Question:** On multi-fact passages and SQuAD-style documents where Model B (`Phi-4`) has partial background knowledge or a coarse skeleton, if Model A (`Qwen3`) transmits **only the sparse subset of positions (`10% / 20% / 30%` budget)** where Model B's prediction error / N400 uncertainty spikes, can a **predictive-residual protocol** finally pass **`WORTH IT`** (**within `5` pts of full-context accuracy while transmitting `≤ 35%` of states/tokens**)?
- **Critical Comparison (Honest Head-to-Head!):** Compare **sparse continuous `L7→L6` residual vectors** vs. **sparse discrete diff-tokens (plain English keywords/entities at the exact same token count!)**, vs. **random sparse selection** and **sender-only surprise selection** at identical bandwidth budgets (`10% / 20% / 30%`).
- **Verdict:**
  1. **RECEIVER-GUIDED WORTH IT:** Within `5` pts of full-context accuracy at `≤ 35%` transmission budget, beating random and sender-only selection at the exact same budget (CI > 0).
  2. **LATENT VS. TEXT DIFF (Reported Separately):** Explicitly test whether continuous residual vectors beat sparse discrete English diff-tokens at matched byte/token cost (if discrete diff-tokens win, we still get a genuinely useful sparse-diff multi-agent protocol!).

---

### Thread 5 — Event-Boundary Situation Models & Deep Cross-Language Alignment
- **Folder:** `experiments/event_boundary/` | **Priority:** **#5 (Tests Hasson/Baldassano on Exp A's Spanish failure & Exp E's compression wall)** | **Compute:** ~20–30 min M4 Max
- **Neuroscience Anchor:** **Event Segmentation & DMN Situation Models** (Baldassano, Hasson & Zacks, 2017: high-order cortex holds stable situation models and triggers hippocampal compression specifically at surprisal/event boundaries) + **Cross-Language Narrative Coupling** (Honey, Hasson et al.: Russian & English listeners align in high-order DMN, not early auditory/lexical cortex).
- **Core Question:** Exp A `H3-5k` failed Spanish→English at Layer 0 (`16.4%`, chance), and Exp E failed passive neutral tokens (`15%`). Does aligning **deep-layer (`L12–L24`) event-boundary states** (detected by surprisal peaks / paragraph shifts on parallel English–Spanish multi-sentence stories) via **Procrustes / CCA** unlock **cross-lingual semantic QA transfer** on strictly **non-cognate** items where Layer 0 scored chance?
- **Stage 0 Gate (Same-Model First):** Verify on `Phi-4-mini` alone that **surprisal-detected event-boundary states (`k = 3–6` boundary vectors)** compress a multi-sentence story significantly better than `k` random mid-sentence tokens or `k` uniform-stride tokens! If boundary tokens don't beat random/uniform tokens inside a single model, stop cleanly.
- **Cross-Lingual Controls:** Strictly **non-cognate** English–Spanish QA items (proper names & numbers excluded or scored separately!), compared against `blind`, `L0_map`, `sentence_permuted`, `Phi_spanish_self` (ceiling), and `short_english_summary`.
- **Verdict:** **PASS** if deep event-boundary cross-lingual transfer beats `max(blind, L0_map, sentence_permuted)` by **`≥ +15` pts** (CI > 0) on strictly non-cognate items.

---

## Recommended Launch Order & Pair Assignment

| Wave | Thread | Suggested Pair (Builder + Auditor) | Why This Order |
| :---: | :--- | :--- | :--- |
| **Wave 1 (Launch First)** | **Thread 1 (`n400_router`)** | Pair 1: Opus + Helium High | Fastest path to real practical utility; builds directly on Exp F's verified `0.848` signal; zero cross-model fragility. |
| **Wave 1 (Parallel Prep)** | **Thread 2 (`comm_subspace`)** | Pair 2: Helium High + Opus | Directly attacks the root cause (`41%` bare names, `L13→L10` binding) AND tests where continuous payloads actually beat English. |
| **Wave 1 (Parallel Prep)** | **Thread 3 (`fast_engram`)** | Pair 3: Opus + Helium High | Highest-novelty moonshot; cheap Stage 0 Phi-4-only rank-1 gate immediately de-risks it in <10 min. |
| **Wave 2 (Follow-On)** | **Thread 4 (`pred_residual`)** | Pair 4: Helium High + Opus | Reuses Thread 1's N400 uncertainty probe + Thread 2's filtered subspace to test whether predictive residuals pass `WORTH IT`. |
| **Wave 2 (Follow-On)** | **Thread 5 (`event_boundary`)** | Pair 5: Opus + Helium High | Tests the Hasson/Baldassano deep cross-language & event-compression hypothesis once Waves 1–2 free up GPU time. |

*Note on GPU contention:* Because all pairs share one M4 Max GPU via `experiments/concept_gap/.gpu.lock`, **3 pairs in Wave 1** is the sweet spot—while 1 pair holds the GPU for a 3–5 min run, the other 2 pairs draft `SPEC.md`, run CPU-only checks/audits, and review each other's designs with zero idle time.
