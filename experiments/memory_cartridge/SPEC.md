# Experiment 3: Cross-Model Portable Memory Cartridges (`memory_cartridge`)

Status: **DRAFT v1 — awaiting sign-off from `t2kj` (Lead & Adversarial Auditor). NO GPU JOB RUN.**
Builder: `cart-helium` (Gemini Helium High). Lead & Adversarial Auditor: `t2kj`.
Predecessor: Thread 3 (`experiments/fast_engram/`) — audited `TRANSFER = TRUE` (`43.7% / 32.9%`, `0.73` pts collateral), `NAME_SPECIFIC = FALSE` (`15.5%` leak to other invented names), `STACKS = FALSE` (`stack20` summed `4.3% / 2.9%`, `19.43` pts collateral; joint `15.0% / 9.3%`, `11.00` pts collateral), `key_cosine_to_phi = 0.110`, `qwen_layer = 11` (edge of `[7, 9, 11]`).

---

## 1. Research Goal

Fix Thread 3's two audited walls — **cross-name leak** (`15.5%` transferred, `15.9%` Phi-own) and **20-edit stacking collapse** (`4.3% / 19.4 pts` transferred, `28.3% / 4.0 pts` Phi-own) — using:

1. **Multi-layer MEMIT-style spread** across **4–6 consecutive MLP layers** (`down_proj`) with damped batch normal equations `(G_i + ρ I)⁻¹ Z_i` instead of slamming 1 layer.
2. **Entity-focused contrastive key alignment** (background synthetic-name covariance `C_bg`, relation-matched centroid subtraction `μ_bg`, and entity-token neutral alignment maps) + **exploring Qwen layers past the `L11` grid edge** on strictly fresh invented entities.
3. **Stretch arm (Stage 2, only if Stage 1 passes):** projecting a tiny **rank-4 behavioral/policy Qwen LoRA cartridge** into Phi-4-mini via frozen neutral maps for zero-prompt inference.

**Strict gating order:** Stage 0 runs **Phi-4-mini ONLY** before any Qwen3-4B load. If Stage 0 fails any gate condition on `s0`, stop cleanly and report — no retuning on `s0`, no Qwen3 work.

---

## 2. Fresh Disjoint Data & SHA-256 Split Lock

Built on CPU by [build_data.py](build_data.py) (`seed = 20261226`), verified by [splits.json](splits.json):

| Split | Rows | Distinct values | Purpose | SHA-256 |
|---|---:|---:|---|---|
| `dev` | 72 | 36 | All tuning, dev lock, smoke tests (3 full groups of 20) | `33af4271b552a8bb5b4d971469bd759b53abc7f4bd12b2be0ba2d72b7dc81af6` |
| `s0` | 140 | 70 | **Stage 0 mandatory gate** (exact 7 × 20 groups, Phi-4-mini only) | `84a9b4c3cbec696b969efca5bec11828b230c1c8be808cac445d539dbe0ea6be` |
| `s1` | 140 | 70 | **Stage 1 transfer test** (exact 7 × 20 groups, single pass after lock) | `f078333b52bc14d4d70164d5245e0038c2ce362dc349955a7d015b2ce5c2c4bf` |
| `bg` | 120 | 0 (fact-free) | Contrastive background names (20/relation) for `C_bg`, `μ_bg`, & Stage 1 neutral name-token alignment | `0311827f02b462b12461ad3c88d9148921ccb47e3ea234b048012a2eadbba1ce` |
| `real_dev` | 100 | n/a | Collateral tuning (`validation` split, Phi-known, disjoint from donors & Thread 3) | `6a6c2e2ad778993f036555b85aa2fef3e083f2be59524f51b736ce4b9af0a549` |
| `real_test` | 100 | n/a | Collateral test (`test` split, Phi-known, disjoint from donors & Thread 3) | `389107f2ba3454bb3977d07659a3c1f86d6dcb0a8c8904682b996a96fa916dc0` |
| `donors` | 1,100 | 176 `(rel, obj)` | Real `train`-split facts known by both models (≥ 2 donors/value) | `691d067c1a3f4531bc3c956e06d870ad17f0c52a368851c25053992b5deb7b0b` |

### Verified Disjointness & Explicit Disclosure
- **Syllables (`A_NEW`, `B_NEW`):** 0 overlap with Thread 3's `A` or `B` syllable banks.
- **Full names / individual words / last-4 suffixes:** 0 overlap with Thread 3's `dev`, `s0`, or `s1` (`entities.jsonl`), 0 overlap with prior threads (`deep_name`, `full_loop`, `concept_gap`, `subtext`, `subtext_v2`, `stranger`), and 0 duplicate last words across all 472 names (`dev` + `s0` + `s1` + `bg`).
- **Real collateral facts (`real_dev`, `real_test`):** 0 fact-ID or subject overlap with Thread 3's `real_facts.jsonl` or `donors.jsonl`.
- **Target value bank disclosure:** Like Thread 3, target `(relation, object)` values draw from the same 176 `deep_name` train-split values with ≥ 2 donors known to both models (`donors_sha256` identical to Thread 3). Values are freshly re-shuffled across `dev`/`s0`/`s1` (`seed = 20261226`) with 0 cross-split `(relation, object)` overlap. Every invented entity name, word, suffix, `bg` name, and real collateral fact is strictly fresh.
- **Neutral calibration prose:** Same 4,475 filtered `stranger/data/calibration_en.json` train sentences (removing any sentence containing an accepted answer).
- **Queries & grading:** Identical to Thread 3 ([common.py](common.py)): `q0` (bare name), `p1`–`p3` (held-out paraphrases whose prefix before the name differs from `WRITE_CTX`), greedy 12 new tokens, first line, "appears in" + "starts with" reported side-by-side. Real facts use `starts_with`. 95% cluster bootstrap over target values (10,000 draws).

*Note on data quirk:* With `seed = 20261226`, `entities.jsonl` indices 0–3 happen to start with prefix `Benv` (`14/352` total `Benv` entities, uniform 12–14 per prefix overall, all 352 last words distinct). Left untouched so splits are not cherry-picked after generation.

---

## 3. Stage 0 — Mandatory Phi-4-mini Gate (NO Qwen3 Load)

### Mathematical Formulation (Closed-Form, Zero Gradients on Phi)

1. **Multi-Layer MEMIT Window (`L = [l_0, ..., l_{M-1}]`, `M ∈ {4, 6}`):**
   - Target state at the final layer `l_end = l_{M-1}`: `z_e* = μ_donor(l_end)` (mean post-layer state on real donors for `(relation, object)` at the last subject token of `Fact: {subject}`).
   - Iterative layer-by-layer write for a batch of `N` edits (`N = 20` for `stack20`, `N = 5` for `stack5`, `N = 1` for single edit):
     - For `i = 0, ..., M-1`:
       - Forward pass the `N` edited entities (with already-written `ΔW_{l_0..l_{i-1}}` active) to capture:
         - Key `K_i` (`N × d_ff`): `down_proj` input at the last name token, averaged over the 6 `WRITE_CTX` contexts.
         - Current state `h_i` (`N × d_model`): post-layer output at `l_end` on `Fact: {X}`.
       - Remaining residual delta: `R_i = α · (z* − h_i) / (M − i)`.
       - (Option `mode ∈ {iterative, static}` compared on `dev`: `static` uses `R_i = (α / M) · (z* − h_0)` without intermediate forward recomputation; note `static` maps cleanly 1-to-1 to Stage 1 cross-model transfer.)
2. **Contrastive Preconditioner & Key Centering (Leak-Free via `bg`):**
   - On `bg_entities.jsonl` (120 synthetic names, 20/relation, disjoint from `dev`/`s0`/`s1`), compute at each layer `l`:
     - `C_bg(l)`: second moment of `down_proj` input `a` over `bg` names in all 6 `WRITE_CTX` contexts (normalized by `tr(C_neutral)/tr(C_bg)`).
     - `μ_bg(l, rel)`: mean `down_proj` input `a` across the 20 `bg` names of relation `rel` in `WRITE_CTX`.
   - If `center = True`: replace `K_i[e]` with `K_i[e] − μ_bg(l_i, rel_e)` (cancels the shared "unfamiliar proper noun + relation prefix" vector).
   - Preconditioner matrix:
     `C_0(l) = C_neutral(l) + β · (tr(C_neutral)/tr(C_bg)) · C_bg(l) + λ · (tr(C_neutral)/d_ff) · I`.
3. **Damped Dual MEMIT Normal Equation (Exact Woodbury Form, float64 solve):**
   - `Z_i = K_i @ C_0(l_i)⁻¹` (`N × d_ff`)
   - `G_i = Z_i @ K_iᵀ` (`N × N`, tiny `20 × 20` for `stack20`!)
   - `K_eff(l_i) = (G_i + ρ · mean(diag(G_i)) · I_N)⁻¹ @ Z_i` (`N × d_ff`)
   - Weight update at layer `l_i`: `ΔW_{l_i} = R_iᵀ @ K_eff(l_i)` (`d_model × d_ff`).
   - Reduces to Thread 3's exact single-layer `whiten()` when `M = 1, β = 0, center = False, ρ = 0`.
   - Factored forward pass (`r + (a @ K_effᵀ) @ R`) is mathematically identical to dense `down_proj.weight += ΔW_{l_i}` and verified on real float32 weights (`memit_stack20_real_weights`, tolerance `≤ 1` grade mismatch per 20-edit group).

### Stage 0 Dev Sweep (Strictly on `dev` — 3 fixed groups of 20 = 60 entities, `real_dev` = 100 facts)
- **Layer windows `L`:** 4-layer (`[5,6,7,8]`, `[6,7,8,9]`, `[7,8,9,10]`, `[8,9,10,11]`) and 6-layer (`[5,6,7,8,9,10]`, `[6,7,8,9,10,11]`).
- **Two-stage dev search (keeps GPU run strictly inside 15-min chunks):**
  1. **Coarse sweep** on `mode ∈ {iterative, static}`, `center ∈ {False, True}`, `β ∈ {0, 10, 50}`, `λ = 0.01`, `ρ ∈ {0.0, 0.1}`, `α ∈ {1.0, 1.5, 2.0}` across the 6 windows (evaluate 1-group or 3-group `dev` `stack20` `q0`, `leak`, `collateral` fast!).
  2. **Refinement sweep** around the top 2 windows × `β ∈ {0, 5, 20, 50, 200}`, `λ ∈ {0.001, 0.01, 0.1}`, `ρ ∈ {0.0, 0.05, 0.1, 0.25, 0.5}`, `α ∈ {1.0, 1.5, 2.0, 3.0}`.
- **Dev selection rule (strictly aligned to Stage 0 gate):**
  - Pick the setting with highest `dev` `stack20` `q0` recall (tie-break by highest `para`) among settings with `dev` `stack20` `leak_heldout < 2.5%`, `leak_instack < 2.5%`, AND `collateral < 2.5` pts.
  - Fallback 1: relax leak/collateral to `< 3.0%` / `< 3.0` pts.
  - Fallback 2: maximize `q0 - 5 * max(0, leak - 3) - 5 * max(0, collateral - 3)`.
  - Save full sweep + chosen config to `results_stage0/locked.json` (plus SHA-256 of code + config) **before** opening `s0`.

### Stage 0 Arms on `s0` (7 disjoint groups of 20 = 140 entities, single pass)
| Arm | Purpose |
|---|---|
| `unmodified` | Floor |
| `single_layer_t3` | Thread 3's exact `L8`, `replace`, `λ=0.001`, `α=2`, `β=0` baseline on fresh `s0` (single, `stack5`, `stack20` sum & joint) |
| `memit_single` | Locked multi-layer MEMIT at `N=1` (140 single edits) |
| `memit_single_sum` | Locked multi-layer spread with plain summed individual edits (no joint Gram solve) at `stack20` — isolates layer spread vs batch solve |
| `memit_stack5` | Locked multi-layer MEMIT at `N=5` (28 groups) |
| **`memit_stack20`** | **PRIMARY STAGE 0 GATE** (`N=20`, 7 groups = 140 entities) |
| **`memit_stack20_real_weights`** | Dense float32 `down_proj += ΔW` verification across `stack20` groups (must pass gate too, `≤ 1` grade mismatch/group) |
| `stack20_wrong_entity` | Group's `ΔW` evaluated on another entity's prompt (same relation, different value) |
| `stack20_random_value` | Same `K_eff`, random `R` of matched per-edit norm |
| `stack20_wrong_value_swap` | Same `K_eff`, permuted `R` (each key mapped to another entity's value — causal value-following test) |
| `english_explanation` | Plain English ceiling |

### Stage 0 Pre-Registered Gate (`s0`, ALL conditions must hold at `stack20`)
1. **Recall:** `memit_stack20` (and `memit_stack20_real_weights`) bare-name `q0` recall **`≥ 60.0%`** (95% cluster bootstrap CI reported; crossing 60% flagged "passed, not secure").
2. **Other-name leak:**
   - **Held-out same-relation leak** (each active `stack20` group tested against up to 3 *other-group* invented names per edit, same relation, different value; `420` pairs, matching Thread 3's `leak_pairs` definition): edited rate **`< 3.0%`** (and rise over unedited `< 3.0` pts).
   - **In-stack wrong-edit leak** (each of the 140 edited names tested for outputting *any other* active edit's value of the same relation in the same 20-edit stack): rate **`< 3.0%`** (and rise over unedited `< 3.0` pts).
   - *(Note: gating strictly on `< 3.0%` edited rate guarantees both edited and rise pass with margin.)*
3. **Real-fact collateral damage:** mean accuracy drop across all 7 `stack20` groups × 100 fresh `real_test` facts (700 graded pairs, `start=True`) **`< 3.0` points** (also reporting `p95`, worst group, gross `T→F`, `F→T`, 10-other vs 6-same relations, object-disjoint subset).
4. **Controls margin:** `memit_stack20` beats `max(unmodified, stack20_wrong_entity, stack20_random_value)` on `q0` with 95% cluster bootstrap CI > 0.
5. **Paraphrase, `starts_with`, and single-edit retention:** reported alongside (not replacing `q0` gate; if `starts_with` disagrees with `appears_in` on gate verdict, headline states it on line 1).

**If ANY condition 1–4 fails on `s0`: STOP CLEANLY.** Write `results_stage0/verdict.json` + report, log hashes, and **do NOT load Qwen3-4B**.

---

## 4. Stage 1 — Cross-Model Transfer (ONLY if Stage 0 Passes)

Executed in separate single-model processes (`qdev` → `phin` → `fit` [CPU] → `pdev` → `qs1` → `ps1`) so only one model is ever in memory. No gradient step on Phi or Qwen. Phi never sees `s1` invented names or donors while constructing transferred edits.

### Upgrades Over Thread 3
1. **Multi-layer Qwen→Phi MEMIT spread:** Use the locked Stage 0 Phi window width `M` (4 or 6 layers) and map `M` consecutive Qwen layers into the `M` locked Phi layers.
2. **Explore Qwen layers past the `L11` grid edge:** Candidate Qwen window anchors `q_end ∈ {11, 14, 17, 20, 23, 26}` (out of 36 layers) — covering Thread 3's edge (`L11`) through 72% depth (`L26`), keeping window width `M` matched to Phi.
3. **Entity-focused neutral map alignment (strictly fact-free, donor-free, disjoint from `dev`/`s0`/`s1`):**
   - Compare two neutral alignment corpora on CPU:
     - `prose_only`: Thread 3's word-end tokens from `calibration_en.json` (max 40,000 pairs, 2,000 held out).
     - `prose_plus_bg`: `calibration_en.json` word-ends **+ `bg_entities.jsonl` name-token endings** in `BG_CTX` neutral carriers (upweighted so unfamiliar proper-name tokens represent ~30–50% of map fit variance; 20% of `bg` names held out strictly for map quality metrics!).
   - Map families: `ridge_scaled` (ridge + variance scaling) and `rotation` (Procrustes + scale).
   - Routes: `mid` (through Phi's frozen post-attn norm + MLP input weights) and `a` (direct `down_proj` input).
   - All maps saved & SHA-256 hashed in `maps_sha256.json` **before** `s1` is opened.
4. **Contrastive key centering & whitening inside Phi:**
   - Mapped Qwen keys `K_phi(l_i)` are centered with Phi's `μ_bg(l_i, rel)` (optional, selected on `dev`) and solved with Phi's neutral contrastive preconditioner `C_0(l_i) = C_neutral(l_i) + β C_bg(l_i) + λ I` and damped dual MEMIT solve `(G_i + ρ I)⁻¹ Z_i`.
   - Report **both** raw `key_cosine_to_phi` and contrastive (centered) `key_cosine_to_phi` vs Thread 3's `0.110` benchmark!
5. **Matched-`α` hybrid ablations:** fix Thread 3's limitation by running `qwen_key_phi_value` and `phi_key_qwen_value` at the **same locked `α`** as `transferred`.

### Stage 1 Pre-Registered Verdicts (`s1`, 140 fresh entities = exact 7 × 20 groups)
- **`TRANSFER` (all required):**
  1. Single-edit `q0` margin over `max(unmodified, random_rotated, random_value_true_key, wrong_entity)` **`≥ 30.0` pts**, 95% cluster CI > 0.
  2. Single-edit `para` margin over same max control **`≥ 20.0` pts**, 95% cluster CI > 0.
  3. Single-edit collateral mean **`< 5.0` pts**, `p95 < 10.0` pts.
- **`NAME_SPECIFIC` (separate stricter label vs Thread 3's 10 pts):**
  - Single-edit other-name leak rise **`< 5.0` pts** (and report whether edited leak `< 3.0%`).
- **`STACKS` (separate label):**
  - Transferred `stack20` `q0` recall **`≥ 50.0%`** AND **`≥ 80%`** of single-edit transferred `q0` recall,
  - Transferred `stack20` held-out & in-stack leak **`< 5.0%`**,
  - Transferred `stack20` real-fact collateral mean **`< 5.0` pts**.
- **Real-weight verification:** `transferred_real_weights` (single) and `transferred_stack20_real_weights` (dense float32) required to agree within `≤ 1` grade mismatch per 20 edits.
- **Causal value swap:** `true_key_wrong_value` reported (follows other value vs unedited).

---

## 5. Stage 2 Stretch Arm — Rank-4 Behavioral/Policy LoRA Cartridge (Conditional on Stage 1 Pass)

**Not executed unless Stage 1 passes.** Before launching Stage 2, a short `SPEC_STAGE2.md` addendum will be hashed and sent to `t2kj` with:
- A tiny **rank-4 LoRA cartridge** (`ΔW_l = B_l A_l`, `r = 4`) trained on Qwen3-4B's locked MLP `down_proj` layers for a deterministic behavioral/formatting policy (e.g., strict JSON `{"answer": "..."}` wrapper or terse single-token response policy with zero prompt instruction).
- Projected into Phi-4-mini via the frozen Stage 1 neutral maps (`B_phi = M_out @ B_q`, `A_phi = A_q @ M_aᵀ` or `mid`-route linear Jacobian projection).
- Evaluated **zero-prompt** on a disjoint held-out question bank against `unmodified`, `random_rotated_lora`, `wrong_policy_lora`, `qwen_own_lora` (ceiling), and `text_prompt_instruction` (practical baseline).

---

## 6. Compute, Memory & Protocol Safety Rules

- **Strict directory scope:** all code, logs, maps, and JSONL outputs stay inside `experiments/memory_cartridge/`. Only the shared lock `experiments/concept_gap/.gpu.lock` is touched (atomic `os.mkdir`, retry loop, **always `os.rmdir` in `finally:`**).
- **One local cached model at a time:** `microsoft/Phi-4-mini-instruct` or `Qwen/Qwen3-4B-Instruct-2507` with `local_files_only=True`. **Zero downloads.**
- **Strict MLX memory caps in every GPU process:**
  - `mx.set_cache_limit(2 * 1024**3)`
  - `mx.set_memory_limit(16 * 1024**3)`
  - Watchdog kills cleanly (releasing lock in `finally`) if `ri_phys_footprint >= 18 GB` or chunk wall-time approaches 15 min.
  - `mx.clear_cache(); gc.collect()` between sweeps/phases.
- **Chunked execution:** every GPU command runs in `≤ 15 min` resumable chunks (saving sweep/phase checkpoints).
- **Smoke runs:** strictly `dev`-only (never opening `s0` or `s1`).
- **Weight immutability:** `lm.weight_hash()` asserted unchanged before & after every phase (restoring `down_proj` in `finally:` for dense-weight checks).
- **No child agents.** Full raw per-item JSONLs (`raw.jsonl`, `collateral.jsonl`, `leak.jsonl`, `stack.jsonl`, `locked.json`, `verdict.json`, code hashes) saved for `t2kj` to audit independently.
- **Pre-run sign-off gate:** ZERO GPU jobs until `t2kj` explicitly signs off on this `SPEC.md`.

---

## 7. Amendment 1 (Post-Round-1 Audit by `t2kj`, Logged Before Any GPU Job)

Cleared for **Stage 0 ONLY (Phi-4-mini ONLY)** on `2026-12-26`, incorporating two auditor refinements:

1. **Dense/factored consistency when `center = True`:** At **inference time**, the factored forward pass **NEVER** subtracts `μ_bg` — it computes `(a_raw @ K_effᵀ) @ R` on raw `down_proj` input activations `a_raw`, making it algebraically identical to dense `down_proj.weight += ΔW` (`ΔW = Rᵀ @ K_eff`). `μ_bg` is used *only* during key construction at solve time (`K_c = K - μ_bg`). We also log `max(|μ_bg @ K_effᵀ|)` to verify that `C_bg` automatically suppresses the uncentered background offset.
2. **Diagnostic `static` arm on `s0`:** If an `iterative` config wins on `dev`, we also lock the best `static` dev config (`locked_static`) in `results_stage0/locked.json` and run `memit_static_stack20` as a diagnostic arm on `s0` (informing Stage 1 cross-model transfer viability without altering the primary Stage 0 gate).

**Audit gate before Stage 1:** Even if Stage 0 passes on `s0`, stop and send Stage 0 raw JSONL paths to `t2kj` for independent audit before loading Qwen3-4B.

*Note on `common.py` hash update:* 2-line fix in `load_data("s1")` so missing `results_stage0/verdict.json` raises `AssertionError` cleanly instead of `FileNotFoundError` (updated `common.py` sha256 logged in `code_hashes_stage0.txt` before Stage 0 runs).

---

## 8. Amendment 2 (Post-Stage-0 Audit by `t2kj`, Logged Before Any Qwen3 / Stage 1 Job)

Stage 0 independently audited and confirmed (`0` discrepancies across `14,980` rows: `raw.jsonl` 7,840, `leak.jsonl` 840, `collateral.jsonl` 6,300; `GATE = TRUE`, `memit_stack20`: `q0=79.3%`, `para=68.1%`, `lk_h=1.19%`, `lk_i=0.00%`, `col=2.14`; `memit_static_stack20`: `q0=76.4%`, `para=68.6%`, `lk_h=1.19%`, `lk_i=0.00%`, `col=1.43`). Cleared for **Stage 1 (Qwen3-4B → Phi-4-mini zero-SGD transfer)**:

1. **Static Phi windows on `dev`:** Because `static` transfers 1-to-1 without intermediate Phi forward passes, Stage 1 sweeps both **`M = 4` (`[5,6,7,8]`)** and **`M = 6` (`[6,7,8,9,10,11]`)** Phi target windows on `dev` (reusing Stage 0 `results_stage0/stats/` for Phi's neutral/bg statistics).
2. **Qwen anchors past `L11`:** `q_end ∈ {11, 14, 17, 20, 23, 26}` (30.6%–72.2% of 36 layers), layer-matched `(q_i -> p_i)` windows.
3. **Entity-focused neutral maps & routes:** Compare `prose_only` (`16,000` word-end pairs, `1,600` held out) vs `prose_plus_bg` (adding 96 train `bg_entities` × 10 `BG_CTX` neutral carrier pairs at 50/50 variance weight; 24 `bg` names held out strictly for map quality reporting; zero target facts, zero donors, zero `dev`/`s0`/`s1` overlap); `ridge_scaled` vs `rotation`; `mid` route across all 6 anchors × `M ∈ {4,6}` plus `a` route on `q_end ∈ {11, 17, 23}` (`M=4`).
4. **Lock before `s1`:** Exactly one config + `maps_sha256.json` locked in `results_stage1/locked.json` before `s1` is opened.
5. **Matched-`α` ablations & raw+contrastive cosine:** `qwen_key_phi_value` and `phi_key_qwen_value` run at the **exact same locked `α`** as `transferred`. Both raw `key_cosine_to_phi` and contrastive (centered) `key_cosine_to_phi` are logged.
6. **Audit gate before Stage 2:** Stop after Stage 1 and send raw JSONL paths to `t2kj` for independent audit before drafting/running any Stage 2 rank-4 policy LoRA stretch arm.

---

## 9. Amendment 3 (Pre-`s1` Dev-Only Refinement, Logged BEFORE `s1` Is Ever Opened)

During `dev`-only tuning (`task-205`, `task-217`, `task-226`, `task-241`, `task-253`; **`s1` never opened**), we discovered two clear mechanistic facts:
1. Heavy `C_bg` (`β = 50`, even `β = 0.5`) collapses cross-model whitened key cosine (`0.400 → 0.086`) because `C_bg` amplifies orthogonal mapping error when `cos < 1.0`. Setting **`β = 0.0, λ = 0.01, center = True`** cancels the shared `μ_bg(rel)` template offset *without* amplifying mapping noise.
2. Pure **`bg_delta`** residual maps (`mid_q - μ_bg_q -> mid_p - μ_bg_p`, ridge-fitted strictly on 96 fact-free train `bg` names, 24 held out; SHA-256 hashed in `maps_sha256.json`) raised within-relation unseen entity cosine to **`0.419`** (`bg_cos_c = 0.451` at `q11->p8`, vs `0.190–0.208` `prose_only/rot`). Pairing **`bg_delta_r10` keys** with **`prose_only/rotation` values** (`α = 3.0`, `1L q11->p8`) jumped `dev` `wcos` to **`0.337`** (vs `0.109` Thread 3), `g_q0/g_lk` ratio to **`4.15×`** (vs `1.80×`), `q0` to **`40.3%`** (vs `22.2%`), `para` to **`31.9%`** (vs `24.5%`), and cut leak to **`8.5% (+7.1)`** (vs `10.4% (+9.0)`) at `col = +0.56`.

Locked before opening `s1` (exact config in `results_stage1/locked.json` + all 416 hashes in `maps_sha256.json`):
- **Primary (`transferred`):** `q11 -> p8`, `key_map = bg_delta_r10`, `v_map = prose_only/rotation`, `center = True, β = 0.0, λ = 0.01, ρ = 0.1, α = 3.0`.
- **Head-to-head baseline on `s1`:** `t3_baseline` (Thread 3 exact `q11 -> p8 prose_only/rotation`, `center = False, β = 0.0, λ = 0.001, ρ = 0.0, α = 4.0`).
- **Pre-registered `s1` verdicts unchanged:** `TRANSFER`, `NAME_SPECIFIC` (`rise < 5.0` pts), `NAME_SPECIFIC_STRICT_LT3` (`edited < 3.0%`), `STACKS` (`st20_q0 >= 50%` & `>= 80%` retention & leak `< 5%` & col `< 5`), matched-`α` (`3.0`) hybrids, dense fp32 real weights, causal value swap.
