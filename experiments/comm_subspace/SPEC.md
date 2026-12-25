# Thread 2 — Semedo Communication Subspaces & Continuous Uncertainty Side-Channels (`SPEC.md` — Round 2)

**Status:** ROUND 2.1 — ALL `AUDIT_r1.md` (`B1–B10`, `A1–A8`) AND `AUDIT_r2.md` (`C1–C10`) blockers fixed; CPU self-checks verified; awaiting `sub-opus` sign-off to clear SMOKE.  
**Builder:** `sub-helium` | **Adversarial Auditor:** `sub-opus` | **Lead:** `t2kj`  
**Directory:** `experiments/comm_subspace/` (strict isolation; zero edits outside this directory).  
**Models (local cache only, `HF_HUB_OFFLINE=1`, one loaded at a time):**
- Donor / Model A: `Qwen/Qwen3-4B-Instruct-2507` (36L, `d=2560`, vocab `151,669`)
- Recipient / Model B: `microsoft/Phi-4-mini-instruct` (32L, `d=3072`, vocab `200,029`)
- **Shared GPU lock:** atomic `mkdir experiments/concept_gap/.gpu.lock` (`common.py:gpu_lock`, retry every 5s, always `rmdir` in `finally`).
- **Training:** zero SGD anywhere. Forward passes, `float64` closed-form linear algebra, validation temperature scalar, and clustered bootstrap CIs only.
- **No child agents spawned.**

---

## Frozen Splits & SHA-256 Hashes (Built by `build_data.py`, CPU-only, Zero Model Loads)

All 8 prior scored raw JSONLs were excluded (`deep_name/results_main/{binding_raw,deep_vs_word_raw,followup_raw,raw}.jsonl`, `deep_name/results_step0/raw.jsonl`, `full_loop/results_loop/raw.jsonl`, `full_loop/results_stage1/raw_test.jsonl`, `full_loop/results_v2/raw.jsonl`), including parsing `Fact:/Dato:` names out of `binding_raw.jsonl`'s `msg` field and `made_up` subjects (`7,315` normalized excluded names).

| Split | File | Count | SHA-256 (sorted IDs/names) |
|---|---|---|---|
| **2A-i `map_pool`** | `splits_2a.json` | `5,999` facts / `4,451` subjects (`6` title twins + `447` object/alias hits dropped) | — |
| **2A-i `val`** | `splits_2a.json` | `538` facts / `433` subjects (`215` yrs, `323` words) | `88b92f51ee26825de8440356cad121c0dbe53e2cce26bef4cf1ebd75fc9924fc` |
| **2A-i `test`** | `splits_2a.json` | `1,286` facts / `1,013` subjects (`531` yrs, `755` words) | `422a792c2e3d66f74e321a33f7fd418af3227045d3bf273169697ff35528a874` |
| **2A-ii `val_bind`** | `binding_items.json` | `120` pairs (`240` unique brand-new names, 50/50 yr/word, 50/50 order) | `36e08de268a30f1a2615c0329f358ce7e754521377eb0b7fdbcf033d8171e9ca` |
| **2A-ii `test_bind`** | `binding_items.json` | `240` pairs (`480` unique brand-new names, 50/50 yr/word, 50/50 order) | `d304d859815d9524e546152324e8e6e08b375b0118b7b51f626f1aacb4f5ee0c` |
| **2B `train`** | `items_2b.json` | `400` items (`58` `runner_up_decisive`) | `1412032850abf015941ec88727b13bd354cb3b679f0f150b665b1a3d25a2cda2` |
| **2B `val`** | `items_2b.json` | `240` items (`29` `runner_up_decisive`) | `15698fdd66c502e404463fe0580960c7ed3dcac5a846ea38a4d9f363717cbce3` |
| **2B `test`** | `items_2b.json` | `800` items (`108` `runner_up_decisive`, exact `100` each `h*` A–H) | `d35886a9583974abc2a3afe2529414f57c1d26a955c928252526bc4e587e5b99` |

**Indirect lineage disclosure:** the `1,446` fresh real subjects (`1,824` facts) originated in the old `train` pool that helped fit earlier Exp D/F linear maps. Zero per-item outputs on them were ever scored or inspected. In Thread 2, all `1,446` fresh subjects (plus `6` normalized-title twins and `447` object/alias hits) are strictly excluded from every map fit.  
**Smoke guards (enforced by `assert` in code):**
- `run_2a_names.py --smoke` loads `smoke_fit`/`smoke_val`/`smoke_test` (`237`/`25`/`16` facts, all strictly inside `map_pool`; asserts zero overlap with `val` and `test`).
- `run_2a_binding.py --smoke` loads `smoke_fit[:120]` (inside `map_pool`) and `smoke_bind` (`24` pairs disjoint from `val_bind`/`test_bind`).
- `run_2b_stage0.py --smoke` slices `data["train"][:88]` into `40`/`24`/`24` (asserts all rows have `split == "train"`).

---

## Multiple-Verdict Rule

Thread 2 has **two separate, pre-registered research questions**, each with **2 primary tests** and **Bonferroni-adjusted 97.5% two-sided bootstrap CIs** (`4,000` cluster resamples, `seed=0`):
1. **Part 2A (Subspace Tests):** `2A-i` (`L0→L0` bare-name low-rank vs. full-rank) and `2A-ii` (`L13→L10` `two_fact × low` vs. `two_fact × full`, `unseen_values`, `asked`). Each test uses a **97.5% CI**; overall `2A` is reported as **2A-i verdict** and **2A-ii verdict** separately (any combined "i OR ii" statement uses these 97.5% CIs).
2. **Part 2B Stage 0 (Same-Model Continuous Side-Channel Gate):** `k=1` and `k=4` (winner per `k` picked on `val`). Each test uses a **97.5% CI**; Stage 0 PASS requires passing at least one of the two 97.5%-CI tests. Cross-model 2B is **NOT specified here** and requires a new SPEC amendment + `sub-opus` sign-off if Stage 0 passes (B9).

All other arms, layer pairs, secondary metrics, and test rank curves are **explicitly descriptive**.

---

## Part 2A — Communication Subspace Sweep (`run_2a_names.py`, `run_2a_binding.py`)

### 2A-1. Exact 101-Config Bank (`common.py:build_config_specs`, A1 & A2)

Every map is fit on **centered** token-aligned `(X_c, Y_c)` in `float64` (`G = X_c^T X_c`, `H = Y_c^T Y_c`, `C = X_c^T Y_c`, `λ̄ = λ · tr(G)/d_x`, `γ̄_x = γ · tr(G/N)/d_x`, `γ̄_y = γ · tr(H/N)/d_y`), using Exp D/F's exact character-end-offset rule skipping each text's first token. **Zero hidden CPU pre-filtering:** all **101** configs are evaluated by actual Phi-4 forward pass on `val`:

- **Shared `LAM_GRID` = `[0.01, 0.1, 1.0, 3.0, 10.0]`** (identical for full-rank Ridge and RRR!)
- **Shared `RANK_GRID` = `[16, 32, 64, 128, 256, 512]`** (identical for `rot_r`, `rrr`, `rrr_scaled`, `rcca`, `rcca_scaled`!)
- **Shared `GAMMA_GRID` = `[0.1, 1.0]`** (for `rcca`, `rcca_scaled`)

| Group | Count | Families & Exact Closed Forms |
|---|---|---|
| **Full-rank** | **11** | `ridge(λ)` `B_λ = (G+λ̄I)^{-1}C` (5); `ridge_scaled(λ)` norm-matched to `tr(H)` (5); `rotation` SVD Procrustes scaled `sqrt(tr(H)/tr(G))` (1) |
| **Low-rank** | **90** | `rot_r(r)` top-`r` PCA-basis Procrustes (6); `rrr(λ,r)` **`W = B_λ V_r V_r^T` where `V_r` are top-`r` eigenvectors of `B_λ^T (G + λ̄I) B_λ = B_λ^T C`** (30, A2); `rrr_scaled(λ,r)` norm-matched to `tr(H)` (30); `rcca(γ,r)` `C_xx^{-1/2} U_r U_r^T C_xx^{-1/2} C_xy` (12); `rcca_scaled(γ,r)` norm-matched to `tr(H)` (12) |

Selection on `val` ONLY: `best_full` = argmax over the 11 full-rank configs; `best_low` = argmax over the 90 low-rank configs. Test is read **once** for locked winners, `legacy_ridge_scaled_0.1`, `phi_own`, `random_ortho`, and the descriptive `RANK_GRID` curve of the winning `(family, hp)`.

### 2A-i. Bare-Name Transfer & Spelling Diagnostic (`run_2a_names.py`)

- **Fitting text:** Exp F v2 exact `"The next line is about {subj}.\nFact: <statement>"`, tokens after `"\nFact:"` (`map_pool`, `5,999` facts).
- **Layer pairs (`run_2a_names.py --lp`, one pair per GPU lock hold, C9):** **`L0→L0` (PRIMARY, 97.5% CI)**, `L7→L6` (secondary), `L13→L10` 1-state (secondary — **fitted on last NAME token of `"The next line is about X.\nFact: X"`, C5**). All 101 `val` config rows streamed to `raw.jsonl` (C2, C8). Aligned tokens kept only, `float16` between donor/recipient, peak RSS logged (C4).
- **Scoring:** Exp D's `step0.hit()` reused unchanged (`common.py:hit_expd`, A6).
- **Spelling diagnostic (A7):** 3 candidate echo prompts tested on `map_pool[:80]` with English name text only; highest exact match locked. Run on `english_name`, `phi_own`, `best_full`, `best_low`, `legacy_ridge_scaled_0.1`. Reports `echo_exact`, `echo_cer` (normalized Levenshtein / `len(norm(subject))`), `echo_sim`, `echo_bucket`, and cross-tab `echo_exact × hit`. **Validity rule:** if `english_name` `echo_exact < 0.95` on `val`, the spelling diagnostic is marked **`VOID`** (not reinterpreted).
- **2A-i PASS (`L0→L0`, 97.5% subject-clustered CI):** `hit(best_low) - hit(best_full) >= +0.05` **AND** 97.5% CI lower bound `> 0`. Also reports `hit(best_full) - hit(legacy_ridge_scaled_0.1)` (regularization effect alone).
- **Limit pre-committed (A8):** `L0→L0` is close to a token dictionary; a low-rank win at `L0→L0` is **not** evidence for a mid-layer "communication subspace".

### 2A-ii. Clean 2×2 Factorial `L13→L10` Two-Fact Binding (`run_2a_binding.py`)

- **Items:** `binding_items.json` — `val_bind` (`120` pairs) and `test_bind` (`240` pairs), seed `20261224`, **every invented name used exactly once** (`768` unique names across val/test/smoke, zero overlap with `7,315` excluded names, A5/A6).
- **Fitting corpora (C1 — seeded, relation-stratified token-pair matching: for EACH relation, `k_rel = min(len(single_rel), len(two_rel))` so zero relations are dropped! Per-relation facts & tokens logged):**
  - `single_fact`: **Exp D's exact `ctx()` text** `"<statement> <value>.\nFact: <name>"` (A3 — the exact fit that failed binding!).
  - `two_fact`: `"<stmt1> <stmt2>\nFact: <subj1>"`, paired facts from `map_pool` with distinct subjects and normalized objects, balanced 50/50 order.
- **Placement (C3):** exact Exp D `followup.py` layout: `"Fact:"` (2 tokens) + one `" Entity"` per state + `post`, spliced at `h[:, len(pre):len(pre)+kz]` for every arm including `phi_own`.
- **Execution & memory (C4, C9):** modular CLI (`--vc`, `--mode {ceilings,single_fact,two_fact,refs}`), one corpus/mode per GPU lock hold, aligned tokens only in `float16`, streaming `raw.jsonl` including all 101 `val` configs (C2, C8).
- **Value conditions:** **`unseen_values` (PRIMARY; `3,939` facts / `1,966` pairs with zero `val_bind`/`test_bind` object/alias strings in fit)** and `all_values` (secondary; `5,999` facts / `2,994` pairs).
- **2×2 Cells (`L13→L10`, all 101 configs tuned on `val_bind` per cell):** `single_fact_full`, `single_fact_low`, `two_fact_full`, `two_fact_low`.
- **Anchors & References on `test_bind`:** historical Exp D anchors (`single_fact` `ridge_scaled_lam0.1` and `rotation`), `L7→L6` (`two_fact` and `single_fact`, `ridge_scaled_lam0.1`), `L0→L0` (`two_fact`, `ridge_scaled_lam0.1`), `phi_own_L10`, `phi_own_L6`, `english`, `random_ortho`.
- **2A-ii Verdicts (`unseen_values`, `test_bind`, 97.5% item-clustered CI, A4, C10):**
  - **`UNINFORMATIVE`:** if `phi_own_L10` `asked < 0.80` on `test_bind` (C10).
  - **`NO_COLLAPSE_TO_RESCUE`:** if `single_fact_full` `asked >= 0.50` on `test_bind`, report the `two_low - two_full` contrast only (do NOT label it a rescue, C10).
  - **`SUBSPACE_RESCUE_PASS`:** `phi_own_L10 >= 0.80` **AND** `single_fact_full < 0.50` **AND** `asked(two_fact_low) >= 0.50` **AND** `gap_first` 97.5% CI lower bound `> 0` **AND** `gap_second` 97.5% CI lower bound `> 0` **AND** `asked(two_fact_low) - asked(two_fact_full) >= +0.05` with 97.5% CI lower bound `> 0`.
  - **`CORPUS_RESCUE_ONLY`:** `phi_own_L10 >= 0.80` **AND** `single_fact_full < 0.50` **AND** `asked(two_fact_full) >= 0.50` **AND** `gap_first` & `gap_second` 97.5% CI lower bounds `> 0` **AND** `not SUBSPACE_RESCUE_PASS`.
  - Reports 2×2 interaction `(two_low - two_full) - (single_low - single_full)` and full `years`/`words` splits.

---

## Part 2B — Continuous Uncertainty Side-Channel, Stage 0 Same-Model Gate (`run_2b_stage0.py`)

**Terminology honesty (B8):** Because `E_2` is recipient B's own local evidence (not a text stream sent by A), Part 2B tests a **continuous uncertainty side-channel**, NOT a dual-stream protocol.  
**Bit-bandwidth disclosure:** `1` `fp16`/`bf16` Phi-4 vector (`d=3072`) = **`49,152` bits** vs. `1` discrete token (`vocab=200,029`) ≈ **`17.6` bits** (~`2,790×` raw bit capacity). Comparisons are **same slot/token budget (`k ∈ {1, 4}`)**, NOT same bit bandwidth.

### 2B-1. Fixed Generator, Prompt & Source (B1, B7, B10)

- **Generator (`build_data.py`, seed `20261225`):** `y_true ~ Uniform{A..H}`, `ll_a = round(N(0,1) + 0.8·e_y, 1)`, `ll_b = round(N(0,1) + 0.8·e_y, 1)` (deterministic filter: unique argmax in `ll_a`, `ll_b`, and `ll_a + ll_b`). Exact `100` each `h* ∈ {A..H}` in `test` (`n=800`). `runner_up_decisive` (`h* ≠ argmax(p_a)` AND `h* ≠ argmax(p_b)`): **`108` in `test`** (`>= 100` asserted). Mean `top1_a_prob = 0.3223`, mean `entropy_a = 2.6212` bits.
- **Exact posterior:** `p_a = softmax(0.8·ll_a)`, `p_b = softmax(0.8·ll_b)`, `p_joint = softmax(0.8·(ll_a + ll_b))`.
- **Single source for ALL arms (B7):** Agent A (`Phi-4`) reads `E_1` once and outputs raw logits over `' A'..' H'`. Its softmax **`p_A`** generates **every** text format AND `soft_embed_k1`/`soft_embed_k4`. Every message arm receives a matched one-line `Format: ...` description.
- **Exact in-context token counts verified on ALL `1,440` items (Phi-4 tokenizer right after `Partner message:\n`, B2):**
  - `k = 1` text formats: `t1_top1` (`" B"`, max `1` tok), `t1_top2_pair` (`"BD"`, all 56 ordered pairs verified `1` tok!).
  - `k = 4` text formats: `t4_top4_ranked` (max `4`), `t4_full_rank` (truncated trailing letters if needed so max `4`; `571/1440` truncated to 6–7 letters), `t4_packed_8` (`8` rounded tenths digits, max `3`), `t4_packed_8_rel` (`8` digits scaled so `top1 = 9`, max `3`, C6), `t4_pair_8dig` (top-2 pair + `8` digits, max `4`), `t4_packed_12` (top-4 `(index 0=A..7=H, 2-digit pct)`, explicitly stated in prompt, max `4`, C6), `t4_top2_pct` (max `4`), `t4_top2_pct_nospace` (`"B32D21"`, max `4`, C6), `t4_top2_tier` (max `4`).
  - Descriptive arm (C7): `desc_true_pa_k{1,4}_{best_arm}` (best text format built from **true generative `p_a`**). Pre-committed wording: a win over self-made text only establishes *"beats text made from Phi-4's own softmax output"*; compare against `desc_true_pa` to check whether `hidden_splice` carried extra `E_1` signal. All continuous `val` candidate rows are streamed to `raw.jsonl` (C2, C8).
  - Uncapped ceilings: `full_text_probs` (`"A:0.05 ... H:0.12"`), `oracle_e1_e2` (raw `ll_a` table).

### 2B-2. Ideal-Observer Headroom Table (Test, `n=800`, Pure Math from `splits_meta.json`, B6)

| Format | `acc` | `KL(p_joint \|\| q)` | `runner_up_acc` (`n=108`) |
|---|---|---|---|
| `no_msg` | `0.5150` | `0.2385` | `0.0000` |
| `t1_top1` (`k=1`) | `0.7400` | `0.1180` | `0.0000` |
| `t1_top2_pair` (`k=1`) | `0.7887` | `0.0782` | `0.4444` |
| `t4_top2_tier` (`k=4`) | `0.8113` | `0.0719` | `0.5093` |
| `t4_top4_ranked` (`k=4`) | `0.8500` | `0.0441` | `0.6296` |
| `t4_top2_pct` (`k=4`) | `0.8600` | `0.0565` | `0.5741` |
| `t4_full_rank` (`k=4`) | `0.8600` | `0.0317` | `0.5926` |
| `t4_packed_8` (`3 tok`) | `0.8912` | `0.0339` | `0.6389` |
| `t4_pair_8dig` (`4 tok`) | `0.8912` | `0.0339` | `0.6389` |
| `t4_packed_12` (`4 tok`) | `0.9725` | `0.0169` | `0.9537` |
| `full_text_probs` (ceiling) | `1.0000` | `0.0000` | `1.0000` |

### 2B-3. Exact Continuous Arm Definitions (0 SGD, Zero Fitted Readouts)

- **`soft_embed_k1` (`L0`, `k=1`):** `z = Σ_h p_A[h] · E_phi[" " + h]`, rescaled to mean norm of `E_phi[" " + A..H]`.
- **`hidden_splice_k1` (`L ∈ {0, 6, 10, 16, 22, 26}`, `k=1`):** Agent A's residual state entering layer `L` at the final prompt token after reading `E_1`. Best `L` picked on `val` only.
- **`soft_embed_k4` (`L0`, `k=4`):** top-4 hypotheses in descending `p_A` order; `z_j = (p_A[h_j] / p_A[h_1]) · E_phi[" " + h_j]`.
- **`hidden_splice_k4` (`L ∈ {0, 6, 10, 16, 22, 26}`, `k=4`):** Agent A's residual states entering layer `L` at the last 4 prompt tokens after reading `E_1`. Best `L` picked on `val` only.

### 2B-4. Primary Metric, Controls, Headroom Gate & Verdict (B3, B4, B5, B6)

- **Primary metric (ONE metric fixed):** **`KL(p_joint || softmax(log_q_B / T_arm))`** (lower is better), where `T_arm ∈ [0.05, 20.0]` is ONE scalar temperature per arm fitted on `val` ONLY (`common.py:fit_temperature`). Redundant `soft_kl` deleted.
- **Best text comparator (B3):** for each `k ∈ {1, 4}`, `best_k_text` is the **lowest `val` temp-calibrated KL among ALL formats `<= k` tokens, digit codes included**.
- **Headroom rule (B6, checked on `val`):** for each `k`, `full_text_probs` must have lower `val` `KL_temp` than `best_k_text` **AND** `acc(oracle_e1_e2) - acc(t1_top1) >= 0.15`. If not → verdict for that `k` is **`UNINFORMATIVE`** (neither PASS nor FAIL).
- **Controls (for each winner `k`, all calibrated with their own `val` temperature):** `no_msg`, `zero_vec`, `mean_vec` (`train` mean), `wrong_item_vec` (`train` donor, `donor_id` logged), `random_vec` (norm-matched Gaussian), `top1_matched_diff_dist` (same-argmax `train` donor maximizing `L1(p_A, p_donor)`, `donor_id` logged), `argmax_mean_vec` (mean of `train` vectors with identical `argmax(p_A)`).
- **PASS for `k ∈ {1, 4}` (97.5% item-clustered CI):** `headroom_k == True` **AND** `97.5% CI upper bound of (KL_cont - KL_best_k_text) < 0` **AND** point-estimate `acc(cont) >= acc(best_k_text)` **AND** `97.5% CI upper bound of (KL_cont - KL_ctrl) < 0` for **ALL 7 controls** (`no_msg`, `zero_vec`, `mean_vec`, `wrong_item_vec`, `random_vec`, `top1_matched_diff_dist`, `argmax_mean_vec`).
- **Stop rule:** if `STAGE0_OVERALL != "PASS"`, STOP Part 2B cleanly. Zero cross-model runs.

---

## Dated Amendments & Protocol Deviations (Post-Smoke Audit, Round 4)

1. **Part 2B Stage 0 Protocol Deviation & Final Result (2026-12-23):**
   - When `run_2b_stage0.py --smoke` was invoked, its import of `build_data.format_text_codes` ran a top-level `sys.argv = ["x"]` inside `build_data.py`, wiping `--smoke` before `argparse` parsed it. As a result, `run_2b_stage0.py` executed the **full** Stage 0 run (`train=400`, `val=240`, `test=800`, `35,600` rows in `results_2b_stage0/raw.jsonl`, zero edits after results).
   - **Lock timing (exact from `task-155.log`):** `lock_wait_s = 700.5s` (`11m40.5s`), `lock_hold_s = 1992.5s` (`33m12.5s`, **exceeded the 30-min cap by 3m12.5s**), total `wall_seconds = 2692.98s` (`44m53.0s`).
   - **Outcome (independently recounted by `sub-opus`, `AUDIT_r4.md`):** **`STAGE0_OVERALL = UNINFORMATIVE`** for both `k=1` and `k=4` (`full_text_probs` val KL `0.3514` > `t1_top2_pair` `0.2902` and `t4_top2_tier` `0.2857`; `oracle - t1_top1` acc `+0.179`). **2B STOPS; val and test items are SPENT.** Descriptive note only: `soft_embed_k4_L0` (scaled letter embeddings, NOT hidden states; all `hidden_splice` val KL `0.377–0.419` vs `no_msg` `0.379`) had lower test KL than `t4_top2_tier` (`-0.0167 [-0.0252, -0.0083]`) and all 7 controls, while `desc_true_pa` beat it by `0.032 [0.020, 0.044]`.
   - The `sys.argv` bug in `build_data.py` is fixed (restores `sys.argv` after importing `step0`).
2. **E1 Echo Prefix Amendment (2026-12-23, made after seeing 2A-i smoke val):**
   - On 2A-i smoke val (`n=25`), raw `echo_exact = 0.72` solely because Phi-4 dropped `"the novel "` / `"the film "` prefixes (prefix-stripped exact = `1.00`). Approved by `sub-opus`: report **BOTH** raw and prefix-stripped (`^(the )?(novel|film|book) `) metrics, strip output AND target then re-run `norm()` after stripping, same rule for every arm. The `0.95` validity gate uses the **stripped** score; if it fails on full `val`, `VOID` stands.
3. **E2–E7 & F1–F3 Operational Amendments (2026-12-23):**
   - Keep `batch=48` for `names` (`batch=32` for `binding`).
   - Time-sliced resume: release GPU lock cleanly after `25 min` (`1500s`) hold; after `val` completes, release lock unless hold `< 300s` so `test` runs in its own hold (`F1`).
   - Write `test_started.flag` before test pass; if it exists without `test_done.flag`, rename old `raw.jsonl` to `raw.partial_<n>.jsonl` and log rerun (`F2`).
   - `val_progress/meta.json` stores `input_hash`, `common_sha256`, and `script_sha256`; refuses to start if `val_progress/` exists without `--resume` or if any hash differs (`F3`).
   - Winner selection only after all 101 configs have complete `val` rows (fixed config order for ties); `test` runs once in its own final stage.
   - Explicit `--full` or `--smoke` required (no implicit default); refuse to overwrite completed full outputs; print mode, item counts, and split hashes before taking lock; write `mode` and `smoke` in every row.
   - Stop cleanly if process peak RSS `> 18.0 GB`. Log `lock_wait_s` and `lock_hold_s` separately.
   - **Round 6 Memory Caps & Pause (2026-12-23, pre-1:30 AM ET Dec 24 hold):**
     - `mx.set_cache_limit(2 GB)` & `mx.set_memory_limit(16 GB)` before any model load; `mx.clear_cache()` after each config; `18.0 GB` RSS stop; `avail_mem_gb() >= 40.0 GB` check before AND after acquiring GPU lock (`vm_stat` `free + inactive + speculative`); `--stop-by HH:MM` checked before waiting, while polling lock, right after acquiring lock, and after each config. Batch sizes unchanged (`48` names, `32` binding).
     - Pre-cap F1–F3 dual resume proofs PASSED (`results_f_names_full` vs `resumed`: `2,742/2,742` exact match; `results_f_bind_full` vs `resumed`: `1,272/1,272` exact match).
   - **Updated code SHA-256 (post Round 6 caps; to be re-verified by 1 capped smoke per script matching `results_f_*` after 1:30 AM ET Dec 24 before FULL starts):**
     - `common.py`: `e81dc367810edf2610c102187fbfc69294cafa2d9f08fe316ca71e8c8221720d`
     - `run_2a_names.py`: `de8d10b2544f8d329cc115c247407917fc16d1af6d82816098335a03d883e72f`
     - `run_2a_binding.py`: `21efcea0433791d37284d0329d6c4a7232808886f920e2167b5208a76db62143`
     - `merge_2a_binding.py`: `c8d15fa015ef99c78400f5f01de2c176f9fe9db7c5d3c2bcfb18a9ed0aa3d7b2`
4. **Operational Note — E6 RSS Stops on Extraction/Fit Holds (2026-12-24):**
   - Because `summary.json` records only the final resumed process's peak RSS, all three initial extraction-plus-fit spikes that cleanly triggered the `E6` `18.0 GB` guard (right after saving verified `state_cache/` cleanly) and resumed at `13.2–13.4 GB` flat are logged explicitly here. Limit was NOT raised:
     - `names/L0_to_L0` (`76,040` pairs): `18.453 GB` (cache `16.604 GB`, lock released at `36.1s`).
     - `binding/all_values_single_fact` (`93,653` pairs): `19.482 GB` (cache `17.566 GB`, lock released at `83.6s`).
     - `binding/all_values_two_fact` (`93,653` pairs): `19.384 GB` (cache saved cleanly, auto-resumed at `13.30 GB`).

---

## Raw JSONL Schemas (One Row per Item per Arm)

- **`results_2a_names/raw.jsonl`:** `item_id`, `cluster_id` (`subject`), `split`, `layer_pair`, `arm`, `config`, `relation`, `is_year`, `want`, `aliases`, `got`, `hit`, plus (on echo arms) `echo_raw`, `echo_exact`, `echo_cer`, `echo_sim`, `echo_bucket`.
- **`results_2a_binding/raw.jsonl`:** `item_id`, `cluster_id`, `split`, `value_cond`, `corpus`, `layer_pair`, `arm`, `config`, `relation`, `is_year`, `asked_first`, `name_a`, `want`, `other`, `got`, `hit_asked`, `hit_other`.
- **`results_2b_stage0/raw.jsonl`:** `item_id`, `cluster_id`, `split` (includes `val` AND `test`, plus `agent_a_e1`), `arm`, `config`, `k_budget`, `layer`, `h_star`, `p_joint_8`, `runner_up_decisive`, `log_probs_8`, `probs_8`, `pred`, `raw_text`, `donor_id`, `msg_text`, `msg_tokens`.
