# Portable memory cartridges: multi-layer MEMIT, contrastive keys, and cross-model transfer

**Primary artifacts:** [SPEC.md](../experiments/memory_cartridge/SPEC.md), [REPORT.md](../experiments/memory_cartridge/REPORT.md), [AUDIT_NEON_HIGH.md](../experiments/memory_cartridge/AUDIT_NEON_HIGH.md), [results_stage0/](../experiments/memory_cartridge/results_stage0/), [results_stage1/](../experiments/memory_cartridge/results_stage1/).

## Abstract

Experiment 3 (`experiments/memory_cartridge/`) evaluates whether closed-form, zero-gradient MLP weight edits can store 20 simultaneous facts in a single 4B model without cross-name interference, and whether those edits transfer from `Qwen3-4B-Instruct-2507` into `Phi-4-mini-instruct` via fact-free neutral alignment maps. All 44,660 raw evaluation rows (14,980 in Stage 0 and 29,680 in Stage 1), 416 projection maps, and 7 cryptographic split locks passed an independent CPU audit with zero grading or arithmetic discrepancies ([AUDIT_NEON_HIGH.md](../experiments/memory_cartridge/AUDIT_NEON_HIGH.md)).

Inside `Phi-4-mini` (Stage 0, 140 fresh entities in 7 groups of 20), 6-layer iterative MEMIT with contrastive background covariance (`C_bg`, `beta = 50`, `center = True`, `rho = 0.1`, `alpha = 1.5`) passed every pre-registered gate: `79.3%` [70.0, 87.9] bare-name recall (`q0`), `68.1%` [59.3, 76.7] paraphrase recall (`para`), `1.19%` held-out leak (`+0.5` pt rise), `0.00%` in-stack leak, and `2.14` pts mean real-fact collateral damage. Paired cluster-bootstrap ablations show that the joint Gram solve drove the stacking recall recovery (`12.1%` summed to `75.0%` joint on a single layer; `27.1%` to `79.3%` across 6 layers), while `C_bg` drove held-out leak suppression on `dev`. Multi-layer `[6..11]` iterative MEMIT did not statistically separate from single-layer `L8` joint solve on `s0` recall (`+4.29` pts, `p = 0.260`), paraphrase (`-2.38` pts, `p = 0.300`), or collateral (`-0.86` pts, `p = 0.298`).

Across models (Stage 1, `Qwen3-4B` to `Phi-4-mini`, 140 fresh entities, zero gradients), multi-layer spread, `C_bg` (`beta > 0`), and Qwen layers past `L11` all degraded transfer on `dev`. Under pre-registered Amendment 3, locked Stage 1 reverted to single-layer `q11 -> p8` (`M = 1`, `beta = 0.0`) using a fact-free entity-residual key map (`bg_delta_r10`) with `center = True` and a `prose_only/rotation` value map (`M_out`). On `s1`, this configuration passed `TRANSFER = TRUE` and beat the Thread 3 baseline on every primary metric: `q0` `35.7%` vs `27.1%` (`p = 0.0098`), `para` `31.4%` vs `21.0%` (`p = 0.0002`), single-edit collateral `0.03` pts, whitened key cosine `0.3092` vs `0.1073`, and held-out leak `8.57%` vs `11.90%` (`p = 0.0062`). Both stricter Stage 1 verdicts failed: `NAME_SPECIFIC = FALSE` (`+7.4` pt leak rise against a `< 5.0` pt bar) and `STACKS = FALSE` (`9.3%` `q0` recall and `8.71` pts collateral at 20 stacked edits). Direct CPU reconstruction from `s1_vecs.npz` proves that residual key error (`wcos = 0.3092`, Gram condition number `17.28` vs `3.64`) combined with uncancelled background mean (`beta = 0.0`, `max|mu_bg * K1_tr| = 0.2712`) collapses 20-edit inference-time signal-to-noise ratio (SNR) to `0.671` (compared to `4.613` for `phi_own_stack20`). Fixing the noisy value map `M_out` (`cos = 0.4201`, centered `R^2 = -0.7288`) alone will not pass `NAME_SPECIFIC` or `STACKS`; both value alignment and sharper, background-orthogonal cross-model keys are required.

---

## 1. Motivation and Thread 3 baseline limits

Zero-gradient fast-weight editing can inject a novel fact into a language model without fine-tuning or prompt tokens, yet Thread 3 (`experiments/fast_engram/`) ended at two audited engineering walls ([SPEC.md](../experiments/memory_cartridge/SPEC.md)). In Thread 3, single-layer `L8` edits (`q11 -> p8`, `prose_only/rotation`, `lambda = 0.001`, `alpha = 4.0`, `beta = 0.0`) passed cross-model `TRANSFER = TRUE` (`43.7%` `q0`, `32.9%` `para`, `0.73` pts collateral), but failed both specificity and stacking:

1. Cross-name leakage (`NAME_SPECIFIC = FALSE`): transferred single edits leaked to other invented names of the same relation at `15.5%`, and `Phi-4-mini`'s own `L8` edits leaked at `15.9%`.
2. Stacking collapse (`STACKS = FALSE`): stacking 20 transferred edits collapsed to `4.3%` `q0` / `2.9%` `para` with `19.43` pts collateral when summed (and `15.0%` / `9.3%` with `11.00` pts collateral when solved jointly). Even `Phi-4-mini`'s own 20-edit stack fell to `28.3%` with `4.0` pts collateral.
3. Weak cross-model key alignment and layer-grid truncation: Thread 3's whitened key cosine between mapped Qwen keys and Phi keys was `0.110`, and its Qwen layer search stopped at `L11` (the upper edge of `[7, 9, 11]`).

Experiment 3 (`experiments/memory_cartridge/`) tested two hypotheses under a strict gating protocol. Stage 0 ran on `Phi-4-mini` alone before loading `Qwen3-4B`, testing whether multi-layer MEMIT spread (`M in {4, 6}`), damped dual batch normal equations, and a fact-free contrastive background covariance `C_bg` solve both walls inside one model. Only after an independent audit confirmed Stage 0 passed all gates (`GATE = TRUE`) did Stage 1 load `Qwen3-4B` to test zero-gradient cross-model transfer on a separate held-out split (`s1`). A conditional Stage 2 stretch arm (rank-4 behavioral LoRA projection) was pre-registered only if Stage 1 passed all gates and was not executed.

---

## 2. Mathematical formulation

All edits modify MLP output projection weights `down_proj` in closed form with zero gradient steps on either model ([SPEC.md](../experiments/memory_cartridge/SPEC.md), [memit.py](../experiments/memory_cartridge/memit.py), [engine.py](../experiments/memory_cartridge/engine.py)).

### 2.1 Multi-layer dual Woodbury MEMIT and contrastive preconditioner

For a target layer window `L = [l_0, ..., l_{M-1}]` (`M in {1, 4, 6}`) and a batch of `N` facts (`N in {1, 5, 20}`), the target hidden state `z_e*` at the final window layer `l_end = l_{M-1}` is the mean post-layer representation of real donor entities sharing the same `(relation, object)` value, captured at the last subject token of `Fact: {subject}`.

In `iterative` mode, the solver updates layers `i = 0, ..., M-1` sequentially:
1. Run a forward pass on the `N` entities with prior updates `Delta W_{l_0..l_{i-1}}` active to capture keys `K_i` (`N x d_ff`, `down_proj` inputs at the last name token averaged over 6 `WRITE_CTX` templates) and current final-layer states `h_i` (`N x d_model`).
2. Compute the remaining layer-wise value delta `R_i = alpha * (z* - h_i) / (M - i)`. In `static` mode, all layers use `R_i = (alpha / M) * (z* - h_0)` without intermediate forward recomputation so each layer maps 1-to-1 for cross-model transfer.

To suppress off-target firing on unfamiliar proper nouns, Stage 0 computes two fact-free statistics on `bg_entities.jsonl` (120 disjoint synthetic names, 20 per relation) across all 6 `WRITE_CTX` templates at each layer `l`:
- `C_bg(l)`: the second moment of `down_proj` inputs `a` across `bg` names, trace-normalized by `tr(C_neutral) / tr(C_bg)`.
- `mu_bg(l, rel)`: the relation-specific mean `down_proj` input across the 20 `bg` names of relation `rel`.

When `center = True`, the solver subtracts `mu_bg(l_i, rel_e)` from `K_i[e]` during key construction only (`K_c = K - mu_bg`). At inference time, the factored forward pass never subtracts `mu_bg`: it evaluates `r + (a_raw @ K_eff^T) @ R` on raw activations `a_raw`, making it algebraically identical to dense weight addition `down_proj.weight += R^T @ K_eff` (Amendment 1 in [SPEC.md](../experiments/memory_cartridge/SPEC.md)).

The contrastive preconditioner and damped dual Woodbury normal equation (solved in `float64`) are:

```text
C_0(l)   = C_neutral(l) + beta * (tr(C_neutral) / tr(C_bg)) * C_bg(l) + lam * (tr(C_neutral) / d_ff) * I
Z_i      = K_i @ C_0(l_i)^(-1)                                         (N x d_ff)
G_i      = Z_i @ K_i^T                                                 (N x N)
K_eff(i) = (G_i + rho * mean(diag(G_i)) * I_N)^(-1) @ Z_i              (N x d_ff)
Delta W  = R_i^T @ K_eff(i)                                            (d_model x d_ff)
```

When `M = 1`, `beta = 0`, `center = False`, and `rho = 0`, this reduces exactly to Thread 3's single-layer `whiten()` formulation. For `N = 20`, `G_i` is a `20 x 20` matrix.

### 2.2 Cross-model residual key alignment and Stage 1 pivot

Stage 1 constructs edits in `Qwen3-4B` and projects both keys and value deltas into `Phi-4-mini` without exposing `Phi-4-mini` to `s1` entity names or `s1` donors. Original `SPEC.md` and Amendment 2 proposed projecting `M in {4, 6}` consecutive Qwen layers (scanning `q_end in {11, 14, 17, 20, 23, 26}`) into Phi's Stage 0 window with `C_bg` active (`beta > 0`).

Dev-only tuning prior to opening `s1` surfaced three geometric obstacles that forced Amendment 3 ([SPEC.md](../experiments/memory_cartridge/SPEC.md)):
1. Heavy `C_bg` whitening (`beta = 50`, and even `beta = 0.5`) amplified orthogonal mapping error whenever cross-model cosine was below `1.0`, collapsing whitened key cosine from `0.400` to `0.086`.
2. Although `Qwen3-4B`'s own factual recall peaked past `L11` (`qwen_diag_M4_end*` on `dev`: `L11` `70.8% / 45.4%`, `L14` `73.6% / 58.8%`, `L17` `79.2% / 51.9%`, `L20` `79.2% / 48.6%`), projecting `q17-q20` value deltas into Phi `p8` lost `14` to `19` pts because later Qwen deltas rotate out of Phi's early-mid value subspace.
3. Fitting a dedicated ridge map `bg_delta_r10` directly on entity residuals (`mid_q - mu_bg_q -> mid_p - mu_bg_p`, using 96 train `bg` names and 24 held-out `bg` names, strictly fact-free) raised within-relation unseen entity cosine to `0.419` (`bg_cos_c = 0.451` at `q11 -> p8`, compared to `0.190-0.208` for `prose_only/rotation`).

Consequently, locked Stage 1 (`results_stage1/locked.json`) abandoned multi-layer MEMIT (`M = 4..6`), `C_bg` (`beta = 50`), and deeper Qwen layers (`> L11`). The locked Stage 1 system is a single-layer edit (`M = 1`, `q11 -> p8`) with `key_map = bg_delta_r10`, `v_map = prose_only/rotation`, `center = True`, `beta = 0.0`, `lam = 0.01`, `rho = 0.1`, and `alpha = 3.0`.

---

## 3. Data construction, disjointness locks, and provenance

All datasets were generated on CPU by [build_data.py](../experiments/memory_cartridge/build_data.py) (`seed = 20261226`) and SHA-256 locked in [splits.json](../experiments/memory_cartridge/splits.json) before any GPU run. Queries follow [common.py](../experiments/memory_cartridge/common.py): `q0` (bare entity name) and `p1-p3` (three held-out paraphrases whose prefixes before the name differ from `WRITE_CTX`), decoded greedily for 12 new tokens and graded on the first line by both `appears_in` and `starts_with` (with `starts_with` used for real collateral facts). All 95% confidence intervals use 10,000-draw cluster bootstrap over distinct `(relation, object)` target-value clusters (`seed = 0`; seed sensitivity across 5 seeds was `<= 0.7` pts).

| Split | Rows | Distinct values | Purpose | Verified SHA-256 |
|---|---:|---:|---|---|
| `dev` | 72 | 36 | Tuning, dev lock, smoke runs (3 groups of 20) | `33af4271b552a8bb5b4d971469bd759b53abc7f4bd12b2be0ba2d72b7dc81af6` |
| `s0` | 140 | 70 | Stage 0 Phi-4-mini gate (7 groups of 20) | `84a9b4c3cbec696b969efca5bec11828b230c1c8be808cac445d539dbe0ea6be` |
| `s1` | 140 | 70 | Stage 1 cross-model test (7 groups of 20) | `f078333b52bc14d4d70164d5245e0038c2ce362dc349955a7d015b2ce5c2c4bf` |
| `bg` | 120 | 0 | Fact-free synthetic names (20/rel) for `C_bg`, `mu_bg`, `bg_delta` | `0311827f02b462b12461ad3c88d9148921ccb47e3ea234b048012a2eadbba1ce` |
| `real_dev` | 100 | n/a | Collateral tuning (`validation`, Phi-known) | `6a6c2e2ad778993f036555b85aa2fef3e083f2be59524f51b736ce4b9af0a549` |
| `real_test` | 100 | n/a | Collateral test (`test`, Phi-known: 52 same-6, 48 other-10) | `389107f2ba3454bb3977d07659a3c1f86d6dcb0a8c8904682b996a96fa916dc0` |
| `donors` | 1,100 | 176 | Real `train` facts known by both models (`>= 2` donors/value) | `691d067c1a3f4531bc3c956e06d870ad17f0c52a368851c25053992b5deb7b0b` |

### Disjointness verification and donor-bank disclosure

The independent CPU audit ([AUDIT_NEON_HIGH.md](../experiments/memory_cartridge/AUDIT_NEON_HIGH.md)) cross-checked all 472 invented names (`352` target + `120` `bg`, `806` unique non-prefix words) and all 200 real collateral facts against Thread 3 (`experiments/fast_engram/`) and six prior experiment directories (`deep_name`, `full_loop`, `concept_gap`, `subtext`, `subtext_v2`, `stranger`):

- Zero internal duplicates across all 472 names and 806 invented words.
- Zero overlap with Thread 3 on full names, individual words, last-4 character suffixes, or syllable banks (`A_NEW`, `B_NEW`).
- Zero case-insensitive substring occurrences of any of the 806 invented words across all seven prior experiment directories.
- Zero `fact_id` or normalized-subject overlap between `real_dev`, `real_test`, Thread 3 `real_facts.jsonl`, and `donors.jsonl`.

One shared resource requires explicit disclosure: `donors.jsonl` (1,100 rows, 176 `(relation, object)` values from the `deep_name` train split with `>= 2` donors known by both models) is byte-for-byte identical to Thread 3's `donors.jsonl`. Within Experiment 3, `(relation, object)` clusters have zero overlap across `dev` (36), `s0` (70), and `s1` (70). Because the 176 values are reshuffled from Thread 3's pool, `s1` shares 17, 26, and 27 `(relation, object)` values with Thread 3's `dev`, `s0`, and `s1` splits respectively. This introduces zero entity, name, collateral, or Phi-side donor leakage (Phi never sees `s1` names or `s1` donors during Stage 1 transfer), though relation-level difficulty patterns across the 6 relations were already known from Thread 3.

### Zero-peeking and hash integrity

Independent verification confirmed zero test-set peeking and intact artifacts:
- All 7 split hashes, all 416 Stage 1 `.npz` projection maps (`maps_sha256.json`), and all 10 Stage 1 code hashes (`code_hashes_stage1.txt`) match current disk state exactly.
- Filesystem timestamps confirm strict chronological locking: Stage 0 `locked.json` (`15:38:06`) predates `s0` execution (`16:49:21`), and Stage 1 Amendment 3 (`21:03:45`), `run_s1_final.py` (`21:03:46`), and `results_stage1/locked.json` (`21:03:50`) all predate `qs1` opening `s1` (`21:04:11`).
- Independent raw-JSONL re-grading across all 14,980 Stage 0 rows and 29,680 Stage 1 rows found zero `golds` mismatches, zero `hit` / `hit_start` / `hit_other` discrepancies, and zero metric or CI discrepancies against `verdict.json`.
- Correction to [REPORT.md](../experiments/memory_cartridge/REPORT.md) line 73: the printed 57-character hash for `results_stage0/leak.jsonl` omitted 7 hex characters. The true 64-character SHA-256 on disk is `d492d1707af994d89322978b254d57db23c56c09d81a5be17a1c1b8d74fdbee3`.

---

## 4. Stage 0 evaluation: same-model 20-edit stacking on Phi-4-mini

Stage 0 passed every pre-registered gate on `s0` (`GATE = TRUE`, `n = 140` = 7 groups of 20). The locked configuration (`iterative [6..11]`, `center = True`, `beta = 50`, `lam = 0.01`, `rho = 0.1`, `alpha = 1.5`) retained `99.1%` of single-edit recall at 20 stacked edits (`79.3%` vs `80.0%`), held held-out leak to `1.19%` (`+0.5` pt rise vs `< 3.0%` gate), achieved `0.00%` in-stack leak (`0/140` entities, `0/578` pairs), and kept real-fact collateral damage at `2.14` pts (`p95 = 3.7`, `worst = 4.0` vs `< 3.0` pts gate). The locked diagnostic static configuration (`static [5..8]`, `center = False`, `beta = 50`) performed similarly (`76.4%` `q0`, `68.6%` `para`, `1.19%` / `0.00%` leak, `1.43` pts collateral).

### 4.1 Complete Stage 0 results (`s0`, `n = 140`)

| Arm | `q0` [95% CI] (`start`) | `para` [95% CI] (`start`) | Held-out leak | In-stack leak (ent / pair) | Col mean (p95 / worst) | Col same-6 / other-10 / obj-disj |
|---|---:|---:|---:|---:|---:|---:|
| **`memit_stack20`** (GATE) | **79.3** [70.0, 87.9] (79.3) | **68.1** [59.3, 76.7] (67.9) | **1.19%** (+0.5) | **0.00% / 0.00%** | **2.14** (3.7 / 4.0) | `-0.55` / `+5.06` / `+1.14` |
| `memit_stack20_real_weights` | 79.3 [70.0, 87.9] (79.3) | 68.8 [60.5, 77.1] (68.3) | n/a | n/a | n/a | n/a |
| `memit_static_stack20` (`[5..8]`) | 76.4 [67.1, 85.0] (76.4) | 68.6 [59.8, 76.9] (68.6) | 1.19% (+0.5) | 0.00% / 0.00% | 1.43 (4.4 / 5.0) | `+0.55` / `+2.38` / `+0.97` |
| `memit_stack5` (`N = 5`, 28 grps) | 80.0 [70.7, 88.6] (80.0) | 69.8 [61.2, 78.1] (69.3) | n/a | n/a | 0.57 (3.0 / 6.0) | `-0.96` / `+2.23` / `+0.12` |
| `memit_single` (`N = 1`) | 80.0 [70.7, 88.6] (80.0) | 68.6 [60.0, 77.1] (68.6) | n/a | n/a | n/a | n/a |
| `memit_single_sum` (`N = 20` sum) | 27.1 [18.6, 36.4] (26.4) | 27.1 [20.5, 34.5] (27.1) | n/a | 7.14% / 1.73% | 15.71 (29.8 / 34.0) | `+13.19` / `+18.45` / `+14.77` |
| `single_layer_t3_single` (`L8`) | 75.0 [65.0, 84.3] (75.0) | 69.3 [60.5, 77.6] (68.8) | n/a | n/a | n/a | n/a |
| `single_layer_t3_stack20_joint` | 75.0 [65.7, 83.6] (74.3) | 70.5 [62.1, 78.1] (69.5) | Not measured | 0.71% / 0.17% | 3.00 (5.0 / 5.0) | `+0.82` / `+5.36` / `+2.11` |
| `single_layer_t3_stack20_sum` | 12.1 [6.4, 18.6] (12.1) | 12.6 [7.9, 17.9] (11.7) | n/a | 7.14% / 1.73% | 5.14 (6.7 / 7.0) | `+1.92` / `+8.63` / `+3.57` |
| `unmodified` | 3.6 [0.7, 7.1] (3.6) | 1.9 [0.5, 3.8] (1.9) | 0.71% (base) | 5.71% / 1.38% (base) | 94.0% base acc | n/a |
| `stack20_random_value` | 3.6 [0.7, 7.1] (3.6) | 2.1 [0.5, 4.3] (2.1) | n/a | n/a | n/a | n/a |
| `stack20_wrong_entity` | 0.0 [0.0, 0.0] (0.0) | 1.2 [0.0, 3.1] (1.2) | n/a | n/a | n/a | n/a |
| `stack20_wrong_value_swap` | 2.9 [0.7, 5.7] (2.9) | 2.1 [0.5, 4.5] (2.1) | n/a | n/a | follows other: 29.64% | n/a |
| `english_explanation` (ceiling) | 97.9 [94.3, 100.0] (97.9) | 95.0 [92.4, 97.4] (91.9) | n/a | n/a | n/a | n/a |

Margin of `memit_stack20` over the best control (`max(unmodified, stack20_wrong_entity, stack20_random_value)`) is `+75.7` [66.4, 84.3] pts on both `q0` and `q0_start`.

### 4.2 Causal attribution: joint Gram solve vs `C_bg` vs multi-layer spread

Paired cluster-bootstrap comparisons on `s0` (10,000 draws over 70 target-value clusters; collateral paired over 100 `real_test` facts averaged across 7 groups) separate the three mechanisms cleanly ([AUDIT_NEON_HIGH.md](../experiments/memory_cartridge/AUDIT_NEON_HIGH.md)):

| Comparison (`A - B`) | `q0` diff [95% CI] (`p`) | `para` diff [95% CI] (`p`) | Collateral diff [95% CI] (`p`) |
|---|---:|---:|---:|
| `memit_stack20` vs `single_layer_t3_stack20_joint` | `+4.29 [-2.14, +11.43]` (`0.260`) | `-2.38 [-6.67, +1.90]` (`0.300`) | `-0.86 [-2.29, +0.57]` (`0.298`) |
| `memit_stack20` vs `memit_static_stack20` | `+2.86 [-2.14, +7.86]` (`0.296`) | `-0.48 [-4.76, +3.81]` (`0.878`) | `+0.71 [-1.57, +3.29]` (`0.578`) |
| `memit_static_stack20` vs `single_layer_t3_stack20_joint` | `+1.43 [-3.57, +6.43]` (`0.687`) | `-1.90 [-7.14, +3.10]` (`0.505`) | `-1.57 [-3.57, +0.14]` (`0.078`) |
| `memit_stack20` vs `memit_single_sum` (joint vs sum) | `+52.14 [+42.14, +62.14]` (`<1e-4`) | `+40.95 [+33.33, +48.57]` (`<1e-4`) | `-13.57` pts (`2.14` vs `15.71`) |
| `memit_stack20` vs `memit_single` (`N = 20` vs `N = 1`) | `-0.71 [-2.14, 0.00]` (`0.737`) | `-0.48 [-2.38, +1.43]` (`0.737`) | n/a |
| `single_layer_t3_stack20_joint` vs `single_layer_t3_single` | `0.00 [-4.29, +4.29]` (`1.000`) | `+1.19 [-1.67, +4.29]` (`0.489`) | n/a |

Three conclusions follow directly from this table:
1. The joint Gram solve drove the stacking recall recovery. On a single layer (`L8`, `beta = 0`), replacing summed updates with a joint Gram solve lifts `q0` from `12.1%` to `75.0%` (`100%` retention of `single_layer_t3_single`), lifts `para` from `12.6%` to `70.5%`, and drops in-stack entity leak from `7.14%` to `0.71%` (`1/140` entities, `1/578` pairs). Multi-layer spread without a joint solve (`memit_single_sum`) fails at `27.1% / 27.1%` with `15.71` pts collateral.
2. Multi-layer `[6..11]` iterative MEMIT did not statistically outperform single-layer `L8` joint solve on `s0` recall (`+4.29` pts `q0`, `p = 0.260`), paraphrase (`-2.38` pts `para`, `p = 0.300`), or collateral (`-0.86` pts, `p = 0.298`). Iterative `[6..11]` was also statistically indistinguishable from static `[5..8]` (`q0 +2.86`, `para -0.48`, `col +0.71`).
3. Contrastive `C_bg` (`beta = 50`) drove held-out leak suppression, though `s0` alone does not directly compare `memit_stack20` against `single_layer_t3_stack20_joint` on held-out leak because held-out leak was not measured on `single_layer_t3_stack20_joint`. The causal evidence for `C_bg` comes from `results_stage0/sweep.jsonl` on `dev`, where raising `beta` from `0` to `50` across all 6 layer windows reduced `leak_heldout` from `2.29%-5.14%` to `0.57%` (`+0.0` rise) and reduced `max|mu_bg * K_eff|` from `0.155-0.196` to `0.00003-0.00006`, alongside Thread 3's `15.9%` Phi-own leak at `beta = 0`.

---

## 5. Stage 1 evaluation: zero-gradient cross-model transfer on `s1`

Locked Stage 1 (`M = 1`, `q11 -> p8`, `bg_delta_r10` key map, `prose_only/rotation` value map, `center = True`, `beta = 0.0`, `lam = 0.01`, `rho = 0.1`, `alpha = 3.0`) passed `TRANSFER = TRUE` on 140 strictly fresh `s1` entities, beat `t3_baseline` on every shared metric, and failed both `NAME_SPECIFIC` and `STACKS`. Because Stage 1 reverted via Amendment 3 to a single-layer edit with `beta = 0.0`, these results evaluate single-layer residual-key transfer rather than multi-layer MEMIT or `C_bg` transfer.

### 5.1 Complete Stage 1 results (`s1`, `n = 140`)

| Arm | `q0` [95% CI] (`start`) | `para` [95% CI] (`start`) | `g_q0` | Leak / in-stack | Col mean (p95 / worst) | Col same-6 / other-10 / obj-disj |
|---|---:|---:|---:|---:|---:|---:|
| **`transferred`** | **35.7** [26.4, 45.0] (35.0) | **31.4** [23.3, 40.2] (31.0) | 0.4014 | **8.57%** (+7.4 [4.5, 10.5]) | **0.03** (2.0 / 3.0) | `-0.96` / `+1.10` / `-0.03` |
| `transferred_real_weights` | 35.0 [26.4, 44.3] (34.3) | 31.7 [23.6, 40.7] (31.0) | n/a | n/a | n/a | n/a |
| `t3_baseline` (`alpha = 4`) | 27.1 [18.6, 36.4] (27.1) | 21.0 [14.3, 28.1] (20.2) | 0.1702 | 11.90% (+10.7 [7.1, 14.5]) | n/a | n/a |
| `qwen_key_phi_value` (`alpha = 3`) | 72.1 [62.9, 81.4] (71.4) | 66.2 [57.4, 75.0] (65.5) | 0.4014 | Not measured | Not measured | n/a |
| `phi_key_qwen_value` (`alpha = 3`) | 39.3 [30.0, 50.0] (38.6) | 32.6 [24.5, 41.4] (32.1) | 0.8339 | Not measured | Not measured | n/a |
| `phi_own` (`alpha = 3`) | 74.3 [65.0, 83.6] (73.6) | 67.9 [58.6, 76.9] (66.7) | 0.8339 | n/a | n/a | n/a |
| `phi_own_stack20` (`N = 20`) | 68.6 [58.6, 78.6] (67.9) | 63.1 [54.3, 71.7] (62.1) | 0.8305 | in: 1.43% / 0.36% | 4.29 (7.8 / 9.0) | `+1.65` / `+7.14` / `+4.42` |
| `transferred_stack5` (`N = 5`) | 25.0 [17.1, 32.9] (25.0) | 20.2 [13.6, 27.6] (20.0) | 0.3866 | n/a | 1.64 (4.0 / 8.0) | `+0.27` / `+3.12` / `+1.74` |
| `transferred_stack20` (`N = 20`) | 9.3 [4.3, 15.0] (9.3) | 6.0 [2.9, 9.5] (6.0) | 0.3518 | ho: 2.86% (+2.1); in: 6.43% (2.15% pair) | 8.71 (12.4 / 13.0) | `+7.14` / `+10.42` / `+9.52` |
| `transferred_stack20_real_weights` | 7.9 [3.6, 12.9] (7.9) | 6.4 [3.3, 10.0] (6.4) | n/a | n/a | n/a | n/a |
| `transferred_single_sum` (`N = 20`) | 6.4 [2.9, 10.7] (6.4) | 5.2 [2.6, 8.1] (5.2) | 0.4150 | in: 7.86% / 3.05% | 8.57 (11.0 / 11.0) | `+8.24` / `+8.93` / `+8.50` |
| `unmodified` | 1.4 [0.0, 3.6] (1.4) | 0.0 [0.0, 0.0] (0.0) | 0.0000 | 1.19% (s) / 4.29% (in) | 94.0% base acc | n/a |
| `random_rotated` | 1.4 [0.0, 3.6] (1.4) | 0.5 [0.0, 1.2] (0.2) | 0.0196 | n/a | n/a | n/a |
| `random_value_true_key` | 1.4 [0.0, 3.6] (1.4) | 0.5 [0.0, 1.4] (0.5) | 0.4014 | n/a | n/a | n/a |
| `wrong_entity` | 1.4 [0.0, 3.6] (1.4) | 0.7 [0.0, 1.9] (0.5) | 0.1037 | n/a | n/a | n/a |
| `true_key_wrong_value` | 0.0 [0.0, 0.0] (0.0) | 0.0 [0.0, 0.0] (0.0) | 0.4014 | follows other: 35.0% all / 39.29% q0 | n/a | n/a |
| `english_explanation` (ceiling) | 97.1 [94.3, 99.3] (97.1) | 95.7 [93.1, 97.9] (92.6) | 0.0000 | n/a | n/a | n/a |

Margins of `transferred` over the best of four controls (`unmodified`, `random_rotated`, `random_value_true_key`, `wrong_entity`, re-picked per bootstrap draw) are `+34.3` [24.3, 42.9] pts on `q0` (gate `>= 30.0`, `q0_start` `+33.6` [23.6, 42.1]) and `+30.7` [22.6, 39.5] pts on `para` (gate `>= 20.0`, `para_start` `+30.5` [22.4, 39.3]). Single-edit collateral averaged `0.03` pts across 14,000 rows (`gross T->F = 1.05%`, `F->T = 1.02%`, `p95 = 2.0`, `worst = 3.0`, clearing `< 5.0` mean and `< 10.0` `p95`). On the causal value-swap test (`true_key_wrong_value`), outputs followed the swapped object `39.29%` of the time on `q0` (`35.0%` across all four queries) and `0.0%` on the original target.

### 5.2 Head-to-head gains over Thread 3 and per-relation breakdown

Paired cluster-bootstrap comparisons on identical fresh `s1` entities confirm that `bg_delta_r10` + `center = True` improved over `t3_baseline` across every measured dimension:
- Whitened key cosine `wcos(K1_tr, K1_own)` rose `2.88x` from `0.1073` to `0.3092` (centered cosine `0.3554`).
- `q0` recall rose `+8.57` [+2.14, +15.00] pts (`p = 0.0098`) and `para` recall rose `+10.48` [+4.76, +16.67] pts (`p = 0.0002`).
- Held-out leak fell `-3.33` [-5.71, -0.95] pts (`p = 0.0062`, from `11.90%` to `8.57%`), conditional leak `leak | own = 1` fell from `27.2%` to `15.3%`, and strict zero-leak hits doubled (`2.06x`, from `16/140 = 11.4%` to `33/140 = 23.6%`).

Per-relation `q0 / para` accuracy across all five primary and hybrid arms (recounted directly from `results_stage1/raw.jsonl` in [AUDIT_NEON_HIGH.md](../experiments/memory_cartridge/AUDIT_NEON_HIGH.md)):

| Relation (`n`) | `phi_own` | `qwen_key_phi_value` | `phi_key_qwen_value` | `transferred` | `t3_baseline` |
|---|---:|---:|---:|---:|---:|
| `author` (22) | 81.8 / 75.8 | 81.8 / 77.3 | 45.5 / 50.0 | 40.9 / 43.9 | 13.6 / 16.7 |
| `birth year` (28) | 17.9 / 21.4 | 10.7 / 11.9 | 3.6 / 6.0 | 0.0 / 1.2 | 0.0 / 1.2 |
| `citizenship` (22) | 95.5 / 83.3 | 90.9 / 81.8 | 72.7 / 59.1 | 50.0 / 54.5 | 36.4 / 28.8 |
| `country` (48) | 85.4 / 87.5 | 91.7 / 90.3 | 43.8 / 36.8 | 45.8 / 38.9 | 41.7 / 34.0 |
| `director` (12) | 91.7 / 50.0 | 100.0 / 63.9 | 41.7 / 5.6 | 50.0 / 8.3 | 41.7 / 13.9 |
| `place of birth` (8) | 100.0 / 75.0 | 50.0 / 41.7 | 25.0 / 20.8 | 25.0 / 29.2 | 25.0 / 12.5 |

### 5.3 Stress-testing the single-edit hybrid split (`M_out` vs key error)

On single-edit bare recall at `alpha = 3.0`, replacing Qwen's mapped value with Phi's own value (`qwen_key_phi_value`) lifts `q0` from `50/140` (`35.71%`) to `101/140` (`72.14%`), compared to `phi_own` at `104/140` (`74.29%`). That accounts for `51/54 = 94.44%` of the `phi_own - transferred` gap on `q0` (`146/153 = 95.42%` on `para`). The symmetric decomposition via `phi_key_qwen_value` (`55/140 = 39.29%`) attributes `49/54 = 90.74%` of the `q0` gap (`148/153 = 96.73%` of `para`) to `M_out`. Direct vector checks on `s1_vecs.npz` confirm that `M_out` (`prose_only/rotation`) is noisy: `cos(v_tr, v_own) = 0.4201` (std `0.0632`), `||v_tr|| / ||v_own|| = 103.4 / 94.4 = 1.096x`, uncentered `R^2 = -0.2729`, and centered `R^2 = -0.7288` (`map_quality.json` reports `prose_r2 = -0.0042` and `bg_r2 = -0.1004`).

Four audited findings restrict this result strictly to single-edit bare recall and refute any claim that cross-model key alignment is solved:
1. Gain-matching confound at `alpha = 3.0`: `phi_own` fires at mean `g_q0 = 0.834` (injecting roughly `2.50 * delta_phi`, above Phi's `1.5-2.0` optimum), whereas `qwen_key_phi_value` fires at mean `g_q0 = 0.401` (injecting roughly `1.20 * delta_phi`, inside Phi's optimal plateau). In the `2 x 2` contingency table (`both = 90`, `phi_own_only = 14`, `qk_pv_only = 11`, `neither = 25`), `qwen_key_phi_value` beats `phi_own` on 11 items (`country` `91.7%` vs `85.4%`, `director` `100.0%` vs `91.7%`) where `phi_own` overshot.
2. Relation-level key failure: that gain-matching advantage masks a `-50.0` pt drop on `place of birth` (`100.0%` for `phi_own` down to `50.0%` for `qwen_key_phi_value`, where `g_q0 = 0.265` and `wcos = 0.2636`) and a drop on `birth year` (`17.9%` down to `10.7%`).
3. Unmeasured hybrid leak and collateral: `results_stage1/leak.jsonl` and `results_stage1/collateral.jsonl` contain zero rows for `qwen_key_phi_value` or `phi_key_qwen_value`. Because `qwen_key_phi_value` uses the exact same `K1_tr` key (`g_leak = 0.1059`, `g_q0 / g_leak = 3.79x`) that already produces `8.57%` leak with Qwen's weaker value, pairing `K1_tr` with Phi's stronger value vector would plausibly leak more, not less.
4. Stacking collapse under key error: as shown in Section 6, `K_tr` alone drives 20-edit inference-time SNR below `1.0`.

---

## 6. Geometric SNR and error analysis

### 6.1 Off-target key firing and `NAME_SPECIFIC` failure (`8.57%` leak, `+7.4` pt rise)

Held-out leak on single transferred edits reached `36/420 = 8.57%` (`+7.4` [4.5, 10.5] pts above `unmodified`, failing the `< 5.0` pt pre-registered bar). Three-quarters of all leak events (`27/36`) occurred in two relations: `citizenship` (`10/66 = 15.2%`) and `country` (`17/144 = 11.8%`), followed by `director` (`3/36 = 8.3%`), `place of birth` (`2/24 = 8.3%`), `author` (`2/66 = 3.0%`), and `birth year` (`2/84 = 2.4%`).

Leakage is driven by off-target key firing left uncancelled when `beta = 0.0`. On leaked pairs (`hit = 1`), the mean key gain is `0.1962` (median `0.2012`), double the gain on non-leaked pairs (`mean = 0.0974`, `median = 0.0776`). Conditional leak when the target entity succeeded (`own = 1`) is `15.3%` (`23/150`) compared to `4.8%` (`13/270`) when `own = 0`. Without `C_bg` orthogonalization, `max|mu_bg * K1_tr| = 0.2712` (`mean = 0.0714`), which is `6,780x` larger than Stage 0's `0.00004`. Any entity whose projected key retains overlap with the shared relation template fires at `g = 0.20-0.42` on wrong same-relation names (for example, `s1-041` firing at `g = 0.416` on `s1-064`).

### 6.2 Residual-stream SNR collapse in `STACKS` (`transferred_stack20`)

At 20 stacked edits (`transferred_stack20`), recall dropped to `9.3%` `q0` / `6.0%` `para` with `8.71` pts collateral and `6.43%` in-stack entity leak (`2.15%` pair). The model did not collapse into degenerate tokens (`139/140` `q0` outputs were fluent wrong answers), and joint solving barely improved over naive unorthogonalized summing (`transferred_single_sum`: `6.4%` `q0`, `8.57` pts collateral; paired diff `+2.86 [-0.71, +7.14]`, `p = 0.21`).

Direct CPU reconstruction of the 7 `s1` groups from `results_stage1/parts_s1/s1_vecs.npz` (`rho = 0.1`, `beta = 0.0`) isolates the exact mathematical cause ([AUDIT_NEON_HIGH.md](../experiments/memory_cartridge/AUDIT_NEON_HIGH.md)):

| `stack20` metric (7 `s1` groups, `rho = 0.1`, `beta = 0.0`) | `transferred_stack20` (`K_tr, V_tr`) | `phi_own_stack20` (`K_own, V_own`) | Ratio / effect |
|---|---:|---:|---|
| Gram `cond(G_reg)` mean (max) | **17.28** (24.39) | 3.64 (4.62) | `4.7x` worse conditioning |
| Max off-diagonal `|cos_G_ij|` mean | **0.786** | 0.368 | Mapped Qwen keys are collinear |
| Key norm inflation `||K_20|| / ||K_1||` | **1.233** | 1.041 | Amplifies noise and collateral |
| Centered true-key self-gain `diag(kc_own * Ke^T)` | **0.320** | 0.898 | `2.8x` weaker target signal |
| Centered 19-edit cross-talk `L2(off(kc_own * Ke^T))` | **0.291** | 0.025 | `11.6x` larger cross-talk |
| Centered residual-stream SNR `||own|| / ||xtalk||` (median) | **1.089** (`33.2 / 29.2`) | **36.50** (`84.8 / 2.5`) | `33.5x` SNR collapse from key mismatch |
| Inference-time `||own||` / `||19-xtalk||` / `||mu_bg leak||` | **34.8 / 49.2 / 53.4** | **81.0 / 17.1 / 19.1** | `mu_bg` leak (`53.4`) exceeds own signal (`34.8`) |
| **Inference-time residual-stream SNR (median)** | **0.671** | **4.613** | Sub-unity SNR blocks stacking |

The joint Gram solve orthogonalizes `K_eff` against the *mapped* keys `kc_tr`, leaving `K_eff` misaligned with `Phi-4-mini`'s actual inference keys `kc_own`. That mismatch alone cuts centered SNR `33.5x` (from `36.50` to `1.089`). Adding the uncancelled inference-time background mean (`a_raw = kc_own + mu_bg` with `beta = 0.0`) injects `||mu_bg leak|| = 53.4` and `||19-xtalk|| = 49.2` against a target signal norm of `34.8`, yielding median SNR `0.671`. Because SNR is governed by the key geometry (`K_tr` and `beta = 0.0`), substituting a perfect value map `M_out` (`V_tr -> V_own`) cannot raise SNR above `1.0` or make `stack20` succeed.

### 6.3 Collateral damage structure

Across every stacked arm in both stages, collateral damage on `real_test` concentrated in the 10 unedited relations (`other_10_rels`) rather than the 6 edited relations (`same_6_rels`):
- Stage 0 `memit_stack20`: `same_6 = -0.55` pts (slight net gain) vs `other_10 = +5.06` pts (`object_disjoint = +1.14` pts).
- Stage 1 `phi_own_stack20`: `same_6 = +1.65` pts vs `other_10 = +7.14` pts (`object_disjoint = +4.42` pts).
- Stage 1 `transferred_stack20`: `same_6 = +7.14` pts vs `other_10 = +10.42` pts (`object_disjoint = +9.52` pts).

Stacked weight updates therefore degrade general factual recall through broad residual-stream perturbation rather than target-object overwriting.

---

## 7. Threats to validity, audit disclosures, and claim redlines

Five procedural and empirical limits bound the interpretation of Experiment 3 ([AUDIT_NEON_HIGH.md](../experiments/memory_cartridge/AUDIT_NEON_HIGH.md)):

1. Dense `float32` per-group mismatch tolerance exceeded: factored edits and dense `down_proj.weight += Delta W` agree closely in aggregate (`0.0-1.4` pts across all arms), but `SPEC.md` specified `<= 1` grade mismatch per 20-edit group. Stage 0 `memit_stack20_real_weights` recorded `7/560` mismatches (`0` on `q0`, `7` on `para`: `5` flipped `0->1`, `2` flipped `1->0`), with per-group counts `[0, 2, 1, 2, 1, 0, 1]` exceeding `<= 1` in groups 1 and 3. Stage 1 `transferred_stack20_real_weights` recorded `6/560` mismatches (`[1, 0, 3, 0, 1, 0, 1]`), exceeding `<= 1` in group 2. Stage 1 single-edit `transferred_real_weights` recorded `4/560` balanced mismatches (`2` `0->1`, `2` `1->0`).
2. Missing Stage 1 dev-sweep JSONs: `diag_stage1_dev.json`, `diag_stage1_beta.json`, `diag_stage1_center.json`, and `lock_sweep.json` were not saved to disk, and `results_stage1/locked.json` uses manually transcribed `dev_*` keys rather than `lock_stage1_dev.py`'s output schema. Filesystem timestamps prove `locked.json` (`21:03:50`) predates `s1` execution (`21:04:11`), confirming zero `s1` leakage, but Stage 1 `dev` sweep figures cited in Amendment 3 and `REPORT.md` cannot be independently recounted from disk.
3. Skipped Stage 0 refinement sweep: `SPEC.md` planned a coarse sweep followed by a refinement sweep, whereas all 54 rows in `results_stage0/sweep.jsonl` are `"coarse"` runs.
4. Shared 176-value `deep_name` donor bank: while all 472 entity names, 806 words, suffixes, syllables, and 200 real collateral facts are strictly fresh, the 176 target `(relation, object)` values reuse Thread 3's exact `donors.jsonl`.
5. Unbenchmarked runtime latency: zero wall-clock micro-benchmarks for cartridge loading, Gram solving, or injection exist in `experiments/memory_cartridge/`. The only timings on disk are coarse end-to-end Stage 0 `dev` evaluation durations (`25.1-64.3 s` per config including full greedy generation).

### Excluded claims (audit redlines)

Based on the independent audit, the following claims are invalid and excluded from this report:
- Claiming the cross-model key wall is "97% solved" or that fixing `M_out` alone will pass `NAME_SPECIFIC` and `STACKS`.
- Rounding the single-edit `q0` `M_out` gap fraction up to `95%` (exact fraction is `51/54 = 94.4%` via `qwen_key_phi_value`, or `49/54 = 90.7%` via `phi_key_qwen_value`; `para` is `146/153 = 95.4%`).
- Describing Stage 1 as multi-layer MEMIT or `C_bg` cross-model transfer (locked Stage 1 used `M = 1` and `beta = 0.0`).
- Claiming multi-layer MEMIT statistically outperformed single-layer `L8` joint solve on Stage 0 recall, paraphrase, or collateral.
- Claiming `qwen_key_phi_value` is name-specific or collateral-free (neither metric was collected on hybrid arms).
- Stating any wall-clock latency or speedup figure for cartridge load, solve, or injection.

---

## 8. Proposed next engineering steps

The following steps are engineering proposals grounded in the Section 6 SNR diagnosis:

1. Replace the linear `prose_only/rotation` value map `M_out` (`centered R^2 = -0.7288`) with a contrastive or non-linear delta alignment map trained on fact-free or out-of-distribution relational deltas, targeting positive held-out `R^2` and raising `cos(v_tr, v_own)` from `0.42` toward `> 0.75` before re-testing single-edit recall.
2. Separate background-mean cancellation from full `C_bg` whitening on cross-model keys. Because full `C_bg` (`beta > 0`) amplifies orthogonal mapping error when `wcos < 1.0`, test explicit low-rank projection orthogonal to the relation-specific `mu_bg(rel)` subspace (eliminating the `53.4` `||mu_bg leak||` term directly) while improving `K_tr` alignment (`wcos` from `0.31` toward `> 0.70`, reducing `cond(G_reg)` from `17.28` toward Phi's `3.64`) via richer neutral entity-carrier corpora or multi-token key aggregation.
3. Measure leak and collateral on both hybrid arms (`qwen_key_phi_value`, `phi_key_qwen_value`) and measure held-out leak on single-layer joint baselines in future ablations so specificity is never inferred from bare recall alone.
4. Run dedicated `--alone` wall-clock micro-benchmarks for cartridge serialization, loading, dual Woodbury solving, and factored vs dense weight injection before making any runtime comparison against prompt-based context injection.
5. Hold the Stage 2 rank-4 policy LoRA stretch arm until Stage 1b achieves both `NAME_SPECIFIC = TRUE` and `STACKS = TRUE` (or explicitly scope Stage 2 as a single-edit behavioral transfer study independent of multi-fact stacking).
