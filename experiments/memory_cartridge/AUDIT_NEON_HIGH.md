# Independent Adversarial Audit: Experiment 3 (`experiments/memory_cartridge/`)

- **Auditor:** `audit-cart-neon` (Gemini Neon High, independent CPU-only audit)
- **Lead Coordinator:** `t2kj`
- **Date:** 2026-12-26
- **Scope:** Full first-principles CPU audit of Stage 0 (`results_stage0/`, 14,980 rows) and Stage 1 (`results_stage1/`, 29,680 rows), hashes, split disjointness, dev-lock provenance, dense-weight parity, and headline causal claims. Zero GPU jobs run; zero model weights loaded; zero experiment files modified.

---

## Top-Line Verdict: `CONFIRMED_WITH_REDLINES`

All **44,660 raw JSONL rows** (14,980 Stage 0 + 29,680 Stage 1), all **416 Stage 1 projection maps**, all **7 split locks**, and **every pre-registered verdict boolean** (`Stage 0 GATE = TRUE`; `Stage 1 TRANSFER = TRUE, NAME_SPECIFIC = FALSE, STACKS = FALSE`) are **independently verified with 0 grading or math discrepancies** and **verified zero peeking at `s0` or `s1` before locking**.

However, **six mandatory redlines** are required before any whitepaper, blog post, or downstream Stage 2 claim:
1. **Stage 1 "Key wall 97% solved / 95% of remaining gap is in `M_out` values" is materially overstated.** It holds *only* for single-edit bare recall at `alpha = 3.0` (where `phi_own` is over-driven at `2.50× δ_φ` while `qwen_key_phi_value` lands in Phi's optimal `1.20× δ_φ` plateau). Leak and collateral were **never measured** for `qwen_key_phi_value`, `place of birth` drops `-50.0` pts (`100% → 50%`), and direct CPU reconstruction from `s1_vecs.npz` proves the transferred key (`wcos = 0.3092`, `max|μ_bg · K1_tr| = 0.2712`, `β = 0.0`) drives **`stack20` inference-time SNR down to `0.671`** (vs `4.613` for `phi_own_stack20`) — meaning **key error itself breaks `NAME_SPECIFIC` and `STACKS`**, not `M_out` alone.
2. **Stage 1 abandoned BOTH pre-registered Stage 0 mechanisms (`M ∈ {4,6}` multi-layer MEMIT and `C_bg` with `β > 0`) plus deeper Qwen layers (`> L11`).** Locked Stage 1 is **1-layer `q11 → p8` (`M = 1`, `β = 0.0`)** with a dev-discovered `bg_delta_r10` entity-residual key map + `center = True` (Amendment 3). This was cleanly logged *before* opening `s1`, but must be framed explicitly as an **amended, dev-selected single-layer transfer**, not validation of multi-layer MEMIT + `C_bg` transfer.
3. **Stage 0 causal attribution must separate joint Gram solve, `C_bg`, and multi-layer spread.** On `s0`, `memit_stack20` (`79.3% q0 / 68.1% para / 2.14 col`) does **not** statistically beat `single_layer_t3_stack20_joint` (`75.0% q0 / 70.5% para / 3.00 col`) on recall or collateral (all paired 95% CIs cross 0; single-layer is numerically higher on paraphrase). Moreover, `single_layer_t3_stack20_joint` already has **`0.71%`** in-stack entity leak (`0.17%` pair), and its held-out leak was **not measured on `s0`**. Stacking recall recovery (`12.1% → 75.0%`, `27.1% → 79.3%`) comes from the **joint Gram solve**; `C_bg` (`β=50`) drives held-out leak suppression (evidenced on `dev` `sweep.jsonl` and vs Thread 3).
4. **Dense float32 per-group mismatch tolerance (`≤ 1` per 20-edit group in `SPEC.md`) is exceeded in 2/7 Stage 0 groups (`[0, 2, 1, 2, 1, 0, 1]`, 7/560 total) and 1/7 Stage 1 `stack20` groups (`[1, 0, 3, 0, 1, 0, 1]`, 6/560 total).** Aggregate metrics remain virtually unchanged, but the spec threshold was exceeded on individual groups and must be noted.
5. **Stage 1 dev-tuning artifacts are missing from disk.** `diag_stage1_dev.json`, `diag_stage1_beta.json`, `diag_stage1_center.json`, and `lock_sweep.json` do not exist on disk, and `results_stage1/locked.json` has a manually transcribed schema (`dev_q0` etc.) rather than `lock_stage1_dev.py`'s schema (`s1_q0`, `n_eval`). Filesystem timestamps prove `locked.json` (`21:03:50`) predates `s1` execution (`21:04:11`), so there is **no `s1` leakage**, but Stage 1 `dev` sweep numbers cited in `SPEC.md` Amendment 3 and `REPORT.md` are not machine-recountable from disk.
6. **Minor artifact/data disclosures:** `REPORT.md` line 73 has a corrupted 57-char SHA-256 for `results_stage0/leak.jsonl`; Stage 0 skipped the `SPEC.md` refinement sweep (all 54 `sweep.jsonl` rows are `"coarse"`); and all 176 target `(relation, object)` values reuse Thread 3's exact `donors.jsonl` pool (disclosed in `SPEC.md`, should stay disclosed in any paper/blog).

---

## 1. Disjointness, Locks, Hashes & Leakage Audit

### 1.1 Cryptographic Hash & Lock Integrity

| Artifact / Lock | Independent Check | Status | Notes |
|---|---|---|---|
| `splits.json` (`dev`, `s0`, `s1`, `bg`, `real_dev`, `real_test`, `donors`) | 7 / 7 hashes recomputed from JSONLs | **EXACT MATCH** | Matches both `splits.json` and `SPEC.md` table |
| `results_stage0/code_hashes_stage0.txt` (8 files) | 6 / 8 exact match; `SPEC.md` & `engine.py` modified post-Stage 0 | **EXPECTED** | `SPEC.md` updated with Amendments 2–3; `engine.py` updated at `17:24:34` (3 min after Stage 0 finished) for Stage 1 |
| `results_stage1/code_hashes_stage1.txt` (10 files) | 10 / 10 exact match against current disk | **EXACT MATCH** | Zero post-hoc edits after Stage 1 started |
| `results_stage1/maps_sha256.json` + `locked.json["maps_sha256"]` | 416 / 416 `.npz` map files hashed independently | **EXACT MATCH** | 0 extra files, 0 missing files, 0 corrupted hashes; `maps_sha256 == locked["maps_sha256"]` |
| `REPORT.md` Stage 0 & Stage 1 artifact hashes (13 files) | 12 / 13 exact match; **1 MISMATCH** | **REDLINE** | `REPORT.md` line 73 lists a 57-char typo `d492d1707af994d8b9322978b23c56c09d81a5be17a1c1b8d74fdbee3` for `results_stage0/leak.jsonl`; actual 64-char SHA-256 is `d492d1707af994d89322978b254d57db23c56c09d81a5be17a1c1b8d74fdbee3` |

### 1.2 Independent Disjointness Cross-Check

Cross-checked `experiments/memory_cartridge/{entities.jsonl, bg_entities.jsonl, real_facts.jsonl, donors.jsonl}` against `experiments/fast_engram/` and every `.json`/`.jsonl` under `deep_name`, `full_loop`, `concept_gap`, `subtext`, `subtext_v2`, `fast_engram`, and `stranger`:

- **Invented entity names (`352` target + `120` `bg` = `472` total, `806` invented non-prefix words):**
  - Unique names: `472 / 472`; unique invented words (first **and** last): `806 / 806` (**0 internal duplicates**).
  - Full-name overlap with Thread 3 (`fast_engram/entities.jsonl`): **0**.
  - Individual invented word overlap with Thread 3 (all words): **0**.
  - Last-4 character suffix overlap with Thread 3 (both last-word-only and all-word): **0**.
  - Syllable bank overlap (`A_NEW`, `B_NEW` vs `A_T3`, `B_T3`): **0**.
  - Case-insensitive substring occurrence of any of the 806 invented words across `deep_name`, `full_loop`, `concept_gap`, `subtext`, `subtext_v2`, `fast_engram`, `stranger`: **0** in all 7 directories.
- **Real collateral facts (`100` `real_dev` + `100` `real_test` = `200` total):**
  - Overlap with Thread 3 `real_facts.jsonl` (by `fact_id` and normalized `subject`): **0 / 0**.
  - Overlap with `donors.jsonl` (by `fact_id` and normalized `subject`): **0 / 0**.
  - Internal overlap between `real_dev` and `real_test` (`fact_id` and normalized `subject`): **0 / 0**.
  - `real_test` composition: `52` facts in the 6 edited relations (`same_6_rels`), `48` facts in the other 10 relations (`other_10_rels`); `88` object-disjoint from `s0`, `84` object-disjoint from `s1`.
- **Shared 176-Value Donor Bank (Honest Indirect-Link Evaluation):**
  - `donors.jsonl` (1,100 rows) is **byte-for-byte identical** to `fast_engram/donors.jsonl` (same 176 `(relation, object)` values from `deep_name` train split with `≥ 2` donors known by both models).
  - Within `memory_cartridge`, `(relation, object)` clusters are strictly disjoint across `dev` (36), `s0` (70), and `s1` (70) (**0 overlap**). However, because the 176 values are reshuffled from Thread 3's pool, `memory_cartridge` `s1` shares `17` values with Thread 3 `dev`, `26` with Thread 3 `s0`, and `27` with Thread 3 `s1` (and `s0` shares `14/31/25`). Also, `11` country object strings (`belgium`..`romania`) appear across `s0`/`s1` under different relations (`country` vs `citizenship`), `2` (`italy`, `sweden`) across `dev`/`s1`, `1` (`canada`) across `dev`/`s0`, and `1–2` real donor subjects appear across splits under different relations (`dev∩s1=1`, `s0∩s1=2`).
  - **Assessment:** There is **zero entity/name/collateral leakage** and **zero donor leakage inside Stage 1 transferred edits** (Phi never sees `s1` names or `s1` donors when constructing `transferred` or `t3_baseline` in `run_s1_final.py`). The only indirect link is conceptual familiarity with which of the 6 relations (e.g., `birth year` failing, `country`/`citizenship` succeeding) behave well in Phi/Qwen from Thread 3 — an already-disclosed limitation that does not invalidate fresh-entity evaluation, provided papers/blogs clearly state that the 176 target `(relation, object)` values come from the same `deep_name` donor bank as Thread 3.

### 1.3 Zero-Peeking & Amendment Provenance Audit

Forensic inspection of source code (`stage0.py`, `run_s0_parts.py`, `stage1.py`, `diag_stage1_dev.py`, `diag_stage1_beta.py`, `diag_stage1_center.py`, `lock_stage1_dev.py`, `run_s1_final.py`) and filesystem modification timestamps (`ls -laT`):

- **Zero peeking at `s0`:** `stage0.py` `prep`/`sweep` call only `load_data("dev")`. `results_stage0/sweep.jsonl` finished at `15:37:29`, `results_stage0/locked.json` at `15:38:06`, `code_hashes_stage0.txt` at `16:40:43`, and `s0` started at `16:49:21`. Both `locked` (`[6..11]` iterative, `c=True, β=50, α=1.5`) and `locked_static` (`[5..8]` static, `c=False, β=50, α=1.5`) match the pre-registered `SPEC.md` selection rule applied to the 54 sweep rows. *(Minor procedural note: `SPEC.md` described a coarse + refinement sweep, but only the 54 `"coarse"` rows were run.)*
- **Zero peeking at `s1`:** `stage1.py` `qdev`/`phin`/`fit`/`pdev` and all four Stage 1 dev scripts (`diag_stage1_dev.py`, `diag_stage1_beta.py`, `diag_stage1_center.py`, `lock_stage1_dev.py`) call **only** `load_data("dev")`. Timestamps confirm strict chronological lock before `s1`:
  - `20:48:30–20:48:57`: `bg_delta` maps written & hashed in `maps_sha256.json` and `map_quality.json`.
  - `21:03:45`: `SPEC.md` updated with Amendment 3.
  - `21:03:46`: `run_s1_final.py` written.
  - `21:03:50`: `results_stage1/locked.json` written.
  - `21:04:11`: `results_stage1/cache/q_s1_final.npz` created (`qs1` opens `s1` for the first time).
  - `21:04:53`: `code_hashes_stage1.txt` written (`ps1_a` begins).
  - `21:18:42`: `results_stage1/{raw,leak,collateral}.jsonl` and `verdict.json` merged.
- **Provenance & Scope-Shift Redlines:**
  1. **Missing dev-sweep artifacts:** `diag_stage1_{dev,beta,center}.json` and `lock_sweep.json` are absent from `results_stage1/`, and `results_stage1/locked.json` uses manually formatted `dev_*` keys (`dev_q0`, `dev_para`, `dev_leak`, `dev_col`, `dev_g_ratio`) rather than `lock_stage1_dev.py`'s JSON keys (`s1_q0`, `s1_para`, `s1_leak`, `s1_col`, `g_ratio`, `n_eval`). Although `locked.json` clearly predates `s1`, the Stage 1 dev-sweep numbers reported in Amendment 3 / `REPORT.md` cannot be independently audited from disk.
  2. **Pre-registered hypothesis pivot (Amendment 3):** Original `SPEC.md` and Amendment 2 proposed Stage 1 as **multi-layer MEMIT (`M ∈ {4, 6}`) + `C_bg` (`β > 0`) + Qwen layers past `L11`**. Because `C_bg` amplified cross-model mapping noise and late Qwen deltas rotated out of Phi `L8`, Amendment 3 pivoted on `dev` to **single-layer `M = 1` (`q11 → p8`)**, **`β = 0.0`**, and a new **`bg_delta_r10`** residual map (`mid_q - μ_bg_q → mid_p - μ_bg_p`) paired with Thread 3's `prose_only/rotation` value map. This is legitimate dev-side iteration logged prior to `s1`, but **must be disclosed explicitly as a dev-selected, amended single-layer design**.

---

## 2. Independent Raw-JSONL Re-Grading & Math Recount

All rows were re-graded from scratch using an independent Python matcher (NFKD + diacritic strip + `\w+` tokenization + first-line unbroken sequence + article stripping for `start=True`), all stored `golds` arrays were independently verified against `entities.jsonl` / `real_facts.jsonl`, and all 95% cluster-bootstrap CIs (`B = 10,000`, `seed = 0`, plus seed-sensitivity checks across seeds `{0, 1, 42, 123, 999}`) were recomputed from raw JSONLs.

### 2.1 Row-Level Verification Summary (44,660 Rows Total)

| File | Rows | `golds` Mismatches | Re-Grade Mismatches | Metric / CI Discrepancies vs `verdict.json` |
|---|---:|---:|---:|---:|
| `results_stage0/raw.jsonl` | 7,840 | 0 | `hit`: 0, `hit_start`: 0, `hit_other`: 0 | **0 / 14 arms** (+ margin & swap exact) |
| `results_stage0/leak.jsonl` | 840 | 0 | `hit`: 0, `hit_unedited`: 0 | **0 / 2 held-out + 0 / 2 in-stack** |
| `results_stage0/collateral.jsonl` | 6,300 | 0 | `hit_unedited`: 0, `hit_edited`: 0 | **0 / 6 collateral arms** |
| **Stage 0 Total** | **14,980** | **0** | **0** | **0 discrepancies** |
| `results_stage1/raw.jsonl` | 9,520 | 0 | `hit`: 0, `hit_start`: 0, `hit_other`: 0 | **0 / 17 arms** (+ margins, swap, per-rel exact) |
| `results_stage1/leak.jsonl` | 1,260 | 0 | `hit`: 0, `hit_unedited`: 0 | **0 / 3 leak + 0 / 2 spec + 0 / 1 in-stack** |
| `results_stage1/collateral.jsonl` | 18,900 | 0 | `hit_unedited`: 0, `hit_edited`: 0 | **0 / 5 collateral arms** |
| **Stage 1 Total** | **29,680** | **0** | **0** | **0 discrepancies** |

### 2.2 Stage 0 Independent Recount Table (`s0`, `n = 140` = 7 × 20)

| Arm | `q0` [95% CI] (`start`) | `para` [95% CI] (`start`) | Held-out Leak | In-Stack Leak (Ent / Pair)* | Col Mean (p95 / worst) | Col Same-6 / Other-10 / Obj-Disj |
|---|---:|---:|---:|---:|---:|---:|
| **`memit_stack20`** (GATE) | **79.3** [70.0, 87.9] (79.3) | **68.1** [59.3, 76.7] (67.9) | **1.19%** (+0.5) | **0.00% / 0.00%** | **2.14** (3.7 / 4.0) | `-0.55` / `+5.06` / `+1.14` |
| `memit_stack20_real_weights` | 79.3 [70.0, 87.9] (79.3) | 68.8 [60.5, 77.1] (68.3) | — | — | — | — |
| `memit_static_stack20` | 76.4 [67.1, 85.0] (76.4) | 68.6 [59.8, 76.9] (68.6) | 1.19% (+0.5) | 0.00% / 0.00% | 1.43 (4.4 / 5.0) | `+0.55` / `+2.38` / `+0.97` |
| `memit_stack5` (`N=5`, 28 grps) | 80.0 [70.7, 88.6] (80.0) | 69.8 [61.2, 78.1] (69.3) | — | — | 0.57 (3.0 / 6.0) | `-0.96` / `+2.23` / `+0.12` |
| `memit_single` (`N=1`) | 80.0 [70.7, 88.6] (80.0) | 68.6 [60.0, 77.1] (68.6) | — | — | — | — |
| `memit_single_sum` (`N=20` sum) | 27.1 [18.6, 36.4] (26.4) | 27.1 [20.5, 34.5] (27.1) | — | 7.14% / 1.73%* | 15.71 (29.8 / 34.0) | `+13.19` / `+18.45` / `+14.77` |
| `single_layer_t3_single` (`L8`) | 75.0 [65.0, 84.3] (75.0) | 69.3 [60.5, 77.6] (68.8) | — | — | — | — |
| `single_layer_t3_stack20_joint` | 75.0 [65.7, 83.6] (74.3) | 70.5 [62.1, 78.1] (69.5) | **Not measured** | **0.71% / 0.17%*** | 3.00 (5.0 / 5.0) | `+0.82` / `+5.36` / `+2.11` |
| `single_layer_t3_stack20_sum` | 12.1 [6.4, 18.6] (12.1) | 12.6 [7.9, 17.9] (11.7) | — | 7.14% / 1.73%* | 5.14 (6.7 / 7.0) | `+1.92` / `+8.63` / `+3.57` |
| `unmodified` | 3.6 [0.7, 7.1] (3.6) | 1.9 [0.5, 3.8] (1.9) | 0.71% (base) | 5.71% / 1.38% (base) | 94.0% base acc | — |
| `stack20_random_value` | 3.6 [0.7, 7.1] (3.6) | 2.1 [0.5, 4.3] (2.1) | — | — | — | — |
| `stack20_wrong_entity` | 0.0 [0.0, 0.0] (0.0) | 1.2 [0.0, 3.1] (1.2) | — | — | — | — |
| `stack20_wrong_value_swap` | 2.9 [0.7, 5.7] (2.9) | 2.1 [0.5, 4.5] (2.1) | — | — | follows other: 29.64% | — |
| `english_explanation` | 97.9 [94.3, 100.0] (97.9) | 95.0 [92.4, 97.4] (91.9) | — | — | — | — |

*\*In-stack leak for `single_layer_t3_stack20_joint`, `memit_single_sum`, and `single_layer_t3_stack20_sum` was independently computed by this audit from `raw.jsonl` (omitted from `verdict.json`). Margin `memit_stack20` vs best control: `q0` = `+75.7 [66.4, 84.3]`, `q0_start` = `+75.7 [66.4, 84.3]`.*

### 2.3 Stage 1 Independent Recount Table (`s1`, `n = 140` = 7 × 20)

| Arm | `q0` [95% CI] (`start`) | `para` [95% CI] (`start`) | `g_q0` | Leak / In-Stack | Col Mean (p95 / worst) | Col Same-6 / Other-10 / Obj-Disj* |
|---|---:|---:|---:|---:|---:|---:|
| **`transferred`** | **35.7** [26.4, 45.0] (35.0) | **31.4** [23.3, 40.2] (31.0) | 0.4014 | **8.57%** (+7.4 [4.5, 10.5]) | **0.03** (2.0 / 3.0) | `-0.96` / `+1.10` / `-0.03` |
| `transferred_real_weights` | 35.0 [26.4, 44.3] (34.3) | 31.7 [23.6, 40.7] (31.0) | — | — | — | — |
| `t3_baseline` (`α=4`) | 27.1 [18.6, 36.4] (27.1) | 21.0 [14.3, 28.1] (20.2) | 0.1702 | 11.90% (+10.7 [7.1, 14.5]) | — | — |
| `qwen_key_phi_value` (`α=3`) | 72.1 [62.9, 81.4] (71.4) | 66.2 [57.4, 75.0] (65.5) | 0.4014 | **Not measured** | **Not measured** | — |
| `phi_key_qwen_value` (`α=3`) | 39.3 [30.0, 50.0] (38.6) | 32.6 [24.5, 41.4] (32.1) | 0.8339 | **Not measured** | **Not measured** | — |
| `phi_own` (`α=3`) | 74.3 [65.0, 83.6] (73.6) | 67.9 [58.6, 76.9] (66.7) | 0.8339 | — | — | — |
| `phi_own_stack20` (`N=20`) | 68.6 [58.6, 78.6] (67.9) | 63.1 [54.3, 71.7] (62.1) | 0.8305 | in-stack: 1.43% / 0.36%* | 4.29 (7.8 / 9.0) | `+1.65` / `+7.14` / `+4.42` |
| `transferred_stack5` (`N=5`) | 25.0 [17.1, 32.9] (25.0) | 20.2 [13.6, 27.6] (20.0) | 0.3866 | — | 1.64 (4.0 / 8.0) | `+0.27` / `+3.12` / `+1.74` |
| `transferred_stack20` (`N=20`) | 9.3 [4.3, 15.0] (9.3) | 6.0 [2.9, 9.5] (6.0) | 0.3518 | ho: 2.86% (+2.1); in: 6.43% (2.15% pair) | 8.71 (12.4 / 13.0) | `+7.14` / `+10.42` / `+9.52` |
| `transferred_stack20_real_weights` | 7.9 [3.6, 12.9] (7.9) | 6.4 [3.3, 10.0] (6.4) | — | — | — | — |
| `transferred_single_sum` (`N=20`) | 6.4 [2.9, 10.7] (6.4) | 5.2 [2.6, 8.1] (5.2) | 0.4150 | in-stack: 7.86% / 3.05%* | 8.57 (11.0 / 11.0) | `+8.24` / `+8.93` / `+8.50` |
| `unmodified` | 1.4 [0.0, 3.6] (1.4) | 0.0 [0.0, 0.0] (0.0) | 0.0000 | 1.19% (s) / 4.29% (in) | 94.0% base acc | — |
| `random_rotated` | 1.4 [0.0, 3.6] (1.4) | 0.5 [0.0, 1.2] (0.2) | 0.0196 | — | — | — |
| `random_value_true_key` | 1.4 [0.0, 3.6] (1.4) | 0.5 [0.0, 1.4] (0.5) | 0.4014 | — | — | — |
| `wrong_entity` | 1.4 [0.0, 3.6] (1.4) | 0.7 [0.0, 1.9] (0.5) | 0.1037 | — | — | — |
| `true_key_wrong_value` | 0.0 [0.0, 0.0] (0.0) | 0.0 [0.0, 0.0] (0.0) | 0.4014 | follows other: 35.0% all / 39.29% q0 | — | — |
| `english_explanation` | 97.1 [94.3, 99.3] (97.1) | 95.7 [93.1, 97.9] (92.6) | 0.0000 | — | — | — |

*\*Stage 1 collateral breakdown (`same_6_rels`, `other_10_rels`, `object_disjoint`) and in-stack leak for `phi_own_stack20` / `transferred_single_sum` were omitted from `results_stage1/verdict.json` and independently computed here. Margins vs max of 4 controls: `transferred` `q0 = +34.3 [24.3, 42.9]` (`q0_start = +33.6 [23.6, 42.1]`), `para = +30.7 [22.6, 39.5]` (`para_start = +30.5 [22.4, 39.3]`); bootstrap seed sensitivity across 5 seeds was `≤ 0.7` pts on CI endpoints.*

### 2.4 Dense Float32 Real-Weight Mismatch Inspection

Factored edits (`r + (a @ K^T) @ D`) and dense `down_proj += D^T @ K` differ only by fp32 accumulation order (plus `Down` casting), which occasionally flips a near-tie greedy decoding token (`147–185 / 560` string diffs, mostly in post-answer boilerplate):
- **Stage 0 `memit_stack20` vs `memit_stack20_real_weights`:** `7 / 560` `hit` mismatches (`8` `hit_start`), **0 on `q0`** (`79.3%` vs `79.3%`), 7 on paraphrases (`68.1%` factored → `68.8%` dense: 5 flipped `0→1`, 2 flipped `1→0`). **Per-group counts `[0, 2, 1, 2, 1, 0, 1]` exceed `SPEC.md`'s `≤ 1` per-group criterion in groups 1 and 3** (g1: `s0-000 p1` `Liverpool`→`in France`, `s0-040 p3` `1941`→`1942`; g3: `s0-003 p2` `1902`→`1892`, `s0-082 p1` `Ray Bradbury`→`Edgar Rice Burroughs`).
- **Stage 1 `transferred` vs `transferred_real_weights`:** `4 / 560` `hit` mismatches (`5` `hit_start`), perfectly balanced (`2` flipped `0→1`, `2` flipped `1→0`; `q0`: `35.7% → 35.0%`, `para`: `31.4% → 31.7%`). All 4 are benign near-tie country/author flips (`s1-030 p3` Turkey→Albania, `s1-049 p2` Philip K. Dick→Alan Moore, `s1-054 p3` India→United Kingdom, `s1-081 q0` Pakistan→India).
- **Stage 1 `transferred_stack20` vs `transferred_stack20_real_weights`:** `6 / 560` `hit` mismatches (`6` `hit_start`), per-group `[1, 0, 3, 0, 1, 0, 1]` — **group 2 has `3 > 1` mismatches** (exceeding `SPEC.md`'s `≤ 1` per-group criterion: `s1-042 q0` `1917→1928`, `s1-069 p1` `1930→1940`, `s1-069 p3` `1940→1930`).

### 2.5 Collateral Damage Structure (Same-6 vs Other-10 Relations)
Across **every** stacked arm in both Stage 0 and Stage 1, collateral damage is **concentrated in the 10 *other* (unedited) relations**, not the 6 edited relations:
- Stage 0 `memit_stack20`: `same_6 = -0.55` pts (slight net gain) vs **`other_10 = +5.06` pts**, `object_disjoint = +1.14` pts. (`memit_static_stack20`: `+0.55` / `+2.38` / `+0.97`.)
- Stage 1 `transferred` (single): `same_6 = -0.96` vs `other_10 = +1.10`, `object_disjoint = -0.03` (net `+0.03` pts, `gross T→F = 1.05%`, `F→T = 1.02%`).
- Stage 1 `transferred_stack20`: `same_6 = +7.14` vs **`other_10 = +10.42`**, `object_disjoint = +9.52` (and `phi_own_stack20`: `+1.65` vs **`+7.14`**, `object_disjoint = +4.42`).
This confirms that stacked edits degrade general factual recall via residual-stream perturbation rather than target-object overwriting.

---

## 3. Deep Stress-Test of Headline Claims

### 3.1 Stage 0: Did Multi-Layer MEMIT + `C_bg` Genuinely Beat Single-Layer Joint Solve?

**Paired cluster-bootstrap comparisons (`s0`, 10,000 draws over 70 target-value clusters; collateral paired over 100 `real_test` facts averaged across 7 groups):**

| Comparison (`A − B`) | `q0` Diff [95% CI] (`p`) | `para` Diff [95% CI] (`p`) | Collateral Diff [95% CI] (`p`) |
|---|---:|---:|---:|
| `memit_stack20` vs `single_layer_t3_stack20_joint` | `+4.29 [-2.14, +11.43]` (`0.260`) | **`-2.38 [-6.67, +1.90]`** (`0.300`) | `-0.86 [-2.29, +0.57]` (`0.298`) |
| `memit_stack20` vs `memit_static_stack20` | `+2.86 [-2.14, +7.86]` (`0.296`) | `-0.48 [-4.76, +3.81]` (`0.878`) | `+0.71 [-1.57, +3.29]` (`0.578`) |
| `memit_static_stack20` vs `single_layer_t3_stack20_joint` | `+1.43 [-3.57, +6.43]` (`0.687`) | `-1.90 [-7.14, +3.10]` (`0.505`) | `-1.57 [-3.57, +0.14]` (`0.078`) |
| `memit_stack20` vs `memit_single_sum` (joint vs sum) | **`+52.14 [+42.14, +62.14]`** (`<1e-4`) | **`+40.95 [+33.33, +48.57]`** (`<1e-4`) | **`-13.57` pts** (`2.14` vs `15.71`) |
| `memit_stack20` vs `memit_single` (`N=20` vs `N=1`) | `-0.71 [-2.14, 0.00]` (`0.737`) | `-0.48 [-2.38, +1.43]` (`0.737`) | — |
| `single_layer_t3_stack20_joint` vs `single_layer_t3_single` | `0.00 [-4.29, +4.29]` (`1.000`) | `+1.19 [-1.67, +4.29]` (`0.489`) | — |

**Critical causal decomposition of Stage 0:**
1. **The joint Gram solve — NOT multi-layer spread — drove almost the entire 20-edit stacking recovery.** Even on a single layer (`L8`, `β=0`), switching from summed to joint Gram solve jumps `q0` from `12.1%` to **`75.0%`** (100% retention of `single_layer_t3_single = 75.0%`!), `para` from `12.6%` to **`70.5%`**, and slashes in-stack entity leak from `7.14%` to **`0.71%`** (`1/578` pairs). Conversely, multi-layer spread *without* joint solve (`memit_single_sum`) collapses to `27.1% / 27.1%` with `15.71` pts collateral and `7.14%` in-stack leak!
2. **Multi-layer MEMIT (`[6..11]` iterative) vs single-layer joint (`L8`) is NOT statistically separated on recall or collateral:** `+4.3` pts `q0` (`p=0.26`), `-2.4` pts `para` (`p=0.30`), `-0.86` pts collateral (`p=0.30`). Moreover, `memit_static_stack20` (`[5..8]`) is statistically indistinguishable from `memit_stack20` (`q0 -2.9`, `para +0.5`, `col -0.71` better!) — iterative updates added minimal benefit over static 4-layer spread.
3. **Held-out leak was NOT measured for `single_layer_t3_stack20_joint` on `s0`.** Thus, `s0` alone does **not** directly prove `memit_stack20` beat `single_layer_t3_stack20_joint` on held-out leak. The causal evidence that **`C_bg` (`β=50`) crushes held-out leak** rests on: (a) `results_stage0/sweep.jsonl` on `dev`, where across all 6 layer windows setting `β = 0 → 50` cuts `leak_heldout` from `2.29%–5.14%` down to `0.57%` (`+0.0` rise) and collapses `max|μ_bg · K_eff|` from `0.155–0.196` to `0.00003–0.00006`, and (b) Thread 3's historical `15.9%` Phi-own leak on `L8` (`β=0`).

### 3.2 Stage 1: Stress-Testing "Key Wall 97% Solved" & "95% of Gap Is in `M_out`"

**1. Architecture Check (`results_stage1/locked.json`):**
Stage 1 locked **`M = 1`**, `p_win = [8]`, `q_win = [11]`, `key_map = bg_delta_r10`, `v_corpus = prose_only`, `v_kind = rotation`, `center = True`, **`beta = 0.0`**, `lam = 0.01`, `rho = 0.1`, `alpha = 3.0`. It is a **single-layer edit with zero `C_bg`**.

**2. Key Alignment & Value Alignment Geometry (independently recomputed from `parts_s1/s1_vecs.npz`):**
- Keys: `wcos(K1_tr, K1_own) = 0.3092` (vs `0.1073` `t3_baseline`, `2.88×` gain), `ctr_cos(kc_tr, kc_own) = 0.3554`, `max|μ_bg · K1_tr| = 0.2712` (mean `0.0714` — **6,780× larger** than Stage 0's `0.00004` because `β = 0.0` does not orthogonalize `K1_tr` against `μ_bg`!).
- Values (`v_tr` vs `v_own`, both scaled by `α = 3.0`): **`cos(v_tr, v_own) = 0.4201`** (median `0.4199`, std `0.0632`), `||v_tr|| = 103.4` vs `||v_own|| = 94.4` (`1.096×`), **uncentered `R² = -0.2729`**, **centered `R² = -0.7288`**! (In `map_quality.json`, `map_out_q11_p8_prose_only_rotation.npz` has `prose_r2 = -0.0042` and `bg_r2 = -0.1004`.) So `M_out` really *is* severely noisy — negative `R²` on `s1` deltas — and clearly accounts for the majority of the **single-edit bare-recall** gap (`72.1% → 35.7%`, while `phi_key_qwen_value` only recovers `+3.6` pts to `39.3%`, paired CI `[-3.57, +10.0]`, `p = 0.35`).

**3. Why "Key wall 97% solved" is a dangerous overstatement:**
- **Gain / over-driving confound at `α = 3.0`:** In `s1`, `phi_own` fires with `mean g_q0 = 0.834` (injecting `~2.50 × δ_φ`, higher than Phi's `α = 1.5–2.0` optimum!), whereas `qwen_key_phi_value` fires with `mean g_q0 = 0.401` (injecting `~1.20 × δ_φ`, right in Phi's sweet spot!). Inspecting the `2×2` contingency table (`both=90, phi_own_only=14, qk_pv_only=11, neither=25`): `qwen_key_phi_value` actually **beats `phi_own` on 11 items** (`country`: `91.7%` vs `85.4%`; `director`: `100.0%` vs `91.7%`), where `phi_own` fired at `g = 0.75–0.95` and overshot. That gain-matching luck masks substantial key failures on other relations — notably **`place of birth`: `qwen_key_phi_value = 50.0%` vs `phi_own = 100.0%`** (`-50.0` pts; `g_q0 = 0.265`, `wcos = 0.2636`) and `birth year` (`10.7%` vs `17.9%`).
- **Complete per-relation `q0 / para` table (hybrids were omitted from `verdict.json`):**

| Relation (`n`) | `phi_own` | `qwen_key_phi_value` | `phi_key_qwen_value` | `transferred` | `t3_baseline` |
|---|---:|---:|---:|---:|---:|
| `author` (22) | 81.8 / 75.8 | 81.8 / 77.3 | 45.5 / 50.0 | 40.9 / 43.9 | 13.6 / 16.7 |
| `birth year` (28) | 17.9 / 21.4 | 10.7 / 11.9 | 3.6 / 6.0 | 0.0 / 1.2 | 0.0 / 1.2 |
| `citizenship` (22) | 95.5 / 83.3 | 90.9 / 81.8 | 72.7 / 59.1 | 50.0 / 54.5 | 36.4 / 28.8 |
| `country` (48) | 85.4 / 87.5 | **91.7 / 90.3** | 43.8 / 36.8 | 45.8 / 38.9 | 41.7 / 34.0 |
| `director` (12) | 91.7 / 50.0 | **100.0 / 63.9** | 41.7 / 5.6 | 50.0 / 8.3 | 41.7 / 13.9 |
| `place of birth` (8) | **100.0 / 75.0** | **50.0 / 41.7** | 25.0 / 20.8 | 25.0 / 29.2 | 25.0 / 12.5 |

- **Leak and collateral were NEVER measured for `qwen_key_phi_value`!** `results_stage1/leak.jsonl` contains only `transferred`, `t3_baseline`, and `transferred_stack20`; `collateral.jsonl` contains zero hybrid rows. Because `qwen_key_phi_value` uses the **exact same `K1_tr` key** (`g_leak = 0.1059` vs `g_q0 = 0.4014`, ratio `3.79×`) that already produces `8.57%` leak (`15.3%` given `own=1`) with Qwen's weaker value, pairing `K1_tr` with Phi's `2×`-more-potent value (`72.1%` vs `35.7%`) would almost certainly leak **substantially more** than `8.57%`!
- **Head-to-head improvement over `t3_baseline` IS genuine and statistically significant** (paired cluster bootstrap): `q0 +8.57 [+2.14, +15.00]` (`p = 0.0098`), `para +10.48 [+4.76, +16.67]` (`p = 0.0002`), `leak -3.33 [-5.71, -0.95]` (`p = 0.0062`), `strict_hits` `2.06×` (`16 → 33`), `leak | own=1` `27.2% → 15.3%`.

### 3.3 Exact Failure Modes of Stage 1 `NAME_SPECIFIC` and `STACKS`

**1. `NAME_SPECIFIC = FALSE` (`8.57%` leak = `36/420` pairs, `+7.4 [4.5, 10.5]` rise vs `< 5.0` bar):**
- Driven overwhelmingly by **`citizenship` (`15.2%`, `10/66`)** and **`country` (`11.8%`, `17/144`)** — together `27/36` (`75%`) of all leak events — followed by `director` (`8.3%`, `3/36`), `place of birth` (`8.3%`, `2/24`), `author` (`3.0%`, `2/66`), `birth year` (`2.4%`, `2/84`).
- Mechanistic driver: **off-target key firing without `C_bg`**. On leaked pairs (`hit=1`), `mean gain = 0.1962` (median `0.2012`) — **2× higher** than non-leaked pairs (`mean = 0.0974`, median `0.0776`) — and `leak | own=1` is `15.3%` (`23/150`) vs `4.8%` (`13/270`) when `own=0`. Because `β = 0.0` leaves `max|μ_bg · K1_tr| = 0.2712` uncancelled at inference time, any entity whose projected key has residual overlap with the relation template fires `0.20–0.42` on wrong same-relation names (e.g., `s1-041` Senegal firing at `g = 0.416` on `s1-064`).

**2. `STACKS = FALSE` (`transferred_stack20`: `9.3% q0 / 6.0% para`, `8.71` pts col, `6.43%` in-stack entity leak, `2.86%` held-out leak):**
- Not a decoding collapse or garbage output: `139 / 140` `q0` outputs are fluent wrong completions (1 non-ASCII), and `transferred_stack20` (`9.3%`) barely beats naive unorthogonalized summing `transferred_single_sum` (`6.4%`, paired diff `+2.86 [-0.71, +7.14]`, `p = 0.21`; collateral `8.71` vs `8.57`).
- **Exact mathematical diagnosis reconstructed from `parts_s1/s1_vecs.npz`:**

| `stack20` Metric (7 `s1` groups, `ρ = 0.1`, `β = 0.0`) | `transferred_stack20` (`K_tr, V_tr`) | `phi_own_stack20` (`K_own, V_own`) | Ratio / Impact |
|---|---:|---:|---|
| Gram `cond(G_reg)` mean (max) | **17.28** (24.39) | 3.64 (4.62) | **4.7× worse conditioning** |
| Max off-diag `\|cos_G_ij\|` mean | **0.786** | 0.368 | Mapped Qwen keys are strongly collinear |
| Key norm inflation `\|\|K_20\|\| / \|\|K_1\|\|` | **1.233** | 1.041 | Amplifies noise + real-fact collateral |
| Centered true-key self-gain `diag(kc_own · Ke^T)` | **0.320** | 0.898 | `2.8×` weaker target signal |
| Centered 19-edit cross-talk `L2(off(kc_own · Ke^T))` | **0.291** | 0.025 | **11.6× larger cross-talk** (`Ke` orthogonalizes `kc_tr`, NOT `kc_own`!) |
| Centered residual-stream SNR `\|\|own\|\| / \|\|xtalk\|\|` (median) | **1.089** (`33.2 / 29.2`) | **36.50** (`84.8 / 2.5`) | **33.5× SNR collapse** from key mismatch alone |
| **Inference-time (`a_raw = kc_own + μ_bg`) `\|\|own\|\|` / `\|\|19-xtalk\|\|` / `\|\|μ_bg leak\|\|`** | **`34.8` / `49.2` / `53.4`** | **`81.0` / `17.1` / `19.1`** | **`μ_bg` leakage (`53.4`) > own signal (`34.8`)!** |
| **Inference-time residual-stream SNR (median)** | **`0.671`** | **`4.613`** | **Sub-unity SNR → `stack20` mathematically doomed even with perfect `M_out`!** |

**Takeaway:** Fixing `M_out` alone (`V_tr → V_own`) would **NOT** unlock `STACKS` (nor `NAME_SPECIFIC`)! The `stack20` collapse is caused directly by **key mapping error (`wcos = 0.309`) + `β = 0.0` uncancelled `μ_bg` leakage** producing sub-unity inference-time SNR (`0.671`) when 20 edits share a single layer (`L8`).

### 3.4 Independent Cross-Check of 4 Forensic Leads (`reel-opus` / `t2kj`)

All four leads were independently verified directly from raw JSONLs and source files — **all 4 CONFIRMED**:

1. **Stage 0 stacking credit (single-layer joint vs 6-layer MEMIT + `C_bg`):** **CONFIRMED.** On identical `s0` names (`n = 140` `q0` / `420` `para`):
   - `single_layer_t3_stack20_sum`: `17/140` (`12.14%`) `q0`, `53/420` (`12.62%`) `para`, `5.14` pts col, `7.14%` (`10/140`) in-stack leak.
   - `single_layer_t3_stack20_joint`: **`105/140` (`75.00%`) `q0`**, **`296/420` (`70.48%`) `para`**, **`3.00` pts col**, **`0.71%` (`1/140`, `1/578` pair) in-stack leak**, and **held-out leak was NOT measured** (`results_stage0/leak.jsonl` has only `memit_stack20` and `memit_static_stack20`).
   - Exact incremental lift of 6-layer iterative MEMIT + `C_bg` (`memit_stack20`: `111/140 = 79.29%` `q0`, `286/420 = 68.10%` `para`, `2.14` pts col) over `single_layer_t3_stack20_joint`: **`+6/140` (`+4.29` pts `q0`, 95% CI `[-2.14, +11.43]`, `p = 0.260`)**, **`-10/420` (`-2.38` pts `para`, `[-6.67, +1.90]`, `p = 0.300`)**, **`-0.86` pts col (`[-2.29, +0.57]`, `p = 0.298`)**, and `-0.71` pts in-stack leak (`0/140` vs `1/140`). Overwhelmingly, the **joint Gram solve** drove the `+62.9` pt `q0` / `+57.9` pt `para` stacking recovery (`12.1% → 75.0%`), while `C_bg` (`β=50`) drove held-out leak suppression (evidenced on `dev` `sweep.jsonl` and vs Thread 3).
2. **Exact fraction of the `phi_own − transferred` gap in `M_out`:** **CONFIRMED.** Exact integer hit counts in `results_stage1/raw.jsonl` are `phi_own = 104/140` (`74.29%`) `q0` / `285/420` (`67.86%`) `para`, `qwen_key_phi_value = 101/140` (`72.14%`) / `278/420` (`66.19%`), `phi_key_qwen_value = 55/140` (`39.29%`) / `137/420` (`32.62%`), `transferred = 50/140` (`35.71%`) / `132/420` (`31.43%`):
   - `q0` fraction `(qwen_key_phi_value − transferred) / (phi_own − transferred)` = **`51/54 = 94.44%`** (or **`94.30%`** from 1-dp rounded `36.4 / 38.6`) — **not `95%`**. From the symmetric decomposition `(phi_own − phi_key_qwen_value) / (phi_own − transferred)` = **`49/54 = 90.74%`**.
   - `para` fraction is **`146/153 = 95.42%`** (rounded `95.34%`) via `qwen_key_phi_value`, or **`148/153 = 96.73%`** via `phi_key_qwen_value`.
   - Use **`94.4%` (`51/54`) for `q0`** (and `95.4%` / `146/153` for `para`), rather than rounding `q0` up to "95%".
3. **`qwen_key_phi_value` leak/collateral unmeasured & `transferred` leak = `8.57%`:** **CONFIRMED.** `results_stage1/leak.jsonl` contains **0 rows** for `qwen_key_phi_value` or `phi_key_qwen_value` (only `transferred: 420`, `t3_baseline: 420`, `transferred_stack20: 420`), and `results_stage1/collateral.jsonl` contains **0 rows** for either hybrid arm. Full `transferred` (which shares the exact same `K1_tr` key) leaks **`36/420 = 8.57%`** (`+7.4 [4.5, 10.5]` rise, **`NAME_SPECIFIC = FALSE`**; `15.3%` conditional on `own = 1`). Thus "key wall solved" holds only for single-edit recall, not specificity or stacking.
4. **Cartridge load/injection wall-clock time not benchmarked:** **CONFIRMED.** Zero latency or wall-clock micro-benchmarks for cartridge loading, solving, or injection exist anywhere in `experiments/memory_cartridge/` (`*.py`, `SPEC.md`, `REPORT.md`, `verdict.json`). The only timing fields on disk are coarse end-to-end `dev`-sweep evaluation durations in `results_stage0/sweep.jsonl` (`25.1–64.3s` per config including full greedy generation over 60 `dev` entities + 100 `real_dev` facts). No runtime or latency claims can be made without dedicated `--alone` micro-benchmarks.

---

## 4. Claims Matrix for Whitepaper / Blog

### A. Claims Fully Verified
1. **Stage 0 pre-registered gate PASSED cleanly (`GATE = TRUE`):** Multi-layer MEMIT (`[6..11]` iterative, `C_bg` `β=50, center=True, ρ=0.1, α=1.5`) on 140 strictly fresh entities (7 × 20 simultaneous edits) achieves **`79.3% [70.0, 87.9]` `q0`** (`79.3%` `starts_with`), **`68.1% [59.3, 76.7]` `para`**, **`1.19%` held-out leak (`+0.5` rise)**, **`0.00%` in-stack leak (`0/140`, `0/578`)**, **`2.14` pts collateral (`p95=3.7, worst=4.0`)**, and **`+75.7 [66.4, 84.3]` margin** over best control. `memit_static_stack20` (`[5..8]`) achieves `76.4% / 68.6%`, `1.19% / 0.00%` leak, `1.43` pts collateral.
2. **Stage 1 pre-registered `TRANSFER = TRUE` verified on 140 strictly fresh entities (zero gradients, zero `s1` Phi exposure):** Single-edit `transferred` (`q11 → p8`, `bg_delta_r10` key + `prose_only/rotation` value) achieves **`35.7% [26.4, 45.0]` `q0`**, **`31.4% [23.3, 40.2]` `para`**, **`+34.3 [24.3, 42.9]` `q0` margin** (`≥ 30`), **`+30.7 [22.6, 39.5]` `para` margin** (`≥ 20`), **`0.03` pts collateral (`p95=2.0, worst=3.0` across 14,000 rows)**, and strong causal value-swapping (`true_key_wrong_value` follows swapped object `39.3%` `q0` / `35.0%` all vs `0.0%` target).
3. **Genuine, statistically significant head-to-head gain over Thread 3 (`t3_baseline`) on identical fresh `s1`:** `bg_delta_r10` + `center = True` triples whitened key cosine (`0.1073 → 0.3092`), raises `q0` by **`+8.6` pts (`p=0.0098`)**, `para` by **`+10.5` pts (`p=0.0002`)**, cuts leak by **`-3.3` pts (`p=0.0062`, `11.9% → 8.57%`)**, doubles strict zero-leak hits (`11.4% → 23.6%`), and cuts `leak | own=1` from `27.2%` to `15.3%`.
4. **Stage 1 negative verdicts (`NAME_SPECIFIC = FALSE`, `STACKS = FALSE`) are honestly reported and independently confirmed.**
5. **Zero entity/word/suffix/syllable/real-fact overlap** with Thread 3 and all prior experiments, **416/416 map hashes intact**, **0/44,660 grading discrepancies**, and **verified zero peeking** at `s0` or `s1` prior to locking.

### B. Mandatory Redlines & Caveats for Whitepaper / Blog
1. **Replace "Key wall 97% solved / 95% of remaining gap is in `M_out`"** with: *"For **single-edit bare-name recall** at `α = 3.0`, Qwen's `bg_delta_r10` key reaches 97% of `phi_own` (`72.1%` vs `74.3%`, with `phi_own` slightly over-driven at `g=0.83` vs `0.40`), confirming that `M_out` (`cos=0.42`, `R²=-0.73`) dominates the remaining **single-edit recall** gap. However, key alignment (`wcos=0.31`, `β=0`) is **not** solved for specificity or stacking: leak/collateral were unmeasured for `qwen_key_phi_value`, `place of birth` drops 50 pts (`100%→50%`), and key mismatch + uncancelled `μ_bg` drives `stack20` inference-time SNR down to `0.67`."*
2. **Explicitly disclose Stage 1's dev-selected architectural pivot (Amendment 3):** Stage 1 did **not** transfer multi-layer MEMIT (`M ∈ {4,6}`) or `C_bg` (`β>0`) or deeper Qwen layers (`>L11`); all three degraded cross-model transfer on `dev`, so locked Stage 1 reverted to **single-layer `q11 → p8` (`M=1, β=0.0`)** with `bg_delta_r10` + `center=True`.
3. **Qualify Stage 0 mechanism attribution:** Credit **joint Gram solving** for the stacking recall jump (`12.1%→75.0%` single-layer; `27.1%→79.3%` multi-layer), credit **`C_bg` (`β=50`)** for held-out leak suppression (evidenced on `dev` sweep and vs Thread 3; held-out leak was not run on `single_layer_t3_stack20_joint` on `s0`), and state plainly that multi-layer `[6..11]` vs single-layer `L8` joint solve is **not** statistically separated on `s0` recall (`+4.3 q0`, `-2.4 para`) or collateral (`-0.86`).
4. **Disclose dense float32 per-group mismatches:** Aggregate metrics agree within `0.0–1.4` pts, but 2/7 Stage 0 groups (`[0,2,1,2,1,0,1]`) and 1/7 Stage 1 `stack20` groups (`[1,0,3,0,1,0,1]`) exceeded `SPEC.md`'s `≤ 1` per-group mismatch criterion.
5. **Fix `REPORT.md` line 73 SHA-256 typo** for `results_stage0/leak.jsonl` (true hash: `d492d1707af994d89322978b254d57db23c56c09d81a5be17a1c1b8d74fdbee3`), use exact `M_out` gap fraction **`94.4%` (`51/54`) on `q0`** (`94.3%` from 1-dp rounded; `95.4%` = `146/153` on `para`) rather than "95%", note that Stage 1 dev-sweep JSONs (`diag_stage1_*.json`, `lock_sweep.json`) were not saved to disk, note that **cartridge load/injection wall-clock latency was never benchmarked**, and retain disclosure that the 176 `(relation, object)` target values reuse Thread 3's `deep_name` donor bank.

### C. What Cannot Be Claimed
- **Cannot claim** "the cross-model key wall is 97% solved" or that "fixing `M_out` alone will unlock `NAME_SPECIFIC` and `STACKS`" (disproven by `wcos=0.31`, unmeasured hybrid leak, `-50` pt `place of birth` drop, and `stack20` inference-time `SNR = 0.671`), nor cite "95%" for `q0` (exact is `51/54 = 94.4%`, or `49/54 = 90.7%` via `phi_key_qwen_value`).
- **Cannot claim** any cartridge load, solve, or injection wall-clock latency / speedup numbers (never benchmarked).
- **Cannot claim** that Stage 1 demonstrated multi-layer MEMIT or `C_bg` cross-model transfer (locked Stage 1 used `M = 1, β = 0.0`).
- **Cannot claim** that multi-layer MEMIT statistically outperformed single-layer joint solve on Stage 0 recall, paraphrase, or collateral (all paired 95% CIs cross 0; single-layer joint achieved `70.5%` para vs `68.1%` MEMIT and `0.71%` in-stack leak).
- **Cannot claim** `qwen_key_phi_value` is name-specific or collateral-free (neither metric was collected for hybrid arms).
- **Cannot claim** Stage 1 dev-sweep numbers (`diag_stage1_*`, `lock_sweep`) were independently audited from raw artifacts (only `s0` and `s1` test artifacts and Stage 0 `sweep.jsonl` exist on disk).
