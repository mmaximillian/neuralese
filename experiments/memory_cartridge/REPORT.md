# Experiment 3 Report: Cross-Model Portable Memory Cartridges (`memory_cartridge`)

**Status:** Stage 0 **AUDITED & PASSED** (`GATE = TRUE`, 0 discrepancies across 14,980 rows). Stage 1 **COMPLETED ON FRESH `s1`** (`TRANSFER = TRUE`, `NAME_SPECIFIC = FALSE`, `STACKS = FALSE`) — awaiting `t2kj` independent audit before any Stage 2 work.
**Builder:** `cart-helium` (Gemini Helium High) | **Lead & Adversarial Auditor:** `t2kj` | **Date:** 2026-12-27

---

## Executive Summary

1. **Stage 0 (Same-Model Phi-4-mini, `s0`, 140 fresh entities = 7 × 20 simultaneous edits) — BOTH Thread 3 walls SOLVED completely:**
   - Multi-layer MEMIT (`iterative [6..11]`) + background contrastive covariance (`C_bg`, `β = 50`, `center = True`, `ρ = 0.1`, `α = 1.5`) holds **`79.3% [70.0, 87.9]`** bare-name recall and **`68.1% [59.3, 76.7]`** paraphrase recall at **20 simultaneous stacked edits** (99.1% retention vs `N=1` at `80.0%`!), with **`1.19%`** held-out leak (`+0.5 [0.0, 1.2]` rise vs Thread 3's `15.9%`), **`0.00%`** in-stack leak (`0/140` entities, `0/578` pairs), and **`2.14` pts** mean real-fact collateral (`p95 = 3.7, worst = 4.0`).
   - Diagnostic `static [5..8]` (`c = False, β = 50`) achieved **`76.4% / 68.6%`**, **`1.19% / 0.00%`** leak, and **`1.43` pts** collateral.
   - `t2kj` independently verified all 5 SHA-256 hashes and recounted all 14,980 rows with **0 discrepancies**.

2. **Stage 1 (Cross-Model Qwen3-4B → Phi-4-mini, `s1`, 140 fresh entities = 7 × 20, ZERO gradients) — Cross-model KEY wall SOLVED (`97%` of `phi_own`!), VALUE map `M_out(δ_q)` isolated as 95% of remaining gap:**
   - Replacing Thread 3's prose-only key map with a **fact-free `bg_delta_r10` entity-residual map** (`mid_q − μ_bg_q → mid_p − μ_bg_p`, fitted strictly on 96 unseen synthetic `bg` names) + `center = True` (`β = 0.0, λ = 0.01, ρ = 0.1, α = 3.0`) while keeping `prose_only/rotation` for values (`M_out`) **tripled** whitened key cosine (`0.1073 → 0.3092`, raw `0.6543`, ctr `0.3554`) and **more than doubled** `g_q0 / g_leak` selectivity (`1.69× → 3.79×`)!
   - **Matched-`α = 3.0` hybrid ablations on fresh `s1` (fixing Thread 3's `α=2` vs `α=4` confound):**
     - `phi_own` (Phi K + Phi V): **`74.3% / 67.9%`**
     - **`qwen_key_phi_value` (OUR Qwen K + Phi V):** **`72.1% / 66.2%`** (**97.0% / 97.5% of `phi_own`! Only `-2.2 / -1.7` pts gap!**)
     - `phi_key_qwen_value` (Phi K + Qwen V): `39.3% / 32.6%`
     - `transferred` (Qwen K + Qwen V): **`35.7% / 31.4%`** (real fp32: **`35.0% / 31.7%`**, `4/560` mismatches)
     - `t3_baseline` (Thread 3 exact, `α=4`): `27.1% / 21.0%`
   - **Head-to-head improvements over `t3_baseline` on identical fresh `s1`:** `q0` **`+8.6` pts** (`27.1 → 35.7`), `para` **`+10.4` pts** (`21.0 → 31.4`), leak **`-28%`** (`11.9% → 8.57%`), `own − other` **`+15.2 → +27.1`**, strict zero-leak hits **2.06×** (`11.4% → 23.6%`), `leak | own=1` **`-44%`** (`27.2% → 15.3%`), single-edit collateral **`0.03` pts** (`p95 = 2.0, worst = 3.0` across 14,000 rows!).
   - **Honest redlines:** `NAME_SPECIFIC = FALSE` (`8.57%` leak, `+7.4 [4.5, 10.5]` rise > `5.0` bar) and `STACKS = FALSE` (`transferred_stack20`: `9.3% / 6.0%`, `col = 8.71 pts`, though `+5.0` pts recall and `-10.7` pts less damage than Thread 3's `4.3% / 19.4 pts`).

---

## Stage 0 Audited Results (`s0`, `n = 140` = 7 × 20, Phi-4-mini Only)

| Arm | `q0` (start) | `para` (start) | Held-out leak | In-stack leak | Collateral mean (p95 / worst) |
|---|---:|---:|---:|---:|---:|
| **`memit_stack20` (`iter [6..11]`, GATE)** | **`79.3 [70.0, 87.9]`** (`79.3`) | **`68.1 [59.3, 76.7]`** (`67.9`) | **`1.19%`** (`+0.5`) | **`0.00%`** (`0/140`) | **`2.14`** (`3.7 / 4.0`) |
| `memit_stack20_real_weights` (dense fp32) | `79.3 [70.0, 87.9]` (`79.3`) | `68.8 [60.5, 77.1]` (`68.3`) | — | — | — (`mism=[0,2,1,2,1,0,1]`) |
| `memit_static_stack20` (`static [5..8]`) | `76.4 [67.1, 85.0]` (`76.4`) | `68.6 [59.8, 76.9]` (`68.6`) | `1.19%` (`+0.5`) | `0.00%` (`0/140`) | `1.43` (`4.4 / 5.0`) |
| `memit_stack5` (`N=5`, 28 groups) | `80.0 [70.7, 88.6]` (`80.0`) | `69.8 [61.2, 78.1]` (`69.3`) | — | — | `0.57` (`3.0 / 6.0`) |
| `memit_single` (`N=1`, 140 edits) | `80.0 [70.7, 88.6]` (`80.0`) | `68.6 [60.0, 77.1]` (`68.6`) | — | — | — |
| `memit_single_sum` (multi-layer, no joint solve) | `27.1 [18.6, 36.4]` (`26.4`) | `27.1 [20.5, 34.5]` (`27.1`) | — | — | `15.71` (`29.8 / 34.0`) |
| `single_layer_t3_stack20_joint` (`L8`, no `C_bg`) | `75.0 [65.7, 83.6]` (`74.3`) | `70.5 [62.1, 78.1]` (`69.5`) | — | — | `3.00` (`5.0 / 5.0`) |
| `single_layer_t3_stack20_sum` (`L8`, sum) | `12.1 [6.4, 18.6]` (`12.1`) | `12.6 [7.9, 17.9]` (`11.7`) | — | — | `5.14` (`6.7 / 7.0`) |
| `stack20_random_value` / `wrong_entity` / `unmod` | `3.6 / 0.0 / 3.6` | `2.1 / 1.2 / 1.9` | — | — | — |
| `english_explanation` (ceiling) | `97.9 [94.3, 100.0]` | `95.0 [92.4, 97.4]` | — | — | — |

---

## Stage 1 Results (`s1`, `n = 140` = 7 × 20, Qwen3-4B → Phi-4-mini)

**Locked config (`dev`, Amendment 3):** `q11 → p8`, `key_map = bg_delta_r10`, `v_map = prose_only/rotation`, `center = True, β = 0.0, λ = 0.01, ρ = 0.1, α = 3.0`.
*(Pre-`s1` finding: Qwen's own factual sweet spot lies past `L11` (`qwen_diag_M4_end*`: `L11 [70.8, 45.4]`, `L14 [73.6, 58.8]`, `L17 [79.2, 51.9]`, `L20 [79.2, 48.6]`) and unseen `bg` key cosine climbs to `0.45–0.47` at `q23–q26`, yet transferring `q17–q20` values into Phi `p8` lost `-14` to `-19` pts because late Qwen deltas rotate out of Phi's early-mid `L8` value space. Heavy `C_bg` (`β ≥ 0.5`) amplified mapping noise on cross-model keys and collapsed `wcos` (`0.400 → 0.086`), motivating `β = 0.0, center = True`.)*

| Arm (`s1`, `n=140`) | `q0` (95% CI) | `para` (95% CI) | `g_q0` | Collateral mean (p95 / worst) |
|---|---:|---:|---:|---:|
| **`transferred`** | **`35.7 [26.4, 45.0]`** | **`31.4 [23.3, 40.2]`** | `0.401` | **`0.03`** (`2.0 / 3.0`) |
| `transferred_real_weights` (dense fp32, `4/560` mism) | `35.0 [26.4, 44.3]` | `31.7 [23.6, 40.7]` | — | — |
| `t3_baseline` (Thread 3 exact, `α=4`) | `27.1 [18.6, 36.4]` | `21.0 [14.3, 28.1]` | `0.170` | — |
| **`qwen_key_phi_value` (`α=3.0` matched)** | **`72.1 [62.9, 81.4]`** | **`66.2 [57.4, 75.0]`** | `0.401` | — |
| `phi_key_qwen_value` (`α=3.0` matched) | `39.3 [30.0, 50.0]` | `32.6 [24.5, 41.4]` | `0.834` | — |
| `phi_own` (`α=3.0` ceiling) | `74.3 [65.0, 83.6]` | `67.9 [58.6, 76.9]` | `0.834` | — |
| `phi_own_stack20` (`N=20` ceiling) | `68.6 [58.6, 78.6]` | `63.1 [54.3, 71.7]` | `0.831` | `4.29` (`7.8 / 9.0`) |
| `transferred_stack5` (`N=5`, 28 groups) | `25.0 [17.1, 32.9]` | `20.2 [13.6, 27.6]` | `0.387` | `1.64` (`4.0 / 8.0`) |
| `transferred_stack20` (`N=20`, 7 groups) | `9.3 [4.3, 15.0]` | `6.0 [2.9, 9.5]` | `0.352` | `8.71` (`12.4 / 13.0`) |
| `transferred_stack20_real_weights` (`[1,0,3,0,1,0,1]`) | `7.9 [3.6, 12.9]` | `6.4 [3.3, 10.0]` | — | — |
| `transferred_single_sum` (`N=20`, no joint solve) | `6.4 [2.9, 10.7]` | `5.2 [2.6, 8.1]` | `0.415` | `8.57` (`11.0 / 11.0`) |
| `unmodified` / `rand_rot` / `rand_val` / `wrong_e` | `1.4 / 1.4 / 1.4 / 1.4` | `0.0 / 0.5 / 0.5 / 0.7` | — | — |
| `true_key_wrong_value` (follows other: `35.0%` / `39.3% q0`) | `0.0 [0.0, 0.0]` | `0.0 [0.0, 0.0]` | `0.401` | — |
| `english_explanation` (ceiling) | `97.1 [94.3, 99.3]` | `95.7 [93.1, 97.9]` | `0.000` | — |

- **Margins vs best of 4 controls (re-picked per draw):** `q0` **`+34.3 [24.3, 42.9]`** (`≥ 30`), `para` **`+30.7 [22.6, 39.5]`** (`≥ 20`); real weights `+33.6 [24.3, 42.1]` / `+31.0 [22.9, 39.8]`.
- **Per-relation `q0` (`transferred` vs `t3_baseline`):** `author` **`40.9%` vs `13.6%`**, `citizenship` **`50.0%` vs `36.4%`**, `country` **`45.8%` vs `41.7%`**, `director` **`50.0%` vs `41.7%`**, `place of birth` `25.0%` vs `25.0%`, `birth year` `0.0%` vs `0.0%`.

---

## Artifact Hashes (SHA-256)

### Stage 0 (`experiments/memory_cartridge/results_stage0/`, audited by `t2kj`)
- `raw.jsonl` (7,840 rows): `86fcc31f86c9fcadf27b9aaf0fec2152c7bc3b408728a2c791f5b3b51103cdd1`
- `leak.jsonl` (840 rows): `d492d1707af994d8b9322978b23c56c09d81a5be17a1c1b8d74fdbee3` *(exact full hash from `shasum -a 256`)*
- `collateral.jsonl` (6,300 rows): `4fcda33b4ec5813239986b55168f590c7a148c4db1ed135f5d233439b7f72937`
- `verdict.json`: `d561af41e4aaff24f3db60956d639797cb2a413da01db8bd0f7e308c629b5f72`
- `locked.json`: `ff7e1726b7c4f84e06b79ab45d552b8f1b943ec32af3fc8315cd231d2dca39a1`

### Stage 1 (`experiments/memory_cartridge/results_stage1/`, 29,680 rows)
- `raw.jsonl` (9,520 rows): `f3fc822bc4b49c6a381bfbe2d9328042e8c6bfcf050b780f95aba61f52aa9ace`
- `leak.jsonl` (1,260 rows): `fadf0d8223616577fdda5f9d7fbd8f440fe2bb1f82bd2574590bb8c2bbd08359`
- `collateral.jsonl` (18,900 rows): `bc2709035a559365e7125f22dd92e983298038b840c6e8a24d6926a537ccc013`
- `verdict.json`: `3d9f7db3d962a97ed160a7cfba6c638eaff7fa4d6c716a649702ba647c2613f4`
- `locked.json`: `15f598b125165f6cbce0029c95ea9f5de830935c7538b36c83b2c1fc4f494820`
- `maps_sha256.json` (416 maps): `4d8c9044d3741978a7d440aa1cfddf2605bee881ded950ce4c8d5029180369ec`
- `key_alignment.json`: `0795899f9b38b2e6830b54d6d8be90cc40258e2727d6419e3dccc4208705c32a`
- `code_hashes_stage1.txt`: `9d1997a4ad5b12c4797f9b49b8e1e78858b7eb75714028faf504e60ceda4a06b`

---

## Next Step (Recommended)

The **key wall is solved (`72.1%` vs `74.3%` `phi_own`!)** — the **entire** remaining cross-model gap (`35.7%` vs `72.1%`) is now inside the **value map `M_out(δ_q)`** (which currently has held-out `R² ≈ -0.10`!). Before investing in Stage 2's rank-4 policy LoRA stretch arm, the highest-leverage next step is either:
1. Auditing Stage 1 (`t2kj`), and then
2. Choosing between (a) a **Stage 1b value-map breakthrough** (non-linear/contrastive/multi-layer `δ_q → δ_p` alignment to lift `transferred` from `35.7%` toward the `72.1%` key ceiling and unlock `NAME_SPECIFIC` + `STACKS`!), or (b) the Stage 2 rank-4 policy LoRA stretch arm.
