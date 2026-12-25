# Independent Raw-JSONL Recount — Thread 3 (`fast_engram`) Stage 1 (Final Audited Report)

**Audited Verdict:**
- **`TRANSFER = TRUE`** (`q0` margin `+42.3 [33.1, 51.4]` ≥ 30; `para` margin `+32.2 [23.7, 40.6]` ≥ 20; collateral mean `0.73` < 5, `p95 = 3.00` < 10)
- **`NAME_SPECIFIC = FALSE`** (*"passed, but not tied to the name"* — leaks `+14.3 [9.9, 19.0]` pts to other invented names of the same relation)
- **`STACKS = FALSE`** (`stack20` collapses to `4.3% / 2.9%`, collateral `19.43%`; `stack20_joint` `15.0% / 9.3%`, collateral `11.00%`)
- **Stage 0 (recounted earlier in `STAGE0_RECOUNT_helium.md`):** `GATE = TRUE` | `NAME_SPECIFIC = FALSE` | `q0` *passed, not secure* (`74.6% [64.5, 84.1]`).

**Auditor:** `eng-helium` (standalone script, zero imports from Builder code) | **Builder:** `eng-opus` | **Lead:** `t2kj` | **Date:** 2026-12-24
**Pass hygiene:** Single pass over `s1` (`142` entities, `71` value clusters). Locked on `dev`: `qwen_layer = 11` (edge of `[7, 9, 11]`), `map = rotation`, `route = mid`, `alpha = 4` (with Stage 0's `PL = 8`, `LAM = 0.001`, `replace`). Zero gradient calls on Phi or Qwen; raw `k_q`/`δ_q` cross neutral maps and keys are re-whitened with Phi's neutral `C`.

---

## 1. Hash & Regrade Verification
- All **7** hashes in `code_hashes_stage1.txt`: **OK**.
- All **18** neutral map SHA-256 hashes match `maps_sha256.json` (`3ff8e6dc6b1c`) and `locked.json` (`cf1633aaca7f`): **OK**.
- All **3** split hashes (`s1`, `real_test`, `donors`): **OK**.
- `raw.jsonl` (`49a506b628d9`): **`0 / 8,914`** `hit` mismatches, **`0`** `hit_start`, **`0`** `hit_other`, **`0`** `hit_unedited`. All 11 main arms cover exact `142 × 4 = 568` `s1` rows.
- `qwen_s1_raw.jsonl` (`310d0000adf9`): **`0 / 1,136`** mismatches.
- `collateral.jsonl` (`d23c2eb905f5`): **`0 / 21,200`** `hit_unedited` and **`0 / 21,200`** `hit_edited` mismatches.
- `verdict.json` (`a7295f10bdf0`): `phi_weights_unchanged = true`.
- `hit=1 & hit_start=0` across `transferred` + `transferred_real_weights`: **1 row only** (`s1-001`, `p1`, `" in Italy."` — zero negation loopholes).

---

## 2. Recounted Metrics (95% Cluster Bootstrap, 71 Value Clusters, 10k Draws, Independent Seed 42)

| Arm | `q0` (appears-in) | `para` (appears-in) | `start=True` (`q0`/`para`) | `p1 / p2 / p3` | Mean `q0` Gain |
|---|---|---|---|---|---|
| `unmodified` | `1.4 [0.0, 3.5]` | `0.5 [0.0, 1.2]` | `1.4 / 0.5` | `0.7 / 0.7 / 0.0` | `0.000` |
| `random_rotated` | `1.4 [0.0, 3.5]` | `0.2 [0.0, 0.7]` | `1.4 / 0.2` | `0.7 / 0.0 / 0.0` | `0.016` |
| `random_value_true_key` | `1.4 [0.0, 3.5]` | `0.7 [0.0, 1.9]` | `1.4 / 0.7` | `0.7 / 0.7 / 0.7` | `0.173` |
| `wrong_entity` | `1.4 [0.0, 3.5]` | `0.7 [0.0, 1.9]` | `1.4 / 0.7` | `1.4 / 0.7 / 0.0` | `0.091` |
| `true_key_wrong_value` | `1.4 [0.0, 3.5]` | `0.7 [0.0, 1.6]` | `1.4 / 0.7` | `0.7 / 1.4 / 0.0` | `0.173` |
| **`transferred`** | **`43.7 [34.5, 52.8]`** | **`32.9 [24.6, 41.5]`** | **`43.7 / 32.6`** | `30.3 / 33.8 / 34.5` | **`0.173`** |
| **`transferred_real_weights`** | **`43.7 [34.5, 52.8]`** | **`32.6 [24.4, 41.1]`** | **`43.7 / 32.6`** | `31.0 / 33.1 / 33.8` | n/a |
| `qwen_key_phi_value` (`A0=2`) | `16.2 [9.2, 23.2]` | `13.4 [8.7, 18.5]` | `16.2 / 13.4` | `10.6 / 14.8 / 14.8` | `0.173` |
| `phi_key_qwen_value` (`α=4`) | `49.3 [39.4, 59.2]` | `42.3 [33.6, 50.9]` | `47.9 / 41.3` | `34.5 / 45.1 / 47.2` | `0.953` |
| `phi_own` (ceiling, `A0=2`) | `82.4 [73.9, 90.1]` | `76.3 [67.4, 84.5]` | `82.4 / 75.8` | `72.5 / 77.5 / 78.9` | `0.953` |
| `qwen_own_L11` (in Qwen) | `85.2 [77.5, 92.3]` | `66.7 [59.2, 73.7]` | n/a | n/a | n/a |
| `english_explanation` | `97.9 [95.1, 100.0]` | `95.8 [93.4, 97.9]` | `97.9 / 92.7` | `87.3 / 100.0 / 100.0` | `0.000` |

- **Margins vs. best of 4 controls (re-picked per draw):**
  - `transferred`: `q0` **`+42.3 [33.1, 51.4]`** | `para` **`+32.2 [23.7, 40.6]`** (`start=True`: `+42.3` / `+31.9`).
  - `transferred_real_weights`: `q0` **`+42.3 [33.1, 51.4]`** | `para` **`+31.9 [23.5, 40.4]`** (`start=True`: `+42.3` / `+31.9`).
- **Causal value swap (`true_key_wrong_value`):** follows other value **`27.5%`** (`start=True: 27.1%`; `q0` only: **`34.5%`**) vs. `0.5%` unmodified (compare Stage 0 Phi: `57.1%`).
- **Collateral (142 edits × 100 real test facts, `start=True`):** unedited `90.0%`; mean net drop **`0.73 [0.53, 0.94]`** (< 5); `p95` **`3.00`** (< 10); worst **`5.00`** (`s1-017`, `birth year`); gross `T→F = 1.70%` (`F→T = 0.97%`); other 10 rels `1.63%`, same 6 rels `-0.52%`, object-disjoint `0.76%`; `max_gain` mean `0.027` (`p95=0.046`, max `0.203`).

---

## 3. Leak, Same-Edit Specificity (Post-Hoc), & Per-Relation Breakdown

### `NAME_SPECIFIC = FALSE`
- Overall (`426` pairs): edited **`15.5%`** vs. unedited **`1.2%`**, rise **`+14.3 [9.9, 19.0]`** (`start=True` rise `+14.3%`). Mean leak gain **`0.096`** vs. right-name `q0` gain **`0.173`** (only **1.8×–1.9×** separation, vs. Stage 0's **5.5×**).
- Shared last-4 chars (`n=19`): **`42.1%`** edited vs. `0.0%` unedited (`+42.1%`, gain `0.156`).
- Disjoint last-4 chars (`n=407`): **`14.3%`** edited vs. `1.2%` unedited (**`+13.0%`**, gain `0.093`) — **still >10% with disjoint endings.**

### Extra Post-Hoc Check: Same-Edit Own-Name Minus Other-Name (`q0`, `n=142`, 71 clusters)
- Overall: own **`43.7%`** minus other **`15.5%`** = **`+28.2 [20.2, 36.4]`** (`start=True`: **`+28.2 [20.2, 36.4]`**; diff-in-diff net of unmodified: **`+27.9 [20.0, 36.2]`**).
- Disjoint last-4 chars only (`n=142`): own **`43.7%`** minus other **`14.7%`** = **`+29.0 [20.9, 37.3]`**.
- **Conditioned on `own=1` (`n=62`):** the same edit leaks onto **`27.4%`** of other same-relation names (`own=0`: `6.2%`).
- **Strict name-specific hits (`own=1` AND `0/3` other leaks):** **`25 / 142 = 17.6%`** (`40.3%` of the 62 hits).

| Relation (`n`) | `own q0` | `other q0` | `own − other` | `lk_rise` | `transferred` (`q0`/`para`) | `phi_own` (`q0`/`para`) | `english` (`q0`/`para`) |
|---|---|---|---|---|---|---|---|
| `author` (`24`) | `66.7%` | `22.2%` | **`+44.4%`** | `+22.2%` | `66.7 / 43.1` | `100.0 / 84.7` | `100.0 / 100.0` |
| `director` (`12`) | `16.7%` | `11.1%` | `+5.6%` | `+8.3%` | `16.7 / 11.1` | `100.0 / 83.3` | `100.0 / 100.0` |
| `country` (`48`) | `54.2%` | `21.5%` | **`+32.6%`** | `+18.8%` | `54.2 / 45.8` | `93.8 / 88.9` | `95.8 / 97.9` |
| `citizenship` (`22`) | `50.0%` | `12.1%` | **`+37.9%`** | `+12.1%` | `50.0 / 45.5` | `90.9 / 89.4` | `95.5 / 80.3` |
| `place of birth` (`8`) | `62.5%` | `20.8%` | **`+41.7%`** | `+20.8%` | `62.5 / 20.8` | `100.0 / 79.2` | `100.0 / 91.7` |
| `birth year` (`28`) | `7.1%` | `2.4%` | `+4.8%` | `+2.4%` | `7.1 / 4.8` | `28.6 / 33.3` | `100.0 / 100.0` |

---

## 4. Stacking (`STACKS = FALSE`)

| Arm | Groups (`n`) | `q0` (alone / ret.) | `para` (alone / ret.) | Collateral mean / `p95` / worst |
|---|---|---|---|---|
| `stack5` | `28` (`140`) | `18.6%` (`43.6%` / `42.6%`) | `11.4%` (`33.3%` / `34.3%`) | `3.71%` / `7.00%` / `8.00%` |
| `stack5_joint` | `28` (`140`) | `27.1%` (`43.6%` / `62.3%`) | `17.4%` (`33.3%` / `52.1%`) | `2.71%` / `5.65%` / `6.00%` |
| `stack20` | `7` (`140`) | **`4.3%`** (`44.3%` / **`9.7%`**) | **`2.9%`** (`33.1%` / **`8.6%`**) | **`19.43%`** / `23.70%` / **`24.00%`** |
| `stack20_joint` | `7` (`140`) | `15.0%` (`44.3%` / `33.9%`) | `9.3%` (`33.1%` / `28.1%`) | `11.00%` / `16.80%` / `18.00%` |

---

## 5. What We Cannot Claim (Redlines)

1. **NOT clean name-specific binding yet:** `NAME_SPECIFIC = FALSE` (`+14.3` pts leak, `+13.0` even on disjoint last-4 chars; **`27.4%`** leak when `own=1`; only **`17.6%`** strict `own=1 & 0/3 leak` hits). Because the mapped key only had `0.110` cosine with Phi's key (`gain 0.173` vs `0.091` wrong name), `α=4` pushed hard enough to drag unrelated same-relation invented names along.
2. **NOT scalable to multi-engram memory:** `STACKS = FALSE`. Summing 20 edits destroys both recall (`4.3%`) and real facts (`19.43%` drop); even closed-form joint orthogonalization only reaches `15.0%` recall with `11.00%` real-fact drop.
3. **NOT competitive with plain English or same-model ceiling:** `43.7% / 32.9%` trails `phi_own` (`82.4% / 76.3%`), `qwen_own_L11` (`85.2% / 66.7%`), and `english_explanation` (`97.9% / 95.8%`).
4. **NOT a clean `α`-matched ablation of `qwen_key_phi_value` vs. `transferred`:** `qwen_key_phi_value` used Stage 0's `A0 = 2`, whereas `transferred` used Stage 1's `α = 4`. Do **not** cite `43.7% vs 16.2%` as evidence that Qwen's value beats Phi's value.
5. **NOT new concepts or 1-shot learning:** Every target value was already known to both models (`≥2` real donors per value in Qwen); `birth year` (`7.1% / 4.8%`) and `director` (`16.7% / 11.1%`) mostly failed; keys were re-whitened with Phi's neutral `C_phi`; and `qwen_layer = 11` sat on the upper edge of `[7, 9, 11]`.

**What we CAN claim (legitimate breakthrough):** Zero-SGD, zero-donor/name-on-Phi transfer of a single rank-1 `δ_q k_qᵀ` associative update across neutral Procrustes maps (with Phi's neutral `C` preconditioner) beats all four pre-registered controls by **`+42.3 [33.1, 51.4]` (`q0`)** and **`+32.2 [23.7, 40.6]` (`para`)** with **`0.73%`** mean collateral (`p95=3.0%`), matches real float32 weight edits identically (`43.7% / 32.6%`), shifts answers causally when the value is swapped (`27.5%` vs `0.5%`), and retains a **`+28.2 [20.2, 36.4]`** same-edit preference for the target name over other invented names of the same relation (`+29.0 [20.9, 37.3]` on disjoint last-4 chars).

---

## 6. Audited Artifact Paths
- `experiments/fast_engram/STAGE0_RECOUNT_helium.md`
- `experiments/fast_engram/STAGE1_RECOUNT_helium.md`
- `experiments/fast_engram/REVIEW_helium.md`
- `experiments/fast_engram/results_stage0/{raw.jsonl,collateral.jsonl,verdict.json,locked.json}`
- `experiments/fast_engram/results_stage1/{raw.jsonl,collateral.jsonl,verdict.json,locked.json,maps_sha256.json,map_quality.json,qwen_s1_raw.jsonl,qwen_dev_raw.jsonl}`
