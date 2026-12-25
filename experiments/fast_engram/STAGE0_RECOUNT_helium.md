# Independent Raw-JSONL Recount — Thread 3 (`fast_engram`) Stage 0

**Audited Verdict: `GATE = TRUE` | `NAME_SPECIFIC = FALSE` ("passed, but not tied to the name") | `q0`: passed, not secure (CI crosses 70%)**
**Auditor:** `eng-helium` (standalone script, zero imports from Builder code) | **Date:** 2026-12-23
**Note:** Second pass over `s0` after the OOM kill (`results_stage0_killed/`); `locked.json` is byte-identical to the killed run (`9631d4fb4e53`), all 4 code hashes match `code_hashes_stage0.txt`, and all 3 split hashes (`s0`, `real_test`, `donors`) match `splits.json`.

---

## 1. Integrity & Regrade Checks
- `raw.jsonl` (`a00021898fb2`): 6,402 rows; **`0 / 6,402`** `hit` mismatches, **`0`** `hit_start` mismatches, **`0`** `hit_other` mismatches. All 9 primary arms cover exact `138 × 4 = 552` `s0` rows.
- `collateral.jsonl` (`1824c425d16c`): 17,100 rows (`13,800` single, `2,700` stack5, `600` stack20); **`0 / 13,800`** `hit_unedited` and **`0 / 13,800`** `hit_edited` mismatches.
- `verdict.json` (`8b1e498af01f`): `phi_weights_unchanged = true`, `weight_edit_mismatches = 0`.
- `hit=1 & hit_start=0`: only 7 rows total across `phi_own` + `phi_own_real_weights` (all `p1` outputs starting with `" in "`, e.g., `" in the Republic of Ireland"` — zero negation loopholes).
- `locked`: `replace`, `layer=8`, `lam=0.001`, `alpha=2` (`dev`: `q0=77.8%`, `para=66.7%`, `leak=9.4%`, `collateral=1.1%`).

---

## 2. Recounted Metrics (95% Cluster Bootstrap, 69 Value Clusters, 10k Draws, Independent Seed 42)

| Arm | `q0` (appears-in) | `para` (appears-in) | `start=True` (`q0`/`para`) | `p1 / p2 / p3` |
|---|---|---|---|---|
| `unmodified` | `1.4 [0.0, 4.3]` | `1.0 [0.0, 2.4]` | `1.4 / 1.0` | `0.7 / 1.4 / 0.7` |
| **`phi_own`** | **`74.6 [64.5, 84.1]`** | **`68.8 [59.7, 77.5]`** | `74.6 / 67.9` | `67.4 / 69.6 / 69.6` |
| **`phi_own_real_weights`** | **`74.6 [64.5, 84.1]`** | **`68.6 [59.4, 77.5]`** | `74.6 / 67.9` | `66.7 / 68.8 / 70.3` |
| `wrong_entity` | `0.7 [0.0, 2.2]` | `0.2 [0.0, 0.7]` | `0.7 / 0.2` | `0.7 / 0.0 / 0.0` |
| `random_value_true_key` | `2.9 [0.7, 5.8]` | `0.7 [0.0, 1.7]` | `2.9 / 0.7` | `0.0 / 0.7 / 1.4` |
| `true_key_wrong_value` | `0.0 [0.0, 0.0]` | `1.0 [0.0, 2.2]` | `0.0 / 0.7` | `0.0 / 0.7 / 2.2` |
| `onestep_reference` (non-gating) | `18.1 [11.6, 25.4]` | `14.5 [9.4, 20.0]` | `18.1 / 14.0` | `10.9 / 15.9 / 16.7` |
| `iterative_reference` (non-gating) | `98.6 [96.4, 100.0]` | `95.7 [92.8, 98.1]` | `98.6 / 93.7` | `92.0 / 96.4 / 98.6` |
| `english_explanation` | `96.4 [92.0, 99.3]` | `95.4 [93.0, 97.6]` | `96.4 / 92.0` | `86.2 / 100.0 / 100.0` |

- **Margins vs. best control (re-picked per draw):**
  - `phi_own`: `q0 +71.7 [61.6, 81.2]` | `para +67.9 [58.7, 76.3]` (`start=True`: `+71.7` / `+66.9`)
  - `phi_own_real_weights`: `q0 +71.7 [61.6, 81.2]` | `para +67.6 [58.5, 76.1]` (`start=True`: `+71.7` / `+66.9`)
  *(Minor ≤0.7 pt CI edge differences vs. `verdict.json` come solely from independent RNG seed 42 vs. seed 0.)*
- **Causal value swap (`true_key_wrong_value`):** outputs the **other** value **`57.1%`** (`start=True: 56.7%`) vs. `1.1%` unmodified.
- **Mean key gain (`phi_own`):** `q0=0.957, p1=0.920, p2=0.911, p3=0.918` (vs. `wrong_entity q0=0.174`).

---

## 3. Collateral Damage (138 edits × 100 real test facts, `start=True`)
- Unedited real-fact accuracy: **`90.0%`**.
- Mean net drop: **`0.29 [0.12, 0.47]`** pts (**PASS < 5**).
- `p95`: **`2.00`** pts (**PASS < 10**); `p90`: `1.00`; worst single edit: **`3.00`** pts (`s0-079`, `s0-037`, both `director`).
- Gross `True→False`: **`1.07%`**; gross `False→True`: `0.78%`.
- Breakdowns: other 10 relations **`0.92%`**, same 6 relations **`-0.59%`**, object-disjoint **`0.96%`**.
- `max_gain` on real facts: mean `0.028`, p95 `0.054`, max `0.301`.

---

## 4. Leak & Failure Diagnosis (`NAME_SPECIFIC = FALSE`)
- Overall (`414` pairs): edited **`15.9%`** vs. unedited **`1.7%`**, rise **`+14.3 [10.1, 18.6]`** (`start=True` rise `+13.8%`) → **FAILS `< 10`**.
- By relation: **`author` `29.2%`** (`+26.4%`, gain `0.200`), **`country` `23.9%`** (`+20.3%`, gain `0.212`), `citizenship` `12.1%` (`+12.1%`), `director` `5.6%`, `place of birth` `5.6%`, `birth year` `1.2%`.
- By shared ending:
  - Shared last 4 chars (`n=12`): **`58.3%`** edited vs. `8.3%` unedited (**`+50.0%`**, gain `0.413`).
  - Disjoint last 4 chars (`n=402`): **`14.7%`** edited vs. `1.5%` unedited (**`+13.2%`**, gain `0.178`) — **still >10% even with disjoint endings**, proving generic same-relation key overlap contributes independently of subword ending reuse.
- **Per-relation recall (`phi_own` `q0`/`para`):** `citizenship` `100.0 / 89.4`, `author` `91.7 / 88.9`, `country` `89.1 / 87.0`, `place of birth` `100.0 / 83.3` (`n=6`), `director` `66.7 / 47.2` (`n=12`), **`birth year` `14.3 / 11.9`** (all `12.5%` vs. `iterative_reference` **`89.3%`** — slot has capacity; the failure is the gradient-free `replace` vector `δ` for years).
- **Stacking:** `stack5`: `q0=64.4%`, `para=55.6%`, collateral `0.48%` (`start=True`: `64.4/54.1`). `stack20`: `q0=28.3%`, `para=21.7%`, collateral `4.00%` (`start=True`: `28.3/19.4`).

---

## 5. Stage 0 Gate Summary
| Condition | Result | Status |
|---|---|---|
| `q0 >= 70%` (both `phi_own` & `real_weights`) | `74.6%` `[64.5, 84.1]` | **PASS (not secure; CI crosses 70%)** |
| `para >= 50%` (both `phi_own` & `real_weights`) | `68.8%` / `68.6%` `[59.4, 77.5]` | **PASS** |
| Collateral mean `< 5` pts | `0.29 [0.12, 0.47]` | **PASS** |
| Collateral `p95 < 10` pts | `2.00` | **PASS** |
| Margins vs. best control CI `> 0` | `+71.7 [61.6, 81.2]` / `+67.9 [58.7, 76.3]` | **PASS** |
| **`NAME_SPECIFIC` (separate label, rise `< 10`)** | **`+14.3 [10.1, 18.6]`** | **FAIL ("not tied to the name")** |

**What we cannot claim from Stage 0:** edits are not yet cleanly name-specific (`author` 29.2% / `country` 23.9% leak even on disjoint endings), `birth year` mostly fails (`12.5%`), `stack20` collapses (`28.3% / 21.7%`), `q0` CI crosses 70%, and Phi-4 still trails `english_explanation` (`96.4% / 95.4%`) and `iterative_reference` (`98.6% / 95.7%`).

**Stage 1 status:** Authorized to **draft** `stage1.py` only — do **not** run Stage 1 until `eng-helium` audits and signs off on `stage1.py`.
