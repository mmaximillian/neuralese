# Thread 2 Final Report — Semedo Communication Subspaces & Continuous Side-Channels

**Status:** COMPLETE & INDEPENDENTLY AUDITED (`sub-opus`, `AUDIT_FINAL.md`, 2026-12-24 17:00 ET). Zero more runs needed; GPU lock free; zero edits to frozen scripts (`common.py`, `run_2a_names.py`, `run_2a_binding.py`, `merge_2a_binding.py`).

## Audited Verdicts (Recounted Independently from Raw JSONLs; 97.5% Clustered CIs)

| Test | Role | Verdict | Key Result |
| :--- | :--- | :--- | :--- |
| **2A-i names `L0 → L0`** | primary | **FAIL** | `best_full` `0.423 [0.388, 0.458]` (`ridge_scaled_lam0.01`), `best_low` `0.315 [0.283, 0.347]` (`rrr_scaled_lam0.1_r512`), `low − full` **`−0.108 [−0.134, −0.083]`** (`full − legacy +0.023 [+0.006, +0.041]`) |
| **2A-ii binding `L13 → L10`, `unseen_values`** | primary | **CORPUS_RESCUE_ONLY** | `single_full` `0.279 [0.217, 0.346]` vs `two_full` `0.529 [0.454, 0.600]` (`ridge_lam0.01`), `two_low` `0.521 [0.450, 0.592]` (`rrr_lam0.01_r512`), `low − full` **`−0.008 [−0.037, +0.017]`**; `two_full − single_full +0.250 [+0.179, +0.325]`; `words 0.817`, `years 0.242` |
| **2A-i names `L7 → L6`** | secondary | FAIL | `best_full` `0.334 [0.302, 0.367]` (`ridge_lam0.1`), `best_low` `0.309 [0.277, 0.341]` (`rrr_scaled_lam0.1_r512`), `low − full` `−0.026 [−0.040, −0.012]` |
| **2A-i names `L13 → L10`, 1 state** | secondary | FAIL | `best_full` `0.468 [0.434, 0.502]` (`rotation`), `best_low` `0.456 [0.423, 0.490]` (`rot_r512`), `low − full` `−0.012 [−0.033, +0.008]` (`full − legacy +0.057 [+0.034, +0.080]`, `phi_own 0.539`) |
| **2A-ii binding `L13 → L10`, `all_values`** | secondary | CORPUS_RESCUE_ONLY | `single_full` `0.296 [0.229, 0.362]`, `single_low` `0.292 [0.225, 0.358]`, `two_full` `0.575 [0.504, 0.646]`, `two_low` `0.575 [0.504, 0.646]`, `low − full` `0.000 [−0.029, +0.029]`; `two_full − single_full +0.279 [+0.208, +0.354]` (`words 0.800`, `years 0.350`) |
| **2B Stage 0, `k=1` and `k=4`** | primary | **UNINFORMATIVE** | Headroom gate failed (`full_text_probs` val KL `0.3514` > `t1_top2_pair` `0.2902` and `t4_top2_tier` `0.2857`); no cross-model run |

Ceilings & references (`n=240` brand-new invented-name pairs, shared across `unseen_values` and `all_values`):
- `english`: `0.988 [0.971, 1.000]` | `phi_own_L6`: `0.963 [0.933, 0.988]` | `phi_own_L10`: `0.912 [0.871, 0.950]`
- `L7→L6` single-fact (`rs 0.1`): `0.696 [0.629, 0.762]` | `L7→L6` two-fact (`rs 0.1`): `0.733` (`years 0.625`, `words 0.842`) | `L0→L0` two-fact (`rs 0.1`): `0.454` (`years 0.008`, `words 0.900`)

Spelling diagnostic (`2A-i`, `E1` prefix-stripped gate on val: `0.976` stripped / `0.803` raw):
- `L0→L0`: `english` echo `0.976` (val), test stripped echo `best_full 0.851` vs `hit 0.423` (`best_low 0.776`).
- `L7→L6`: test stripped echo `phi_own 0.627`, `full 0.496`, `low 0.457`.
- `L13→L10` 1-state: `phi_own` echo `0.057` (not usable as a transfer measure).

## What Can Be Claimed
- At `L13→L10`, fitting the linear map on two-fact text raised binding from `0.279` to `0.529` on unseen values, without any gain from low rank.
- In every test, the selected low-rank map gave no gain; the CIs exclude the pre-set `+0.05`.

## What Cannot Be Claimed (from `AUDIT_FINAL.md`, verbatim)
1. "A low-dimensional communication subspace was found." Every low-rank winner is `r=512`, the largest rank tried. Ranks above 512 were not tested.
2. "Low rank equals full rank." There was no equivalence test. At `L0->L0` and `L7->L6` it is worse.
3. "Two-fact training solves binding." It is far below the `0.912` ceiling, mostly words (`0.817`) not years (`0.242`), and on the primary test the CI includes the `0.50` bar.
4. "Two-fact training is needed for binding." `L7->L6` fitted on single facts scores `0.696 [0.629, 0.762]`.
5. "Subspaces do not exist or do not matter." These are closed-form linear maps for one model pair (`Qwen3-4B -> Phi-4-mini`).
6. Anything about mid layers from `L0->L0`, which is close to a token dictionary.
7. "Continuous payloads fail" or "win" from 2B. `UNINFORMATIVE` is neither.

## Protocol Deviations & Operational Notes
- **2B accidental full run:** `build_data.py` originally ran top-level `sys.argv = ["x"]` on import, wiping `--smoke` in `run_2b_stage0.py`; 2B ran full without clearance (`33m12.5s` lock hold, over the 30-min cap; `val` and `test` spent; fixed immediately after).
- **Echo gate amendment (`E1`):** switched to prefix-stripped scoring after seeing smoke val (`0.976` stripped, `0.803` raw).
- **Binding ceilings:** ran on the pre-E5 version of `run_2a_binding.py` (no `mode`/`smoke` columns; identified by folder and 240 `test_bind` items).
- **Three `E6` 18 GB RSS overshoots** (limit checked between steps, not a hard wall; NOT raised; `summary.json` peaks reflect only the final resumed process):
  - `names/L0_to_L0`: **`18.45 GB`** (`18.453 GB`) after saving verified `76,040`-pair cache; resumed cleanly at `~13.3 GB`.
  - `binding/all_values_single_fact`: **`19.48 GB`** (`19.482 GB`) after saving verified `93,653`-pair cache; resumed cleanly at `~13.4 GB`.
  - `binding/all_values_two_fact`: **`19.38 GB`** (`19.384 GB`) after saving verified `93,653`-pair cache; resumed cleanly at `~13.3 GB`.

## Key Files
- Spec & hashes: `experiments/comm_subspace/SPEC.md`
- Audits: `experiments/comm_subspace/AUDIT_FINAL.md`, `AUDIT_r4.md` (2B), `AUDIT_r8.md` (binding), `AUDIT_r9.md` & `AUDIT_r10.md` (names)
- Raw JSONLs: `results_2b_stage0/raw.jsonl`, `results_2a_names/{L0_to_L0,L7_to_L6,L13_to_L10_1state}/raw.jsonl`, `results_2a_binding/{unseen_values_ceilings,unseen_values_single_fact,unseen_values_two_fact,unseen_values_refs,all_values_single_fact,all_values_two_fact}/raw.jsonl`
- Merged summaries: `results_2a_binding/merged_{unseen_values,all_values}.json`
