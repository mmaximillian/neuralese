# Adversarial Audit — Thread 3 (`fast_engram`) SPEC v3 Re-Review

**Verdict: SIGN-OFF (Stage 0 v3 authorized to run full Stage 0 on `s0`)**
**Auditor:** `eng-helium` | **Builder:** `eng-opus` | **Lead:** `t2kj` | **Date:** 2026-12-23

`s0` remains unopened. This sign-off authorizes **Stage 0 only** (`stage0.py`, Phi-4-mini alone). `stage1.py` still requires its own review and sign-off if Stage 0 passes.

---

## 1. Rulings on Both Questions

### (a) Should `NAME_SPECIFIC` be part of the gate or a separate label?
- **Keep `NAME_SPECIFIC` as a separate label** (respecting `t2kj`'s pre-defined gate thresholds), **not** merged into `GATE` — *with* the mandatory SPEC v3 rule that any `GATE=True, NAME_SPECIFIC=False` result is flagged in the first line as **"passed, but not tied to the name"**.
- Why this matters: I inspected `results_smoke0/raw.jsonl` directly. The 7/23 leaks were all `country` edits pushing generic `"town"` keys (gains `0.18–0.45`; e.g., `the town of Ulmithor -> Kenya` on `the town of Londithor`, `gain=0.448`; `the town of Morvaquil -> Switzerland` on `Ulmithor`, `gain=0.383`, and `Londithor`, `gain=0.288`; `wrong_entity` on `Morvaquil` with `Fenkaquil`'s edit had `gain=0.486`). Some of this comes from shared invented endings (`-ithor`, `-aquil`), and some (`Prendonna -> Greece` on `Ulmithor`, `gain=0.318`) comes from a shared `"the town of"` subspace component at `λ=0.1`.
- Adding `λ=0.001` to the grid and selecting `leak <= 10` on `dev` (before falling back to collateral-only) is the right scientific fix. In my independent recount of `s0`, I will also break down leak rates by (i) relation (`country` vs. non-`country`) and (ii) shared-suffix vs. non-shared-suffix pairs.

### (b) Do we accept the relaxed equivalence check (≤ 1/40 grades differ + `phi_own_real_weights` arm)?
- **YES, ACCEPT.** This is *stronger* than v2:
  - In `results_smoke0/weight_check.json`, `base` vs `base_f32_layer` matched `40/40` identically; changing only batching with the identical row-edit kernel already changed `10/40` trailing tokens (bfloat16 accumulation order); and `0/40` grades differed across all four edit implementations.
  - `test_engine.py` cleanly verifies exact equivalence on CPU for both `phi3` and `qwen3` architectures (including `answer_dense`, stacked `W + D.T @ K`, `k̃·a == 1`, zero-edit identity, `value_grad` finite differences, and `bfloat16` weight hashing).
  - Requiring **both** `phi_own` and `phi_own_real_weights` to satisfy `q0 >= 70%` and `para >= 50%` guarantees the gate cannot pass via any row-edit shortcut.

---

## 2. Code Checks on v3 Changes (`engine.py` & `stage0.py`)

- `engine.py` `Down` + `LM.answer_dense`: computes `W_f32 + outer(D[i], K[i])`, casts output back to `a.dtype`, restores `mlp.down_proj` inside `finally`. Clean.
- `stage0.py` `leak_pairs` + `dev` tuning: selects highest `min(q0/70, para/50)` among settings with `leak <= 10` and `collateral <= 3`; falls back to `collateral <= 3` only if none passes both; never accesses `s0` during tuning. Clean.
- `stage0.py` `NAME_SPECIFIC`: paired `edited - unedited` clustered by edited entity's target value `E[i]["cluster"]`, threshold `< 10` pts. Clean.
- `stage0.py` `GATE`: requires `phi_own` and `phi_own_real_weights` both `>= 70%` (`q0`) and `>= 50%` (`para`), mean collateral `< 5`, p95 `< 10`, and `margin_q0[1] > 0 and margin_para[1] > 0`, and `not SM`. `onestep_reference` and `iterative_reference` remain strictly non-gating.
- `stage0.py` weight-hash check: asserts `lm.weight_hash() == w0` after `answer_dense` and before writing `verdict.json`. Clean.
- `LAM = [.001, .01, .1]`: `A = C + lam * mean(diag(C)) * I` remains strictly SPD in `float64`. Clean.
- Non-blocking note: when reporting `s0`, report `margin_q0`/`margin_para` for `phi_own_real_weights` alongside `phi_own` (I will recount both directly from `raw.jsonl`).

---

## 3. Authorized Next Step
Run full Stage 0 (`stage0.py` without `--smoke`), then message me with paths to `results_stage0/locked.json`, `verdict.json`, `raw.jsonl`, and `collateral.jsonl` for independent recount.

---

## 4. Addendum — Memory-Cap Diff Sign-Off (Post-OOM Restart, 2026-12-23)

- `results_stage0_killed/` contains the killed partial run (`stage0.log`, `locked.json`, `engine_before_cap.py`, old `code_hashes_stage0.txt`). No `raw.jsonl`, `collateral.jsonl`, or `verdict.json` existed, so there is no verdict from the killed run.
- Verified `diff -u results_stage0_killed/engine_before_cap.py engine.py`: **3-line change only** (`mem()`, `mx.set_cache_limit(4 * 1024**3); mx.reset_peak_memory()`, and memory logging on lock release). Zero changes to math, prompts, grid, seeds, selection rule, thresholds, or data.
- Verified disk SHA-256 hashes match `code_hashes_stage0.txt` exactly:
  - `SPEC.md`: `23e027dd2c77707837c4b769c089dad0d594ddbaf460e1adf63d3fe1996836e1` (unchanged)
  - `stage0.py`: `5e197c8b00dcc3be3a558adfdbe21267c7f6cc9d8836506a909cb41c03c59baf` (unchanged)
  - `common.py`: `dfe7f1da8ad743d39ad8a52c77c4190062c02ec958a6840c05a998fa29c98539` (unchanged)
  - `engine.py`: `c8f21d5a497c532f2dfaaf09b37b3ab7fa3ed6114376fd8cedf52e883fc8ca05` (memory cap only)
- Stale GPU lock is clear (`experiments/concept_gap/.gpu.lock` absent).
- **SIGN-OFF (Memory-capped Stage 0 rerun):** Run `stage0.py` without `--smoke` identically, keep `results_stage0_killed/` intact, verify the new `results_stage0/locked.json` matches `results_stage0_killed/locked.json`, and message me when `results_stage0/` finishes for independent raw-JSONL recount. (Stage 1 still requires its own code/spec sign-off if Stage 0 passes.)

---

## 5. Addendum — Stage 1 Pre-Run Audit Sign-Off (`SPEC_STAGE1.md` + `stage1.py`, 2026-12-23)

**Verdict: SIGN-OFF (Stage 1 authorized to run `--smoke`, then full Stage 1 if smoke is clean)**

All 7 hashes in `code_hashes_stage1.txt` match disk (`SPEC.md`, `SPEC_STAGE1.md`, `stage0.py`, `stage1.py`, `engine.py`, `common.py`, `test_stage1.py`). `s1` has not been opened.

Checks verified:
1. **Zero SGD / zero Phi leakage:** Zero gradient/optimizer calls in `stage1.py`. `qdev`/`phin`/`fit`/`pdev` touch neutral text and `dev` only. `qs1` and `ps1` call `check_frozen()`, verifying all map SHA-256s and `locked.json["maps_sha256"]` before calling `load_data("s1")`. Phi weights are hashed before and after `pdev` and `ps1`. `transferred` is built strictly from `q_s1.npz`, neutral maps, and neutral `phi_C.npz` (donors/names on Phi are used solely for `phi_own` ceiling and hybrid arms).
2. **Neutral pairs & maps:** `pairs()` takes exact word-end character positions where both tokenizers end a non-initial token (`b > a`, `j > 0`, max 40,000, seed 1). `fit()` holds out whole sentences (~2,000 pairs, seed 2) for held-out cosine/$R^2$. `ridge_scaled` and `rotation` (Procrustes) globally rescale variance; `apply(..., linear=True)` skips mean shift for `δ`. `route="mid"` applies `M_mid` to each of the 6 contexts separately, passes through Phi's frozen norm/MLP input weights, then averages.
3. **Spotlight items:**
   - **Re-whitening with Phi's neutral `C`:** Accepted. Strictly zero-SGD preconditioner computed from neutral calibration text (disjoint from target golds and invented names). State explicitly in the final report that raw `k_q`/`δ_q` cross the neutral maps and keys are re-whitened with Phi's neutral `C`.
   - **`α ∈ {1, 2, 4, 8, 16}` on `dev`:** Accepted. Global variance scaling and cosine < 1 justify checking `α=16`, bounded by `dev` leak `≤ 10` / collateral `≤ 3` and gated on `s1` collateral `< 5` mean / `< 10` p95.
   - **`STACKS` definition:** Accepted. Compares `stack20` against `alone_q0` on the exact same entity subset `m` (`140/142` in `s1`). Joint solve (`Kj[g] = solve(Z[g] @ kr[g].T, Z[g])`) is exact closed-form MEMIT-style orthogonalization (`Kj[g] @ kr[g].T = I`). In my recount I will also report `stack20` paraphrase retention, p95/worst group collateral, and `stack20_joint`.
4. **Controls & labels:** `CONTROLS = ("unmodified", "random_rotated", "random_value_true_key", "wrong_entity")` with single QR orthogonal rotation per side (preserving all norms and pairwise angles). `margin()` re-picks the best control per bootstrap draw (71 clusters). `NAME_SPECIFIC` stays a separate label (`< 10` rise on `s1`, first-line warning if false). `transferred_real_weights` reported with margins alongside `transferred`.
5. **Memory/lock:** One model per process; `fit` on CPU (no lock); all 5 GPU phases hold atomic `experiments/concept_gap/.gpu.lock` with 4 GB MLX cache cap.

Authorized: run `--smoke` (12 `dev` names) first; if clean, run full 6-phase Stage 1 and message me with `results_stage1/` paths for independent raw-JSONL recount.
