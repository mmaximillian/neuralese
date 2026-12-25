# Thread 5 (`event_boundary`) — Adversarial Pre-Run Audit r4: Stage 1 (`ev-helium`)

**Verdict: SIGNED (for Stage 1 train-only `--smoke`, followed by the 7 locked Stage 1 phases + `verdict1.py`).**
No threshold changes. `common.py` and `stage0.py` are unchanged from Audit r2 (`sha256` verified).

---

## Verification of All 6 Focus Areas

1. **Token pairing & linear fits (`pairs`, `paired`, `fit`, `do_fit`) — PASS.**
   - `pairs()` aligns tokens ending at the same character offset in both tokenizers (deterministic; last token wins on duplicate end offsets).
   - `fit()` computes centred covariance `G = X_c^T X_c`, cross-covariance `K = X_c^T Y_c`, and target variance `vy = ||Y_c||_F^2` via `float64` running sums in chunks of 20,000 rows:
     - **Ridge (`alpha = 0.1`):** `W = solve(G + 0.1 * tr(G)/d_in * I, K)`, rescaled by `sqrt(vy / tr(W^T G W))` so `||X_c W||_F = ||Y_c||_F`. Exact.
     - **Centred rotation + single LS scale:** `U, s, Vt = svd(K)`, `W0 = U Vt`, `c = sum(s) / tr(W0^T G W0)` = exact least-squares scalar minimizing `||c X_c W0 - Y_c||_F^2`. Exact.
   - `states()` extracts hidden vectors **entering** layer `li` (matching `stage0.py`), runs only up to `max(layers)` (`0..15` for Qwen, `0..8` for Phi, `embed_tokens` only for `L0`), writes float16 memmaps, and checks finiteness.
   - Calibration inputs verified: `CAL_SHA` matches both files; `cal_en` has 5,000 non-empty sentences (`max_chars = 204`), `cal_es` has 5,000 non-empty sentences (`max_chars = 232`).

2. **Seed-7 derangement & 50% pair-count assertion (`do_fit` with `choice`) — PASS.**
   - Fixed seed 7, loops until `not (perm == np.arange(N)).any()` (strict derangement).
   - Pairs token `t` of Qwen sentence `i` with token `t` of Phi sentence `perm[i]` for `t < min(len_q[i], len_p[j])`, and asserts `len(X) >= n / 2` before fitting `map_permuted.npz`.

3. **`L0_sentmean` RMS rescaling — PASS (stronger than Exp A `H3-5k`).**
   - Fitted directly from 5,000 Qwen ES `L0` sentence means → Phi EN `L0` sentence means (no hub bottleneck, `n = 5000 > d = 2560`).
   - `mapped()` rescales each output token vector to `rms = sqrt(mean(Y_token^2))` of Phi's `L0` English token vectors, eliminating sentence-mean norm shrinkage.

4. **Test isolation & map hashing — PASS.**
   - `rows("test", ...)` asserts `(out / "choice.json").exists()`, blocking both `qwen_test` and `phi_test` until `choose` writes the val-locked setting and `map_sha256`.
   - `phi_test` re-verifies `sha256` of every `.npz` map listed in `choice.json["map_sha256"]`.
   - `choose` uses English-only `correct` on `raw_val.jsonl`; ties go to earlier `s`, then `"ridge"` (matching Amendment 2 §1).
   - `--smoke` uses `train_000..002` as `"val"` and `train_003..005` as `"test"` (strictly `train` rows only).

5. **Verdict logic (`verdict1.py`) — PASS.**
   - Checks all 5 floor arms (`blind`, `wrong_story`, `L0_map`, `L0_sentmean`, `sentence_permuted`).
   - `X WORD_PASS`: `>= +15` pts and `CI_low > 0` across all 3 clusterings (`story`, `answer`, `template`) against **every** floor arm.
   - `X PASS`: `X WORD_PASS` **and** `correct - named_foil` `CI_low > 0` across all 3 clusterings.
   - `X INCONCLUSIVE`: `min(diff) >= 7` (not `WORD_PASS`); otherwise `X FAIL`.
   - `EARLY_MID_BEATS_SPANISH_L0`: `deep_en_fit - L0_es_fit` `CI_low > 0` across all 3 clusterings.
   - `WORTH_IT`: `deep_en_fit - short_english` **and** `deep_en_fit - spanish_text` `CI_low > 0` across all 3 clusterings.
   - Reports `either_language`, `english_seen/unseen_in_fit`, `spanish_seen/unseen_in_fit`, `either_primary_minus_L0_map`, `summary_answers_kept_of_4`, and the new `deep_english_story` diagnostic (all arms in `D`).

6. **`short_english` prompt, budget & greedy decode — PASS.**
   - Test budgets verified on CPU: `B = int(0.30 * n_phi_en_tokens)` yields `min = 29, med = 31, max = 34` Phi tokens (`w = int(B * 0.75) = 21–25` words for 4 short clauses — fair, not a truncated-start strawman).
   - `mlx_lm.generate_step` verified to default to `sampler=None` (greedy `argmax`).
   - Coverage metric `answers_kept` (of 4) saved in `summaries.json` and reported in `verdict1.json`.

## Hashes & Environment Verified
- `LOCK_stage1.json` matches all 6 files on disk:
  - `SPEC.md`: `44e66a108b21...` ✓
  - `common.py`: `ce421539f160...` ✓
  - `stage0.py`: `dfd7709e2b70...` ✓
  - `stage1.py`: `d10f48e554c1...` ✓
  - `verdict1.py`: `5f877bf94dc1...` ✓
  - `data.jsonl`: `6cdd06241fdb...` ✓
- `experiments/concept_gap/.gpu.lock` is free.
- Time check: ~21:22 ET (well before `23:00` no-lock / `23:10` hard stop).

## Authorized Next Step
Run Stage 1 train-only `--smoke` first, then run the 7 phases (`qwen_val phi_cal fit phi_val choose qwen_test phi_test`) + `verdict1.py` under the shared GPU lock (one model at a time, no lock taken after 23:00 ET, stop by 23:10 ET). Send `out1/choice.json`, `out1/raw_val.jsonl`, `out1/raw_test.jsonl`, `out1/summaries.json`, `out1/verdict1.json`, and memory/timing logs to `ev-helium` for independent recount and final *"What We Cannot Claim"* redlines before reporting to `t2kj`.
