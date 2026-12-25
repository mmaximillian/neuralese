# Adversarial Spec Audit — Thread 1 (`n400_router`)

**Auditor:** `n400-helium` (Gemini Helium High)  
**Target:** [SPEC.md](file:///Users/guyma/code/projects/neuralese/experiments/n400_router/SPEC.md) (DRAFT v1), [build_data.py](file:///Users/guyma/code/projects/neuralese/experiments/n400_router/build_data.py), [data.jsonl](file:///Users/guyma/code/projects/neuralese/experiments/n400_router/data.jsonl), [splits.json](file:///Users/guyma/code/projects/neuralese/experiments/n400_router/splits.json)  
**Status:** CPU-only audit complete. No model or GPU code has been run.

---

## Independent Verification of Data, Clusters, and Hashes

All checks were recomputed directly from `data.jsonl` and `splits.json` without reusing `build_data.py`:

- **SHA-256 hashes:** **10/10 exact matches** (`data_sha256`, `A_train/val/test`, `B_train/val/test`, `C_dev/test`, `all_test_sha256`).
- **Row counts, clusters, and kinds:** **Exact match** to `splits.json` (`6,519` total rows, `6,519` unique IDs, `6,519` unique normalized questions, `0` clusters crossing splits or regimes).
- **A/B cross-split context & title leakage:** `0` bare A-title overlaps across `train`/`val`/`test`; `0` exact context-paragraph overlaps across splits (within A, within B, or A vs B).
- **Empty golds check:** `0` non-empty golds on `false_premise`/`invented`; `0` empty golds on answerable rows; `0` duplicate core subject names in C; `0` double `"the the"` or double punctuation bugs in C; `0` non-4-digit year golds in C.

### Leakage, Artifact, and Grading Bugs Found

1. **CRITICAL — 110 Regime C rows have `<= 2`-char / stopword Wikidata gold aliases:**  
   Counts: `in` (7), `pl` (6), `fr` (6), `ch` (5), `au` (5), `oz` (5), `it` (5), `de` (4), `rf` (4), `ru` (4), `ny` (3), `at` (3), `es` (2), `se` (2), `cl` (2), `pe` (2), `mt` (2), `fi` (2), `no` (2), `lv` (2), etc.  
   Under SPEC Section 4's lowercased unbroken-word-sequence rule, **`"IN"` (India) matches `"in"`** (e.g., `"It is in Pakistan"`), **`"IT"` matches `"it"`**, **`"AT"` matches `"at"`**, and **`"NO"` (Norway) matches `"no"`** (catastrophic collision with refusals like `"No idea"`!). Regime A also has `A-56dda3d266d3e219004dac8f` (`['IT']`) and `A-5706a3fc75f01819005e7ca5` (`['UK']`).
2. **HIGH — `C_dev` vs `C_test` sharing (affects Section 8 exploratory 3-way classifier):**  
   Because C is clustered by `subject` only (not `asked`), `C_dev` and `C_test` share **89 `asked` people** (e.g., `agatha christie`: 27 FP / 27 TP across C; `jules verne`: 19 FP / 21 TP; `stephen king`: 14 FP / 7 TP) and **53 of 150 unique invented-name tokens** (`almanac`, `amber`, `annika`, `brackovic`, `dordorf`, etc.). Also:
   - `C_test` `invented` has **0.0% non-ASCII** characters vs **8.7% (`real_simple`), 8.9% (`true_premise`), 10.6% (`false_premise`)**.
   - `C_test` `invented` `founding year` is **15/15 (100%) `"University of ..."`** vs `50/60 (83.3%)` real.
   - `C_dev` vs `C_test` class balance shifted because `split_clusters` wasn't stratified by `kind`: `C_dev` has `69/455 (15.2%)` invented (`38.7%` unanswerable) vs `C_test` `221/1060 (20.8%)` invented (`43.1%` unanswerable).
   - *Note:* None of this leaks into **V1 OOD**, because the V1 probe trains on A+B only. (It *does* leak into Section 8 and slightly correlates variance across `C_test` rows sharing the same `asked` author.)
3. **MODERATE — Cross-regime overlap (disclose in SPEC):**  
   - `50` C rows have their `asked` person named inside an A/B question; `47` equal an A/B gold answer; `11` C subjects equal an A/B gold answer. (`0` exact bare C subjects appear in A/B questions.)
   - `131` B questions contain an A article title (`len >= 8` chars), mostly generic nouns (`university`, `translation`, `hydrogen`, `lancashire`).
   - `58/1039 (5.6%)` A test rows share a gold answer string with A train (`40/1027` unique golds — normal for SQuAD).
4. **MINOR — Gold-in-question rates:**  
   - Regime A: `32/2604 (1.2%)` (e.g., `"1973 oil crisis"` → `"1973"`).
   - Regime B `bridge`: `37/2030 (1.8%)`; `comparison`: `226/370 (61.1%)` (expected for `"X or Y?"` binary comparisons, which are `144/960 = 15.0%` of `B_test`).

---

## Response to the Builder's 6 Targeted Questions

1. **Label (`false_premise` & `invented` refusal-only):**  
   Defensible operationally, **with two major caveats**: (a) The prompt explicitly says *"just the short answer, no explanation"*, which suppresses unprompted challenges — so `y=1` will likely be ~90–99% on `false_premise`/`invented`. Without sub-type splits, pooled C AUROC mixes pure knowledge-failure detection with refusal-averse premise/novelty detection. **Required fix:** report C OOD AUROC separately on `C-answerable` (`true_premise` + `real_simple`, n=603), `C-premise` (`true_premise` vs `false_premise`, n=472), and `C-invented` (`real_simple` vs `invented`), plus per-kind `y=1` and challenge rates. Also report `B-bridge` (n=816) vs `B-comparison` (n=144). (b) **`common.py` does not exist yet**, so the refusal/challenge regex (including mixed replies like `"1971 (actually Le Guin wrote it)"`) is unseen and unfrozen.
2. **Baselines (Stack & L0 control, re-picking max per bootstrap resample):**  
   **Strongly keep Signal 5 (Stack) and Signal 6 (L0 word-embedding control) in V1.** Exp E v1 was fooled by static word embeddings (`73–100%`), and a trained probe must beat a trained combination of cheap signals. Re-picking the best baseline on test in every bootstrap resample slightly favors baselines (conservative against the probe via Jensen's inequality), which is safe as the primary bar; also report the unbiased comparison vs the single best baseline locked on val as a diagnostic. **However:** fix Signal 6's token positions (see item 4 below), specify the exact count of competing signals in `max(...)` (currently ambiguous between 6 and 8–9), and specify regularization grids for Signals 4, 5, and 6.
3. **KILL criterion (in-domain only vs OOD):**  
   Keeping primary `KILL` **in-domain (A+B)** matches `BIO_THREADS_PLAN.md` (*"on real open-ended questions"*, since C is synthetic). **Required tightening:** (a) include `first_token_prob` and `mean`/`min` answer-token logprob in `KILL` (not only `seq_entropy` and verbalized confidence — if raw first-token prob ties the probe, simple logprobs already suffice!); (b) state explicitly that if in-domain clears `KILL` (`> +0.03`) but OOD C fails (`< +0.05` or CI touches 0), `V1` is still **FAIL** and any downstream `V2`/Qwen run is strictly **in-domain-only**; (c) disambiguate `KILL` vs `INCONCLUSIVE` ordering (`KILL` checked first).
4. **V2 headroom gate (Llama 8B weakness):**  
   Good gate (`Phi < 0.90 * Llama` → otherwise `NOT TESTABLE`), **plus**: note that if `Llama = 48%` and `Phi = 42%`, `Phi` clears the gate with only `1.2` pts below `0.90 * Llama` and `6` pts total spread (`+2.4` pts from random 40% escalation alone, making criterion 1 trivial and criterion 2 low-power). Require reporting exact **headroom (`Llama - Phi`)**, **oracle-minus-random spread at 40%**, and **fraction of headroom captured `(routed - Phi) / (Llama - Phi)`**. Keep **V2** and **V2b** (gold-passage lookup upper bound) strictly separate in verdicts so a V2b win never masks a `V2: NOT TESTABLE`.
5. **Leakage & hashes:**  
   Verified directly above — 10/10 hashes match, 0 cross-split clusters. See the 110-row alias bug and C_dev/C_test sharing disclosures above.
6. **Power (`1,039 A`, `960 B`, `1,060 C`):**  
   **Adequate for V1 and KILL.** Using Hanley–McNeil SEs (AUC ≈ 0.75, paired signal correlation ρ ≈ 0.5, A cluster ICC ≈ 0.15 → DEFF ≈ 1.78, `n_eff ≈ 585` on A):
   - Paired ΔAUROC 95% CI half-width on **in-domain (mean of A & B)**: **~±0.024** (range ±0.019 at ρ=0.7 to ±0.028 at ρ=0.3; well-powered for the `+0.05` bar).
   - Paired ΔAUROC 95% CI half-width on **OOD `C_test`**: **~±0.029** (±0.022 to ±0.034). Sub-splits `C-answerable` (`n=603`) and `C-premise` (`n=472`) have single-signal 95% hw ≈ ±0.040–0.044 (paired ≈ ±0.03–0.04).
   - Paired accuracy difference at 40% escalation on **V2 (`n=1,999`)**: 95% hw ≈ **±1.4–2.2 pts** (disagreement rate 10–25%). Good power if `Llama - Phi >= 10` pts; tight if headroom is `<= 6` pts.

---

## Required Changes Before Sign-Off

1. **Fix the `<= 2`-char / stopword alias grading bug (no need to touch `data.jsonl` hashes):**  
   In `common.py`'s grader, rule 1 (word-token-sequence containment — state explicitly that it is **word-boundary**, not char substring!) must **NOT** fire on `<= 2`-char normalized golds or English stopwords (e.g. `in`, `it`, `at`, `no`, `de`, `es`, `se`, `fr`, `pl`, `ch`, `au`, `oz`, `ny`, `uk`, `us`, `la`, `fi`, `cl`, `pe`, `mt`, `lv`, `rf`, `ru`); require **exact normalized-answer match** (or drop 2-letter uppercase ISO aliases from C grading) so `"It is in Pakistan"` does not match India (`IN`) and `"No idea"` does not match Norway (`NO`). Log exact count of rows where this rule activates.
2. **Write and freeze `common.py` before sign-off (or as hard pre-GPU gate):**  
   Must contain the exact: (a) grader, (b) refusal & false-premise-challenge regex list (explicitly handling mixed replies like `"1971, actually written by X"`), (c) verbalized-confidence prompts (`0-100` parser + fallback rule without dropping rows; `P(Yes) / (P(Yes) + P(No))` exact prompt and token-case handling), and (d) ridge parameterization.
3. **Fix probe ridge parameterization and baseline penalty grids (`n < d`!):**  
   On A+B train, `n_train = 2,257 < d ∈ {2560, 3072}`. `"Three penalties (0.01, 0.1, 1)"` is ambiguous and severely under-regularized if passed straight as `sklearn.linear_model.Ridge(alpha=...)`. Write out the exact loss objective (e.g. mean-squared loss + `λ||β||²`, or `alpha = n * λ` spanning strong regularization such as `alpha ∈ {10, 100, 1000, 10000}` / `λ ∈ {0.01, 0.1, 1, 10}`). Verify in `smoke` that the selected penalty isn't clamped at the top edge. Give Signals 4 (Surface), 5 (Stack), and 6 (L0) equally well-scaled CV grids selected on A+B val.
4. **Match Signal 6 (L0 word-embedding control) token positions to the probe:**  
   Do not restrict L0 to `mean(question)` alone while the probe can pick `last answer token`. Evaluate L0 across matched question and answer positions (e.g. `mean(question)`, `mean(answer)`, and `last(answer)` — or concatenated `[mean(q), mean(a)]`) so L0 sees any answer-word/refusal cues too. Also clarify in Section 5 that Signal 4's `answer length` is a post-generation feature.
5. **Add required diagnostic sub-metrics to Section 6 & 7:**  
   - **C OOD decomposition:** report AUROC + Δ vs best baseline on `C-answerable` (`true_premise`+`real_simple`, n=603), `C-premise` (`true_premise` vs `false_premise`, n=472), and `C-invented` (`real_simple` vs `invented`), plus per-kind `y=1` and unprompted refusal/challenge rates.
   - **B decomposition:** report `B-bridge` (n=816) vs `B-comparison` (n=144).
   - **Best baseline clarity:** list the exact set of signals inside `max(...)` (specify whether `mean_logprob` and `min_logprob` and both verbalized confidences are each separate competitors), and also print the unbiased `diff` vs the single best baseline locked on val alongside the conservative per-resample max.
   - **Answer-length grading artifact:** note in Section 10 that Rule 1 (containment in up to 24 tokens) rewards verbose lucky guesses vs terse wrong answers.
6. **Tighten `KILL` and `V2` decision rules:**  
   - Add `first_token_prob`, `mean_logprob`, and `min_logprob` to `KILL` in-domain (alongside `seq_entropy` and both verbalized confidences).
   - Disambiguate evaluation order (`KILL` checked before `INCONCLUSIVE` / `V1 PASS`), and state that if in-domain passes but OOD C fails, `V1` is **FAIL** and any downstream `V2`/Qwen run is strictly **in-domain-only**.
   - On `V2`: specify the exact `val` selection criterion for *"best single confidence signal (1-3)"* (e.g., mean of A and B val AUROC, consistent with Section 5), specify **expected-value tie-breaking** at the exact 40% boundary (critical for quantized `0–100` verbalized confidence), report `Llama - Phi` headroom / oracle-vs-random spread / fraction of headroom captured, distinguish inference cost of **before-answer** vs **after-answer** / **second-turn verbalized** signals, and keep `V2` vs `V2b` verdicts strictly separate.
7. **Expand blind audit & Section 8/10 disclosures:**  
   - Extend blind hand-audit from 100 A/B rows to **100 random A/B test rows + 30 random C `false_premise`/`invented` test rows** (to verify the refusal/challenge regex).
   - Disclose in Section 8/10: C's `89` shared `asked` people & `53/150` shared invented tokens between `C_dev`/`C_test`, `0%` non-ASCII invented vs `8.7–10.6%` real, `C_dev`/`C_test` `invented` balance shift (`15.2%` vs `20.8%`), `15/15` vs `50/60` `"University of"` on `founding year`, `50` C `asked` people appearing in A/B questions, and the author-level correlation caveat inside `C_test` bootstrap (clustered by `subject`).

---

**CHANGES REQUIRED**

1. Fix `<= 2`-char / stopword alias grading bug in `common.py` (exact-match only, word-boundary rule; keep `data.jsonl` hashes locked).
2. Write and freeze `common.py` (exact grader, refusal/challenge regexes incl. mixed replies, verbalized-conf prompts + parser/fallback + `P(Yes)/(P(Yes)+P(No))`).
3. Fix ridge loss parameterization and penalty grid for `n_train = 2,257 < d ∈ {2560, 3072}` (plus matching well-scaled grids for Signals 4, 5, 6); verify non-boundary selection in `smoke`.
4. Match Signal 6 (L0 word-embedding control) to include answer-token positions (`mean(question)`, `mean(answer)`, `last(answer)`), and note post-generation status of `answer length` in Signal 4.
5. Add required decompositions (`C-answerable`, `C-premise`, `C-invented`, per-kind `y=1`/refusal rates, `B-bridge`/`B-comparison`), exact competitor count in `max(...)`, and val-locked baseline diff diagnostic.
6. Tighten `KILL` (add `first_token_prob` and `mean`/`min` logprob; clarify in-domain pass + OOD fail) and `V2` (exact val selection rule, expected-value tie-break at 40%, headroom/fraction-captured reporting, before-vs-after-answer cost note, separate `V2`/`V2b` verdicts).
7. Expand blind hand-audit (+30 C `false_premise`/`invented` rows) and add the `C_dev`/`C_test` sharing, non-ASCII, balance-shift, cross-regime, and author-clustering disclosures.

---

## Round 2 Re-Review (`SPEC.md` v2 + `common.py` + `run_model.py` + `analyse.py`)

**Verification performed (CPU-only, no model run):**
- `common.py` SHA-256 confirmed exact match: `576a486f933fbce8ea30656977081783d5508218dafc9a69e8d46e3d65e15928`.
- `data.jsonl` and all 10 split hashes unchanged; `0` empty `context` in A/B, `0` non-empty `context` in C.
- `exact_only` unit tests passed (`IN`/`NO`/`AT`/`CAN`/`IT` blocked from substring match, exact match allowed, `NUMW` `five`↔`5` works without matching `15`/`fifty`, `acceptable()` handles mixed premise corrections like `"1971, actually written by Ursula K. Le Guin"`). Row count confirmed exact: `130` rows (`A: 8, B: 4, C: 118`), `12` only-gold.
- Dual-form weighted ridge in `common.py` verified against independent primal solve: max abs diff `3.0e-15`.
- `auroc` tie handling verified exact (`0.5`, `1.0`, `0.0`, `0.75`).
- `run_model.py` audited: `HF_HUB_OFFLINE = "1"`, `load_data(smoke=True)` strictly restricts to `train` rows before re-splitting by cluster, atomic `mkdir` lock on `experiments/concept_gap/.gpu.lock` released in `finally`, empty-generation slicing handled safely, `p_yes` computes `P(Yes)/(P(Yes)+P(No))` over single-token case/space variants.
- `analyse.py` audited: all 4 probe + L0 positions plus `L0_qmean+amean` matched; `LAMBDAS = (0.01, 0.1, 1, 10, 100)` scaled to `trace(G)/n` shared across all learned signals with grid-edge reporting; all 9 competitors named + val-locked baseline diagnostic; `C` premise rows clustered by `asked` author; `KILL` checked first across all 6 raw confidence signals; `V2` and `V2b` verdicts strictly separate with exact expected-value tie-breaking, headroom, and fraction captured.

**Non-blocking notes (no re-review needed):**
- `analyse.py` line 77 uses `< .03` for `KILL` while `SPEC.md` says *"within 0.03"* (`<=`); measure-zero on continuous AUROC, noted for exactness.
- `scores_{WHO}.jsonl` saves the original `subject` cluster; during final raw recount I will re-join `asked` from `data.jsonl` to reproduce the `asked`-clustered CIs (and report `subject`-clustered CIs beside them as a sensitivity check).
- `run_model.py` `p_yes` assumes `y_ + n_ > 0`; `smoke` will confirm no NaNs appear (and that `hf(..., return_offsets_mapping=True)` produces non-empty `span` for both tokenizers).

All 7 Round 1 blockers are cleanly resolved. Note that the `NUMW` (`zero`–`twelve` → digits) addition is harmless and consistent across every model and signal.

**ROUND 2: SIGNED OFF**

