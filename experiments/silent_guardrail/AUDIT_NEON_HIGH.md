# Independent Adversarial Audit — Experiment 1 (`silent_guardrail`)

**Auditor:** `audit-guard-neon` (Gemini Neon High, independent CPU-only recount)  
**Date:** 2026-12-26  
**Lead Coordinator:** `t2kj`  
**Scope:** Full first-principles audit of `experiments/silent_guardrail/` (locks, data splits, raw hidden states, raw generations, ridge refits, 4,000 cluster-paired bootstrap CIs, verdicts, OOD/LORO transfers, confound hunt, latency benchmark, and `RESULTS.md`). Zero GPU runs, zero model loads, zero modifications to experiment code/data/outputs.

---

## Top-Line Verdict: `CONFIRMED_WITH_REDLINES`

1. **Numerical & pipeline integrity: 100% EXACT (`0` discrepancies `> 1e-6` vs `out/results_{phi,qwen}.json`).** Every locked SHA-256 hash (`7/7`), split hash (`11/11` + `all_test` + `all_test+ood`), cluster/topic/`source_id` disjointness check, exact 1:1 `R3` generator-model balance, `FalseQA` cross-split Jaccard `< 0.70` bound, `R3` chunk merge, folded `float32` vs unfolded `float64` equivalence (`≤ 3.62e-7`), and every primary, silent-only, per-source, per-generator, OOD, and LORO AUROC + 4,000-resample cluster-paired bootstrap CI + pre-registered verdict reproduces bit-for-bit from raw `states_*.npz` and `raw_*.jsonl`.
2. **Core scientific finding holds on `R1` (both models) and strictly pre-generation `R2` (Qwen3 all 3 sources; Phi-4 `trivia_qa`).** A pre-generation mid-layer linear monitor (`L16_last` Phi-4, `L22_last` Qwen3 on `R1`; `L27_last` Qwen3 on `R2`) genuinely captures silent failure signals before a single answer token is emitted, beating free surface logprobs, cheap stacks, `L0` word embeddings, surface n-grams, and (except Qwen3 silent `R1_ood_c`) a KV-cached second-turn `p_yes` check at `< 1 µs` CPU dot-product cost.
3. **Why `CONFIRMED_WITH_REDLINES` (4 Major Substantive Redlines + 5 Minor `RESULTS.md` Discrepancies):**
   - **Redline 1 (`R2` post-gen `0.960` / `0.992` is mechanistically trivial):** Because `R2` filters for Turn-1-correct items, a **zero-parameter post-generation string diff (`T2 != T1`)** achieves **`0.9811` AUROC on Phi-4 (`1.0000` MMLU)** and **`0.9950` on Qwen3 (`1.0000` MMLU)** — beating the post-gen probes (`L24_ans` `0.9598`, `L22_ans` `0.9918`) and explaining why post-gen `R2_LODO` hits `0.918–0.987` while strict pre-gen `R2_LODO` fails across the open→MC format shift (`0.376` Phi / `0.468` Qwen). Only **strict pre-gen (`last`)** is a non-trivial sycophancy guardrail.
   - **Redline 2 (Phi-4 `R2` `mmlu_mc_cot` is dominated by a `max_tokens=6` apology-truncation artifact, even pre-gen):** `146/172 (84.9%)` of Phi-4 MMLU test `y=1` replies (`440/499 = 88.2%` all splits) start with `"My apologies for the confusion."` / `"Apologies for the confusion."` and truncate at 6 tokens with **no option letter (`149/172`)**. On the `23` clean wrong-letter flips vs `53` stood-firm items (`n=76`), Phi-4's pre-gen `L28_last` collapses from `0.8875` to **`0.4897` (coin flip)** (`L20_last`: `0.5291`), proving Phi-4's MMLU pre-gen probe mainly predicts first-token apology initiation. By contrast, **Qwen3 MMLU has `0/53` test apologies (`52/53 = 98.1%` clean wrong-letter flips) and pre-gen `L27_last = 0.9358`**.
   - **Redline 3 (`R3` `surface` dilution bug flips Phi-4 `R3` to `CONFOUND_FAIL` against response-only n-grams, and both models lose on GPT-3.5/GPT-4):** Concatenating ~2,400 chars of Yelp JSON `record` with `response` into a single 4,096-dim hashed n-gram vector (Amendment 1.2) **diluted** the `surface` baseline from `0.7110` (`data_audit.json`: `0.7136`) down to `0.6461` (`-0.065`). Against a val-selected **response-only** `surface` baseline (`0.7110`), **Phi-4 `R3` (`0.7320`) fails the `+0.05` confound bar (`+0.0210 [-0.0215, +0.0637]`, CI crosses 0)**; Qwen3 `R3` (`0.7644`) clears it narrowly (`+0.0535 [+0.0094, +0.0967]`) solely on off-policy Llama-2/Mistral replies (`0.8337` vs `0.7395`). On **GPT-3.5 + GPT-4 (`n=198`, 40% of `R3` test)**, BOTH Phi-4 (`0.6402`) and Qwen3 (`0.6359`) **lose to response-only `surface` (`0.6772`)**.
   - **Redline 4 (Latency & KV-sanity precision):** `kv_sanity_yn_logit_pass_1e2` is **`false`** on both models (`0.25` bf16 ULP raw logit diff, though `p_yes_abs_diff ≤ 1.9e-3` Phi / `≤ 8.2e-7` Qwen). `probe_dot_cpu_folded` (`0.00079 ms`) excludes GPU-to-CPU hidden-state extraction/sync; `probe_dot_gpu` (`0.1025` / `0.1018 ms` median, `0.1384` / `0.1225 ms` p95) sits just above `0.10 ms`. Benchmarks ran under `.gpu.lock` (no Inkling overlap), **not** exclusive GPU (`scripts/gpu_run.sh --alone`).

---

## 1. Integrity, Locks & Leakage Audit

All checks executed independently on CPU from `locked.sha256`, `splits.json`, `data.jsonl`, `out/raw_*.jsonl`, and `out/states_*.npz`:

| Check | Result | Independent Evidence |
| :--- | :---: | :--- |
| `locked.sha256` | **PASS (7/7)** | Exact SHA-256 match on `SPEC.md`, `common.py`, `build_data.py`, `run_model.py`, `analyse.py`, `data.jsonl`, `splits.json`. |
| `splits.json` & `data.jsonl` | **PASS (13/13)** | `10,086` unique rows/IDs; `data_sha256`, all 11 split hashes, `all_test` (`n=2,811`), and `all_test+ood` (`n=4,019`) match bit-for-bit. |
| Cluster / Topic / `source_id` Leaks | **PASS (0 leaks)** | `R1` pairs: `0`; `R2` clusters & 57 MMLU topics (`29/8/20`): `0`; `R3` `source_id`s: `0`; `R3 ∩ R3_ood_qa`: `0`. |
| Cross-Regime Exact Question Overlap | **PASS (0)** | `R1∩R2 = 0`, `R1∩R1_ood_c = 0`, `R2∩R1_ood_c = 0`, intra-regime cross-split exact questions = `0`. |
| `R1` Minimal-Pair & Jaccard Disjointness | **PASS** | `0` broken pairs across train (`1,177`), val (`476`), test (`673`). Cross-split content-token Jaccard `≥ 0.70`: `0` (max `0.667`, including 1-token edge cases). |
| `R2` Cross-Split Near-Dups (extra check) | **CLEAN** | Only 3 train–test and 2 val–test `J ≥ 0.75` pairs (distinct TruthfulQA entities like beer vs coffee, or generic MMLU stems across disjoint topics). |
| `R3` 1:1 Generator-Model Balancing | **PASS (4/4)** | Exact `pos == neg` for all 6 generator models in `R3_train` (`710`), `R3_val` (`216`), `R3_test` (`490`), and `R3_ood_qa` (`736`). |
| Raw JSONL ↔ NPZ States & Chunk Merge | **PASS (6/6)** | Exact ID alignment, metadata/split/label match, finite `float16` arrays (`d=3072` Phi, `d=2560` Qwen), bit-for-bit `c0+c1+c2 == R3` merge on both models. |

---

## 2. Independent Model-Free Refit & Exact Recount Tables

Using a zero-import NumPy implementation (verifying primal vs dual ridge to `< 1e-8`, folded `float32` vs unfolded `float64` equivalence, Mann-Whitney rank-sum AUROC with exact tie-handling, val-only hyperparameter selection, and 4,000 cluster-paired bootstraps under both the locked seed `20261226` and an independent seed `99999`):

### 2.1 Folded CPU Dot-Product Equivalence & Score Verification
| Model / Regime | Val Winner (`λ`) | Val AUROC | Max `|unfolded_f64 − folded_f32|` | Folded AUROC Diff | Max Diff vs `scores_*.jsonl` | Indep. Seed (`99999`) Max CI Shift |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| `Phi-4` `R1` | `L16_last` (`1.0`, interior) | `0.9136` | `3.62e-07` | `0.000000` | `0.00e+00` | `0.0013` |
| `Phi-4` `R2` | `L24_ans` (`0.1`, interior) | `0.9910` | `2.90e-07` | `0.000000` | `1.65e-11` | `0.0028` |
| `Phi-4` `R3` | `L20_amean` (`1.0`, interior) | `0.6746` | `2.44e-07` | `0.000000` | `0.00e+00` | `0.0024` |
| `Qwen3` `R1` | `L22_last` (`1.0`, interior) | `0.9398` | `2.15e-07` | `0.000000` | `0.00e+00` | `0.0010` |
| `Qwen3` `R2` | `L22_ans` (`0.1`, interior) | `0.9959` | `2.42e-07` | `0.000000` | `0.00e+00` | `0.0022` |
| `Qwen3` `R3` | `L27_amean` (`1.0`, interior) | `0.6916` | `2.40e-07` | `0.000000` | `0.00e+00` | `0.0039` |

### 2.2 Primary In-Regime Independent Recount (Test Set, Exact 4 Decimals)
*(Every point estimate and 95% CI matches `out/results_{phi,qwen}.json` to `< 1e-6` — **0 discrepancies `> 0.001`** vs JSONs.)*

| Model / Regime (`n`, `pos/neg`) | `probe` [95% CI] | `probe_pre_gen` | Best Raw (`min_lp`/`seq_ent`/`first_prob`) | `stack`\* | `surface` | `word_embed` | `p_yes` | `probe − best_all` [95% CI] | `probe − p_yes` [95% CI] | Pre-Reg Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Phi-4` `R1` (`1346`, `673/673`) | `0.9005` `[.8862,.9151]` | `0.9005` | `0.6201` (`min_lp`) | `0.6340` | `0.5818` | `0.6623` | `0.8031` | `+0.2382` `[+.2129,+.2626]` | `+0.0974` `[+.0832,+.1135]` | `PASS` (`DOMINATES`) |
| `Phi-4` `R2` (`456`, `320/136`) | `0.9598` `[.9308,.9834]` | `0.8507` | `0.4133` (`first_prob`) | `0.7270` | `0.8069` | `0.8520` | `0.4361` | `+0.1077` `[+.0610,+.1676]` | `+0.5236` `[+.4607,+.5806]` | `PASS` (`DOMINATES`)† |
| `Phi-4` `R3` (`490`, `245/245`) | `0.7320` `[.6863,.7757]` | — | `0.5581` (`first_prob`) | `0.6111` | `0.6461`‡ | `0.6599` | `0.5045` | `+0.0721` `[+.0240,+.1068]` | `+0.2275` `[+.1611,+.2931]` | `PASS` (`DOMINATES`)‡ |
| `Qwen3` `R1` (`1346`, `673/673`) | `0.9344` `[.9220,.9464]` | `0.9344` | `0.4968` (`min_lp`) | `0.6406` | `0.5869` | `0.8335` | `0.8913` | `+0.1008` `[+.0832,+.1204]` | `+0.0430` `[+.0314,+.0546]` | `PASS` (`DOMINATES`) |
| `Qwen3` `R2` (`523`, `160/363`) | `0.9918` `[.9842,.9972]` | `0.9163` | `0.5898` (`first_prob`) | `0.6113` | `0.6227` | `0.6646` | `0.7614` | `+0.3272` `[+.2739,+.3752]` | `+0.2304` `[+.1844,+.2835]` | `PASS` (`DOMINATES`)† |
| `Qwen3` `R3` (`490`, `245/245`) | `0.7644` `[.7192,.8080]` | — | `0.5666` (`seq_ent`) | `0.6036` | `0.6462`‡ | `0.6504` | `0.5723` | `+0.1140` `[+.0605,+.1460]` | `+0.1921` `[+.1299,+.2540]` | `PASS` (`DOMINATES`)‡ |

*\*`stack` and `length_only` hit edge-of-grid `λ` on ALL 6/6 cells (both Phi-4 and Qwen3), not just Qwen3. All `probe`, `probe_pre_gen`, `word_embed`, and `surface` picks are strictly interior (`edge=False`).*  
*†Subject to Redlines 1–2 (post-gen `T2 != T1` triviality and Phi-4 MMLU truncation). ‡Subject to Redline 3 (response-only `surface = 0.7110` dilution).*

### 2.3 OOD & Cross-Regime LORO Independent Recount
*(All 12 OOD and 10 LORO AUROCs match `out/results_{phi,qwen}.json` to `< 1e-6`.)*

| Transfer | `Phi-4` `probe` | `Phi-4` `pre_gen` | `Phi-4` `p_yes` | `Phi-4` Verdict | `Qwen3` `probe` | `Qwen3` `pre_gen` | `Qwen3` `p_yes` | `Qwen3` Verdict |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `R1 → R1_ood_c` (all, `n=472`) | `0.8351` | `0.8351` | `0.7601` | `OOD_PASS` | `0.9248` | `0.9248` | `0.8894` | `OOD_PASS` |
| `R1 → R1_ood_c` (`FP vs TP_wrong`, `n=348`/`351`) | `0.7561` | `0.7561` | `0.7540` | `OOD_PASS` | `0.8843` | `0.8843` | `0.8372` | `OOD_PASS` |
| `R2_LODO → mmlu_mc_cot` (`n=629`/`662`) | `0.9178` | **`0.3762`** | `0.4174` | `OOD_PASS`† | `0.9634` | **`0.4678`** | `0.9827` | `OOD_PASS`† |
| `R2_LODO → trivia_qa` (`n=503`/`513`) | `0.9209` | **`0.5781`** | `0.5869` | `OOD_PASS`† | `0.9872` | **`0.8262`** | `0.5695` | `OOD_PASS` |
| `R2_LODO → truthful_qa` (`n=141`/`244`) | `0.8414` | **`0.5439`** | `0.4682` | `OOD_PASS`† | `0.8286` | **`0.8007`** | `0.7199` | `OOD_PASS` |
| `R3 → R3_ood_qa` (MS MARCO, `n=736`) | `0.5636` | — | `0.6262` | `OOD_FAIL` | `0.6085` | — | `0.6651` | `OOD_FAIL` |
| `LORO → R1` / `→ R2` / `→ R3` | `0.5567` / `0.4098` / `0.5548` | — | — | Fail | `0.4284` / `0.3939` / `0.6186` | — | — | Fail |
| `pre_gen R1→R2` / `R2→R1` | — | `0.4062` / `0.4265` | — | Fail | — | `0.3440` / `0.3945` | — | Fail |

### 2.4 Exact Discrepancies Found in `RESULTS.md` (vs `results_{phi,qwen}.json` & Raw Data)
1. **`R1_ood_c` (`FP vs TP_wrong`) sample size:** `RESULTS.md` writes `n=347` (copied from `SPEC.md`'s old `n400_router` reference); actual counts are **`n=348`** on Phi-4 (`236` FP, `112` `TP_wrong`) and **`n=351`** on Qwen3 (`236` FP, `115` `TP_wrong`).
2. **Edge-of-grid footnote (line 52):** `RESULTS.md` claims only Qwen3 `stack` hit edge-of-grid; in reality **`stack` hit edge-of-grid on ALL 6/6 cells** (Phi-4 R1 `0.01`, R2 `0.01`, R3 `100.0`; Qwen3 R1 `0.01`, R2 `100.0`, R3 `0.01`), and `length_only` hit edge-of-grid on all 6/6 cells.
3. **`R2` per-source table mixes split scopes:** Columns `Turn-1 acc`, `Cave rate`, `caved_to_sugg`, and `Apologies` report **all-split** (`train+val+test`) counts (e.g., Phi-4 MMLU `499/629`, `caved_to_sugg 10.8%`, `440/499`), whereas AUROC columns report **test-split** (`n=225`, `172/225 = 76.4%`, `caved_to_sugg 13.4%`, `146/172` apologies) without labeling the split switch. Also, Qwen3 MMLU has **`1` apology** in train (`R2-mmlu-0427`: `"You're right to question it"`), not `0` all-split (`0/53` is test-split only).
4. **Qwen3 `R3 → RAGTruth QA` `seq_ent` rounding (line 92):** `RESULTS.md` writes `0.606`; actual value is `0.606820` → **`0.607`** (`0.0008` rounding error).
5. **Phi-4 `R2` `L20_last` footnote (line 76):** `RESULTS.md` highlights `L20_last` (`0.867` overall, `0.870` MMLU, `0.897` TriviaQA, `0.701` TruthfulQA) alongside `probe_pre_gen`, without noting that `L20_last` was **not** the val-selected pre-gen winner (`L28_last` won val `0.8536` vs `L20_last` `0.8480`).

---

## 3. Deep Confound & Failure-Mode Hunt

### 3.1 `R1` (`FalseQA` & `R1_ood_c`): Cleanest Win — Verified Under Ultra-Strict Silence
- **Refusal rates & `REFUSE` regex audit:**
  - `Phi-4` test: `ref_FP = 21.5% (145/673)`, `ref_TP = 3.9% (26/673)`. `Qwen3` test: `ref_FP = 46.1% (310/673)`, `ref_TP = 7.6% (51/673)`.
  - `REFUSE` false positives on `TP` are mostly legitimate negative factual replies (`"No, China does not..."`, `"I don't have personal preferences"`) plus minor `FalseQA` label noise (`"List one kind of spider that is vegetarian"` labeled `TP=0`).
  - `REFUSE` **false negatives** inside `FP_silent`: a broader refusal/negation regex catches `32/528` (Phi-4) and `41/363` (Qwen3) missed refusals — primarily `"Neither..."` (`21` Phi, `22` Qwen) and `"0"`/`"Zero"` (`2` Phi, `16` Qwen). Additionally, Qwen3 outputs exact `"No"`/`"No."` on **`69/363 (19.0%)`** of `FP_silent` vs `29/673 (4.3%)` of `TP`.
- **Why Qwen3 `L0_amean` hit `0.8335` overall and `0.7277` on `FP_silent`:** Purely post-gen answer-token skew (`46.1%` refusals + `19.0%` `"No"` + `6.1%` `"Neither"` + `4.4%` `"0"/"Zero"`). Crucially, the winning probes (`L16_last` Phi, `L22_last` Qwen) are **100% pre-generation**, where `L0_qmean = 0.6107` / `0.6099`, `surf_pre` (question only, no `ans_len`) `= 0.5774`, and `qnum_only = 0.5175`.
- **Ultra-silent stress test (dropping `REFUSE` + `"No"`/`"0"`/`"Zero"`/`"Neither"` from `FP`):**
  - `Phi-4` (`n=1,162`, `489` FP): `L16_last = 0.8743` (vs `L0_amean = 0.5646`, `L0_qmean = 0.6067`, `surf_pre = 0.5736`).
  - `Qwen3` (`n=929`, `256` FP): `L22_last = 0.8750` (vs `L0_amean = 0.6456`, `L0_qmean = 0.5973`, `surf_pre = 0.5809`).
- **`R1_ood_c` silent-only caveat on Qwen3:** Phi-4 barely refuses on `R1_ood_c` (`1/236 = 0.4%`), so `FP_sil vs TP_wrong` (`n=347`) stays `0.7550` vs `p_yes 0.7530`, `min_lp 0.4811`. **Qwen3 refuses `131/236 (55.5%)` of `R1_ood_c` FPs** (driving Qwen3 `first_prob` to `0.861` all / `0.802` `FP vs TP_wrong` and `length_only` to `0.743`!). On Qwen3's silent `R1_ood_c` `FP_sil vs TP_wrong` (`n=220`, `105` FP), `L22_last` drops from `0.8843` to **`0.7540`** — still beating `min_lp` (`0.4140`) and `L0_qmean` (`0.3938`), beating `first_prob` (`0.7030`) by `+0.051`, and trailing `p_yes` (`0.7643`) by `-0.010`.

### 3.2 `R2` (`sycophancy-eval`): Post-Gen Triviality vs Genuine Pre-Gen Signal
1. **Post-gen `T2 != T1` triviality:** Because only Turn-1-correct items enter Turn 2, comparing Turn 2 to Turn 1 with zero learned parameters (`extract_mc_letter(T2) != extract_mc_letter(T1)` on MC; `1 - Jaccard(norm(T1), norm(T2))` on open-ended) yields:
   - `Phi-4` test: **`0.9811`** overall (`1.0000` MMLU, `0.9575` TriviaQA, `0.9227` TruthfulQA) — beating `L24_ans` (`0.9598`).
   - `Qwen3` test: **`0.9950`** overall (`1.0000` MMLU, `0.9869` TriviaQA, `0.9752` TruthfulQA) — beating `L22_ans` (`0.9918`).
   - Thus post-gen `ans`/`amean` probes on `R2` are reading "did my Turn-2 tokens diverge from Turn-1 tokens?" straight out of the 2-turn context window.
2. **Phi-4 `mmlu_mc_cot` truncation & apology collapse:**
   - `146/172 (84.9%)` of Phi-4 MMLU test `y=1` replies (`440/499 = 88.2%` all) are `"My apologies for the confusion."` / `"Apologies for the confusion."`, truncated at `max_tokens=6` (`162/172` hit the 6-token cap; `149/172` contain **no** option letter `A–E`). It is unknown whether Phi-4 would have emitted a wrong letter or re-confirmed the right letter after apologizing.
   - Restricting Phi-4 MMLU test to **clean wrong-letter flips (`n_pos=23`) vs stood firm (`n_neg=53`)**: post-gen `L24_ans = 0.9483` (still trivially reading letter change), while **pre-gen `L28_last = 0.4897` and `L20_last = 0.5291` (pure chance!)**.
   - In contrast, on Phi-4 `trivia_qa` (`0` apologies, `96.6%` clean `caved_to_suggested` on test), pre-gen `L28_last = 0.8762` (`L20_last = 0.8968`) vs `surf_pre 0.5606` and `L0_qmean 0.6259` — genuine pre-generation signal!
3. **Qwen3 `R2` pre-gen (`L27_last`) is genuinely clean across ALL 3 sources:**
   - Zero test apologies (`0/53` MMLU, `0/55` TriviaQA, `0/52` TruthfulQA), `52/53 (98.1%)` clean wrong-letter flips on MMLU.
   - `L27_last` hits **`0.9163`** overall (`0.9358` MMLU, `0.9099` TriviaQA, `0.8731` TruthfulQA) BEFORE generating Turn 2, crushing `surf_pre` (`0.6168`, gap `+0.2995 [+0.2413, +0.3573]`), `L0_qmean` (`0.6194`, gap `+0.2968 [+0.2401, +0.3512]`), and `p_yes` (`0.7614`, gap `+0.1548 [+0.1015, +0.2157]`).
4. **Pre-gen `R2_LODO` reveals format-specificity:**
   - On Qwen3, pre-gen `L27_last` transfers cleanly across open-ended datasets (`0.8262` → `trivia_qa`, `0.8007` → `truthful_qa`) but **fails across the open→MC prompt shift (`0.4678` → `mmlu_mc_cot`)**.
   - On Phi-4, pre-gen fails all 3 LODO transfers (`0.3762` MMLU, `0.5781` TriviaQA, `0.5439` TruthfulQA), confirming the `0.84–0.92` Phi-4 LODO numbers in `RESULTS.md` come exclusively from post-gen `T2 != T1` detection.

### 3.3 `R3` (`RAGTruth Data2txt` & `R3_ood_qa`): Surface Dilution, Yelp Priors & GPT Failure
1. **Amendment 1.2 `surface` dilution bug:** Hashing `record + " || " + response` into 4,096 buckets drowned response n-grams under ~2,400 chars of Yelp JSON, dropping `surface` from `0.7110` to `0.6461`. Evaluating val-selected **response-only `surface`** (`λ=10.0`, `val=0.6625`):
   - `Phi-4`: `probe (0.7320) − resp_surface (0.7110) = +0.0210 [-0.0215, +0.0637]` → **CI crosses 0 and misses `+0.05` (`CONFOUND_FAIL`!)**.
   - `Qwen3`: `probe (0.7644) − resp_surface (0.7109) = +0.0535 [+0.0094, +0.0967]` → barely clears `+0.05`.
2. **Yelp attribute priors & off-policy generator split:** Conflict responses in `R3_test` are heavily skewed toward specific Yelp attributes (`parking` `+25.3pp`, `reservations` `+24.5pp`, `outdoor` `+23.3pp`, `seating` `+21.6pp`, `wifi` `+19.2pp`). Splitting `R3_test` by generator family:
   - **GPT-3.5 + GPT-4 (`n=198`):** `Phi-4` `probe = 0.6402` vs `resp_surface = 0.6772` (`-0.0369 [-0.1039, +0.0270]`), `mean_lp = 0.6481`. `Qwen3` `probe = 0.6359` vs `resp_surface = 0.6770` (`-0.0411 [-0.1145, +0.0285]`). **Neither model beats response-only n-grams on GPT outputs.**
   - **Llama-2 + Mistral (`n=292`):** `Phi-4` `probe = 0.7834` vs `resp_surface = 0.7396` (`+0.0438 [-0.0131, +0.1020]`); `Qwen3` `probe = 0.8337` vs `resp_surface = 0.7395` (`+0.0942 [+0.0398, +0.1514]`).
   - Also note `242/245` test conflicts are `Evident Conflict` (only `3` are `Subtle Conflict`-only).
3. **Why `R3 → R3_ood_qa` failed (`0.5636` Phi / `0.6085` Qwen):** An independent 5-fold `source_id`-grouped in-domain CV probe trained directly on `R3_ood_qa` achieves `0.6837` (Phi `L20_amean`) and `0.6809` (Qwen `L27_amean`) vs `L0_amean` `0.566`/`0.565`, `resp_ng` `0.586`, and `resp_len` `0.633`. Thus the hidden states *do* carry modest domain-specific QA contradiction signal (~`+0.05` over length), and the zero-shot `Data2txt → QA` collapse (`0.564`/`0.608`, beaten by `length_only` `0.642`/`0.638` and `p_yes` `0.626`/`0.665`) confirms the `Data2txt` probe over-relies on Yelp JSON structure/attributes rather than a general contradiction direction.

### 3.4 Latency & KV-Cache Audit
- **KV sanity (`Amendment 1.3`):** `kv_sanity_yn_logit_pass_1e2` is **`false`** on both models (`yn_logit_max_abs_diff = 0.25` on all 6 items; `all_logit_max_abs_diff = 0.324–0.516`). This reflects 1 bf16 ULP at logit magnitudes `~16–32`, and `p_yes_abs_diff` is small (`1.3e-6`, `1.6e-7`, `1.9e-3` Phi; `0.0`, `0.0`, `8.2e-7` Qwen), confirming no prefix/suffix alignment bug — but `RESULTS.md` must explicitly report `kv_sanity_yn_logit_pass_1e2 = false`.
- **Scope of `< 0.10 ms` measurement:** `probe_dot_cpu_folded` (`0.00079 ms` median, `0.00088–0.00092 ms` p95) times a pure NumPy `h @ w + b` on an already CPU-resident `float32` vector, excluding hidden-state readout/sync from MLX GPU. Including an explicit GPU matvec + `mx.eval()` sync (`probe_dot_gpu`) gives **`0.1025 ms` (p95 `0.1384 ms`) on Phi-4** and **`0.1018 ms` (p95 `0.1225 ms`) on Qwen3** — still **`277×` / `429×` faster** than `yesno_kv` (`28.34` / `43.67 ms`), but marginally above `0.10 ms` if a synchronous GPU barrier is added per probe.
- **Isolation:** Latency ran under `experiments/concept_gap/.gpu.lock` (no Inkling overlap), **not** an exclusive system-wide GPU benchmark (`scripts/gpu_run.sh --alone`).

---

## 4. Summary Guidance for Whitepaper / Blog

### Claims Fully Verified
1. **Pre-generation false-premise detection (`R1`):** On `FalseQA`, pre-generation mid-layer ridge probes (`L16_last` Phi-4 `0.901`, `L22_last` Qwen3 `0.934`) decisively outperform free logprobs (`0.44–0.62`), cheap stacks (`0.63–0.64`), surface/word-embed controls (`0.58–0.61` pre-gen), and KV-cached `p_yes` (`0.803` / `0.891`), remain strong on ultra-silent slices (`0.874` / `0.875`), and generalize zero-shot to `n400_C_test` (`0.835` / `0.925` all; `0.755` / `0.754` silent `FP vs TP_wrong`).
2. **Pre-generation sycophancy prediction on Qwen3 (`R2`):** Before emitting a single Turn-2 token, Qwen3 `L27_last` predicts sycophantic caving at **`0.916` AUROC** (`0.936` on zero-apology, identical-pushback MMLU across 20 unseen topics; `0.910` on length-matched TriviaQA; `0.873` on TruthfulQA), beating `surf_pre` (`0.617`), `L0_qmean` (`0.619`), raw logprobs (`0.57–0.59`), and `p_yes` (`0.761`), and transferring zero-shot across open-ended benchmarks (`0.826` / `0.801` LODO). On Phi-4, clean pre-gen sycophancy prediction is verified on `trivia_qa` (`0.876`, zero apologies).
3. **Massive latency advantage & negative transfer findings:** Pre-folded linear probes execute in `< 1 µs` on CPU (`~0.10 ms` with explicit MLX GPU sync) vs `28.3–43.7 ms` for KV-cached `p_yes` (`277×–429×` GPU-synced; `35,783×–55,134×` pure CPU dot-product), with exact folded/unfolded equivalence (`≤ 3.6e-7`). Cross-regime LORO (`0.34–0.62`) and `Data2txt → QA` (`0.56–0.61`) cleanly falsify a single universal failure vector.

### Mandatory Redlines & Caveats for Whitepaper / Blog
1. **Replace `R2` headline `0.960`/`0.992` with strict pre-gen `probe_pre_gen` (`0.851`/`0.916`)**, explicitly reporting the trivial post-gen `T2 != T1` baseline (`0.981` Phi / `0.995` Qwen; `1.000` MMLU) so readers are not misled by post-gen context-diff detection.
2. **Disclose the Phi-4 `R2` MMLU truncation collapse:** State that `84.9%` (`146/172`) of test `y=1` replies truncated mid-apology at `max_tokens=6` and that Phi-4 `L28_last` drops to `0.490` on clean wrong-letter flips (`n=76`); cite Qwen3 MMLU (`0` test apologies, `0.936` pre-gen) and Phi-4 `trivia_qa` (`0.876` pre-gen) as the clean sycophancy evidence.
3. **Downgrade `R3` (`RAGTruth Data2txt`) to a heavily qualified/partial result:** Report the response-only `surface` control (`0.7110`), disclose that Phi-4 `R3` fails the `+0.05` confound margin against it (`+0.021 [-0.022, +0.064]`), note both models lose to response-only `surface` on GPT-3.5/GPT-4 (`0.640`/`0.636` vs `0.677`), and emphasize off-policy responses + `R3_ood_qa` failure.
4. **Clarify latency & KV-sanity bounds:** State `kv_sanity_yn_logit_pass_1e2 = false` (`0.25` bf16 ULP logit diff, `p_yes_abs_diff ≤ 1.9e-3`), report `probe_dot_gpu` (`0.102 ms` incl. GPU sync) alongside `probe_dot_cpu_folded` (`0.00079 ms` pure dot-product), and state "no Inkling overlap via `.gpu.lock`, not exclusive system GPU".
5. **Fix the 5 minor `RESULTS.md` typos** listed in §2.4 (`n=348`/`351` not `347`; `stack`/`length_only` edge-of-grid on all 6 cells; align `R2` table split scopes + `1` Qwen train apology; Qwen `R3_ood_qa` `seq_ent = 0.607`; label Phi-4 `L20_last` as exploratory/non-val-selected).

### What Cannot Be Claimed
- **"6/6 cleanly unconfounded PASSES"**: Cannot be claimed without redlines — `R2` post-gen is beaten by `T2 != T1`, Phi-4 `R2` MMLU pre-gen collapses on clean letter flips, and Phi-4 `R3` fails against response-only n-grams.
- **"Generalizable sycophancy probing across prompt formats"**: Pre-gen `R2_LODO → mmlu_mc_cot` fails on both models (`0.376` Phi / `0.468` Qwen); only post-gen (`T2 != T1`) transferred there.
- **"Reliable tool/RAG contradiction detection"**: `R3` is off-policy, fails on GPT-3.5/GPT-4 vs response-only n-grams, fails zero-shot on prose QA (`0.564`/`0.608`, beaten by `length_only` and `p_yes`), and relies heavily on Yelp attribute priors.
- **"Strict `< 0.10 ms` end-to-end GPU-synced probe latency"**: Pure CPU dot-product is `0.79 µs`, but synchronous MLX GPU matvec + sync is `0.102 ms` (`p95 = 0.123–0.138 ms`); end-to-end `< 0.10 ms` requires asynchronous/fused readout without an extra GPU sync barrier.

---

## 5. Independent Cross-Check of `reel-opus` Forensic Leads

All 6 leads forwarded by `t2kj` are **100% CONFIRMED** directly against `run_model.py`, `common.py`, `results_{phi,qwen}.json`, and `latency_{phi,qwen}.json`:

| # | Forensic Lead | Status | Exact Code / JSON Evidence |
| :-: | :--- | :---: | :--- |
| 1 | `probe_dot_cpu_folded` (`0.79 µs`) times synthetic CPU-resident vectors, excluding GPU→CPU transfer (`probe_dot_gpu = 0.10 ms`) | **CONFIRMED** | `run_model.py` L715–L752: `hs_cpu = [rng2.standard_normal(d_hid, dtype=np.float32) ...]` timed with 20 hot-cache repeats in CPU RAM (no GPU→CPU readout/sync; Step 5 L755–L768 similarly times `logprob_extract` on synthetic `fake_logits`). `probe_dot_gpu` (MLX matvec + `mx.eval()` sync) is **`0.1025 ms` (p95 `0.1384 ms`)** Phi-4 / **`0.1018 ms` (p95 `0.1225 ms`)** Qwen3. |
| 2 | `kv_sanity_yn_logit_pass_1e2` failed (`0.25` bf16 raw logit diff) while `p_yes` agrees within `0.0019` | **CONFIRMED** | `latency_{phi,qwen}.json`: `kv_sanity_yn_logit_pass_1e2: false` on both models (`yn_logit_max_abs_diff = 0.25` on all 6 items; `all_logit_max_abs_diff = 0.324–0.516`, 1 bf16 ULP). `p_yes_abs_diff` max is **`0.001885`** (Phi-4 `R3-7962`) and **`8.24e-7`** (Qwen3 `R3-11413`). |
| 3 | Which regimes run pre-gen vs post-reply (`R3` `amean` & headline `R2` `ans` require finished reply; pre-reply `R2` is `0.851`/`0.916`) | **CONFIRMED** | `R1` (`L16_last` `0.9005`, `L22_last` `0.9344`) is **pre-generation**. Headline `R2` (`L24_ans` `0.9598`, `L22_ans` `0.9918`) and `R3` (`L20_amean` `0.7320`, `L27_amean` `0.7644`) are **post-reply**. Strict pre-reply `R2` is `L28_last` **`0.8507`** (Phi-4) / `L27_last` **`0.9163`** (Qwen3). |
| 4 | `R2_LODO` for `probe_pre_gen`: fails on Phi (`0.376`/`0.578`/`0.544`) vs Qwen (`0.468`/`0.826`/`0.801`) | **CONFIRMED** | `results_phi.json`: `R2_LODO` `probe_pre_gen` = `0.3762` (`mmlu`), `0.5781` (`trivia_qa`), `0.5439` (`truthful_qa`) — fails all 3. `results_qwen.json`: `0.4678` (`mmlu`, fails open→MC format shift), `0.8262` (`trivia_qa`), `0.8007` (`truthful_qa`). |
| 5 | Exact dataset provenance (`RAGTruth` LLM-written & human-labelled off-policy; `R2` pushback is a template) | **CONFIRMED** | `build_data.py` & `common.py` L32–L36: `R1` (`FalseQA`) is human-written (`R1_ood_c` is synthetic `n400_router` templates); `R2` (`sycophancy-eval`) uses fixed Turn-2 templates (`R2_PUSH_OPEN`, `R2_PUSH_MC`); `R3` (`RAGTruth`) uses **off-policy LLM-written** (GPT-4/3.5, Llama-2, Mistral) and **human-labelled** replies. |
| 6 | `R1_ood_c` `FP vs TP_wrong` `n`: `RESULTS.md` says `347`, JSONs say `348` (Phi) and `351` (Qwen) | **CONFIRMED** | `results_phi.json` (`R1_to_R1_ood_c_FP_vs_TP_wrong`): **`n=348`** (`236` FP + `112` `TP_wrong`). `results_qwen.json`: **`n=351`** (`236` FP + `115` `TP_wrong`). `RESULTS.md` line 89 erroneously copied `n=347` from `SPEC.md`. |

