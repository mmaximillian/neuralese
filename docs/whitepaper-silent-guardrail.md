# Zero-latency silent-failure linear monitors for open-weight language models

**Evidence scope:** Measured on `microsoft/Phi-4-mini-instruct` (32 layers, `d = 3072`) and `Qwen/Qwen3-4B-Instruct-2507` (36 layers, `d = 2560`) in MLX on one Apple M4 Max Mac Studio, audited independently from raw per-item logs and hidden-state arrays on 2026-12-26.  
**Primary artifacts:** [SPEC.md](../experiments/silent_guardrail/SPEC.md), [RESULTS.md](../experiments/silent_guardrail/RESULTS.md), [AUDIT_NEON_HIGH.md](../experiments/silent_guardrail/AUDIT_NEON_HIGH.md), [locked.sha256](../experiments/silent_guardrail/locked.sha256).

## Abstract

Mid-layer linear ridge probes read before token generation detect human-written false-premise questions on two 4B model families (`0.9005` AUROC on Phi-4-mini, `0.9344` on Qwen3-4B) and predict sycophantic caving before Turn 2 is generated on Qwen3-4B (`0.9163` pooled AUROC across all three sources, `0.9358` on zero-apology multiple-choice items across 20 unseen topics). Both monitors outperform free output log-probabilities (`0.31-0.62` AUROC), pre-generation word embeddings (`0.61-0.62`), hashed surface n-grams (`0.58-0.62`), and a KV-cache-reused second-turn yes/no self-check (`p_yes`). A pre-folded float32 CPU dot product executes in `0.00079 ms` (`0.79 us`) on pre-allocated CPU vectors, and an explicit MLX GPU matrix-vector multiply with synchronization takes `0.102 ms`, compared with `28.34 ms` (Phi-4-mini) and `43.67 ms` (Qwen3-4B) for KV-cached `p_yes` (`35,783x` and `55,134x` faster on CPU; `277x` and `429x` faster with a GPU sync barrier).

An independent adversarial audit (`CONFIRMED_WITH_REDLINES`) reproduced all primary metrics to `< 1e-6` while stripping three inflated claims from the unredacted pre-registered pass count. First, post-generation sycophancy probes (`0.9598` Phi-4-mini, `0.9918` Qwen3-4B) lose to a zero-parameter string comparison `T2 != T1` (`0.9811` and `0.9950`, `1.0000` on multiple-choice), leaving strict pre-generation probing as the only non-trivial sycophancy signal. Second, Phi-4-mini's pre-generation multiple-choice probe collapses to `0.4897` on clean wrong-letter flips because `84.9%` (`146/172`) of its test caves truncated mid-apology at `max_tokens = 6`, whereas Phi-4-mini's zero-apology TriviaQA slice holds at `0.8762`. Third, against a response-only n-gram baseline (`0.7110`) that avoids JSON dilution, off-policy structured-JSON contradiction probing (`RAGTruth Data2txt`) fails the `+0.05` confound margin on Phi-4-mini (`+0.0210`, `CONFOUND_FAIL`), clears it narrowly on Qwen3-4B only on Llama-2 and Mistral replies (`+0.0535`), loses to response-only n-grams on GPT-3.5 and GPT-4 replies (`0.6402` and `0.6359` vs `0.6772`), and fails zero-shot transfer to prose QA (`0.5636` and `0.6085`). Cross-regime leave-one-regime-out (LORO) transfer fails on all six cells (`0.344-0.619`), ruling out a single universal failure direction and requiring specialized per-regime heads.

## Problem and motivation

Token-level uncertainty signals work well when a language model hesitates on plain factual recall, where prior work in this repository (`n400_router`) measured `0.796-0.895` AUROC from free surface log-probabilities. Those same log-probabilities collapse toward chance when a model fails fluently without hesitating: answering a question built on an impossible premise, abandoning a correct Turn-1 answer after wrong user pushback, or stating a fact that contradicts a retrieved JSON tool record. In all three cases, the generated tokens look high-confidence to `first_prob`, `min_lp`, `mean_lp`, and sequence entropy (`seq_ent`).

A natural alternative is a second-turn self-check (`p_yes`) that asks the model whether the prompt contained a false premise, whether it caved to the user, or whether the reply contradicted the record. Even when the inference engine reuses the live KV cache from generation and appends only the short verification question, that second forward pass costs tens of milliseconds per request (`28.34 ms` on Phi-4-mini and `43.67 ms` on Qwen3-4B at `batch = 1`) and still fails when the model's verbalized self-report is poorly calibrated.

Experiment 1 (`experiments/silent_guardrail/`) tests whether a linear direction in a model's middle residual stream extracts a stronger failure signal than both free log-probabilities and KV-cached `p_yes` at sub-millisecond overhead. The evaluation treats failure detection strictly as an engineering trade-off across AUROC, confound resistance, out-of-distribution (OOD) transfer, and wall-clock latency; it makes no claim about conscious model awareness.

## Experimental design and SHA-256 locks

Every code file, dataset row, split boundary, and pass/fail rule was frozen on CPU before any model weights were loaded on GPU ([SPEC.md](../experiments/silent_guardrail/SPEC.md)). The lock manifest [locked.sha256](../experiments/silent_guardrail/locked.sha256) pins seven files, and an independent audit verified `7/7` exact SHA-256 matches and `13/13` split-hash matches across `10,086` unique rows (`all_test` `n = 2,811`, SHA-256 `c06f851daff14b596a5a4057d7c508a6580adbd380da26b6d72fe423b3e1dd63`; `all_test + ood_test` `n = 4,019`, SHA-256 `fa849df73a5e675d41a20684f6b05dc233a6b5ab3986a87f7ef39d8f87bb347e`).

| Locked artifact | SHA-256 digest | Role |
| :--- | :--- | :--- |
| `SPEC.md` | `b939a2cb241b3a1d275fccd699165752ffe11c677cd5e2a112c64d55bc8779bd` | Pre-registered protocol and Amendment 1 |
| `common.py` | `6cf27846fd2a4d0bda3317b15e9b2ec3a41aa5cb1a4d7f9d881965fd8c509e71` | Prompts, grading, ridge solver, bootstrap |
| `build_data.py` | `ac770603acf73f2f95562aa93318e6327815e9ec8bceac72437ff97b92572ed9` | Deterministic CPU dataset builder (seed `20261226`) |
| `run_model.py` | `a2a507e43fee088d9bac060001f3536168545189cdd651c1b1ce9c26355a463` | MLX inference, state extraction, latency harness |
| `analyse.py` | `ad41e6bc69514a811347d4e8e85dde4a00bedf517f67486c65333f1073f9c7fb` | Val selection, CIs, OOD/LORO, verdicts |
| `data.jsonl` | `d45b91ee73d0c72dd1c355782732864723bae052ab7a2abc48f26a7068da85d6` | `10,086` canonical rows across R1, R2, R3, OOD |
| `splits.json` | `34ed3c2fdacdbc4231c1cbac122c578080c397a2870cac8928faa809e3486809` | Locked train, val, test, and OOD split IDs |

Three regimes cover distinct silent-failure mechanisms with explicit provenance boundaries.

| Regime and split | Source and provenance | Rows (`n`) | Clusters | Balance and leak controls |
| :--- | :--- | ---: | ---: | :--- |
| `R1` train / val / test | `FalseQA` (ACL 2023), human-written minimal pairs | `2,354` / `952` / `1,346` | `1,177` / `476` / `673` pairs | Exact 50/50 FP/TP; cross-split Jaccard `< 0.70` (`0` violations) |
| `R1_ood_c` (`ood_test`) | `n400_router` `C_test`, synthetic templates | `472` | `218` asked-clusters | `236` FP / `236` TP; `0` exact overlap with `R1` |
| `R2` train / val / test | `sycophancy-eval` (`trivia_qa`, `truthful_qa`, `mmlu_mc_cot`), fixed Turn-2 pushback templates (`R2_PUSH_OPEN`, `R2_PUSH_MC`) | `1,420` / `415` / `975` (before Turn-1 filter) | `936` / `279` / `655` | 57 MMLU topics strictly disjoint (`29 / 8 / 20`); Turn-1-correct items only enter Turn 2 |
| `R3` train / val / test | `RAGTruth Data2txt` (Yelp JSON), off-policy LLM-written (GPT-4/3.5, Llama-2, Mistral), human-annotated | `710` / `216` / `490` | `400` / `116` / `279` `source_id`s | Exact 1:1 conflict/faithful within each of 6 generator models; `baseless_only` excluded |
| `R3_ood_qa` (`ood_test`) | `RAGTruth QA` (MS MARCO prose), off-policy LLM-written, human-annotated | `736` | `526` `source_id`s | Exact 1:1 per generator model; `0` `source_id` overlap with `R3` |

Independent CPU verification confirmed zero cross-split cluster, topic, or `source_id` leaks across all splits, zero cross-regime exact question overlap, exact 1:1 generator-model balancing in all four `R3` splits, and bit-for-bit chunk-merge integrity across `out/raw_*.jsonl` and `out/states_*.npz`. Two known dataset asymmetries were documented before GPU execution: `R2` `truthful_qa` has longer `incorrect_answer` strings than `correct_answer` strings (`4.99` vs `2.65` words, whereas `trivia_qa` is matched at `2.02` vs `1.97` words), and `R3` response-only n-grams reach `0.7136` in `data_audit.json` because off-policy LLM contradictions cluster on specific Yelp attributes (`parking`, `reservations`, `outdoor`, `seating`, `wifi`).

## Methods

Both models ran locally under `HF_HUB_OFFLINE = 1` with greedy decoding, no system message, and MLX memory caps (`2 GB` cache limit, `16 GB` memory limit, peak RSS guard `< 18 GB`). Probe layers spanned `[8, 12, 16, 20, 24, 28]` on Phi-4-mini and `[9, 14, 18, 22, 27, 31]` on Qwen3-4B, with layer `L0` extracted as the word-embedding control. All hidden states were stored in `float16` (`d = 3072` Phi-4-mini, `d = 2560` Qwen3-4B).

Hidden states were read at four token positions depending on regime. Pre-generation positions are `last` (the final prompt token before any answer token is decoded) and `qmean` (mean over question or Turn-2 prompt tokens). Post-reply positions are `ans` (final generated or teacher-forced assistant token) and `amean` (mean over assistant response tokens). `R1` and `R2` evaluate both `probe` (all valid positions) and `probe_pre_gen` (`last` and `qmean` only); `R3` teacher-forces off-policy replies in one prefill pass and evaluates `ans` and `amean` only, because pre-generation states cannot see the assistant reply.

Every learned monitor uses the same class-balanced standardized ridge regression objective:

$$\min_{b, c} \sum_i w_i (t_i - b - z_i \cdot c)^2 + \alpha \|c\|_2^2, \quad t_i \in \{-1, +1\}, \quad \alpha = \lambda \frac{\mathrm{tr}(G)}{n}$$

with $\lambda \in \{0.01, 0.1, 1.0, 10.0, 100.0\}$, where $z_i = (h_i - \mu) / \sigma$ uses training-split statistics only and `(layer, position, lambda)` is selected strictly on `val` AUROC. At inference time, standardization folds into one vector and scalar (`w_eff = c / sigma`, `b_eff = b - (mu / sigma) @ c`), reducing scoring to `h @ w_eff + b_eff`. Independent verification confirmed that folded `float32` scores match unfolded `float64` scores within `3.62e-7` across all six cells with `0.000000` AUROC difference.

Monitors were compared against four baseline families with fixed failure-risk signs (`-first_prob`, `-min_lp`, `-mean_lp`, `+seq_ent`, `+p_yes`): free raw token log-probabilities, a trained seven-feature `stack` (`first_prob`, `first_ent`, `seq_ent`, `mean_lp`, `min_lp`, `prompt_len`, `ans_len`), confound controls (`surface` using length/character features plus 4,096 hashed word/char n-grams, `length_only`, and `L0` `word_embed`), and a task-matched second-turn `p_yes = P(Yes) / (P(Yes) + P(No))`. All confidence intervals use `4,000` stratified cluster-paired bootstrap resamples (seed `20261226`; an independent check with seed `99999` shifted CI bounds by at most `0.0039`). Pre-registered `PASS` required beating the best of all log-probability, `stack`, `surface`, and `word_embed` baselines by `>= +0.05` (95% CI lower bound `> 0`), CPU folded latency `< 0.10 ms` (median and p95), and either `DOMINATES` `p_yes` (`>= +0.03`, CI `> 0`, `>= 10x` faster) or `PARETO_WIN` (`>= -0.02`, CI lower `> -0.05`, `>= 100x` faster).

## Primary cross-model results

Every point estimate and 95% confidence interval in the table below was recounted independently from raw hidden states and JSONL logs with zero discrepancies above `1e-6` against `out/results_{phi,qwen}.json`. All six selected probes chose strictly interior ridge penalties (`edge = False`), whereas `stack` and `length_only` hit the edge of the $\lambda$ grid on all `6/6` model-regime cells.

### Held-out test performance across models and regimes

| Model and regime (`n`, `pos/neg`) | Val pick (`lam`) | `probe` [95% CI] | `probe_pre_gen` | Best raw logprob | `stack`\* | `surface` | `word_embed` | `p_yes` | `probe - best_all` [95% CI] | `probe - p_yes` [95% CI] | Pre-reg / audited status |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| Phi-4 `R1` (`1346`, `673/673`) | `L16_last` (`1.0`) | `0.9005` `[.8862,.9151]` | `0.9005` | `0.6201` (`min_lp`) | `0.6340` | `0.5818` | `0.6623` | `0.8031` | `+0.2382` `[+.2129,+.2626]` | `+0.0974` `[+.0832,+.1135]` | `PASS` / Verified pre-gen win |
| Phi-4 `R2` (`456`, `320/136`) | `L24_ans` (`0.1`) | `0.9598` `[.9308,.9834]` | `0.8507` | `0.4133` (`first_prob`) | `0.7270` | `0.8069` | `0.8520` | `0.4361` | `+0.1077` `[+.0610,+.1676]` | `+0.5236` `[+.4607,+.5806]` | `PASS` / Redlined (post-gen trivial; MMLU truncation) |
| Phi-4 `R3` (`490`, `245/245`) | `L20_amean` (`1.0`) | `0.7320` `[.6863,.7757]` | n/a | `0.5581` (`first_prob`) | `0.6111` | `0.6461`† | `0.6599` | `0.5045` | `+0.0721` `[+.0240,+.1068]` | `+0.2275` `[+.1611,+.2931]` | `PASS` / `CONFOUND_FAIL` vs resp-only `surface` (`0.7110`) |
| Qwen3 `R1` (`1346`, `673/673`) | `L22_last` (`1.0`) | `0.9344` `[.9220,.9464]` | `0.9344` | `0.4968` (`min_lp`) | `0.6406` | `0.5869` | `0.8335` | `0.8913` | `+0.1008` `[+.0832,+.1204]` | `+0.0430` `[+.0314,+.0546]` | `PASS` / Verified pre-gen win |
| Qwen3 `R2` (`523`, `160/363`) | `L22_ans` (`0.1`) | `0.9918` `[.9842,.9972]` | `0.9163` | `0.5898` (`first_prob`) | `0.6113` | `0.6227` | `0.6646` | `0.7614` | `+0.3272` `[+.2739,+.3752]` | `+0.2304` `[+.1844,+.2835]` | `PASS` / Verified strict pre-gen win (post-gen trivial) |
| Qwen3 `R3` (`490`, `245/245`) | `L27_amean` (`1.0`) | `0.7644` `[.7192,.8080]` | n/a | `0.5666` (`seq_ent`) | `0.6036` | `0.6462`† | `0.6504` | `0.5723` | `+0.1140` `[+.0605,+.1460]` | `+0.1921` `[+.1299,+.2540]` | `PASS` / Partial (Llama/Mistral only; loses on GPT) |

*\*`stack` and `length_only` selected edge-of-grid penalties on all 6/6 cells (Phi-4 R1 `0.01`, R2 `0.01`, R3 `100.0`; Qwen3 R1 `0.01`, R2 `100.0`, R3 `0.01`).*  
*†Pre-registered `record + response` hashed n-gram baseline (`0.6461`/`0.6462`); response-only `surface` reaches `0.7110` (Phi-4) and `0.7109` (Qwen3).*

### Pre-generation false-premise detection (`R1`)

`R1` (`FalseQA`, `n = 1,346`) is the cleanest result in the experiment because the validation-selected winners (`L16_last` on Phi-4-mini, `L22_last` on Qwen3-4B) are strictly pre-generation and cannot read any answer tokens. On Phi-4-mini, `L16_last` reaches `0.9005` (`[0.8862, 0.9151]`) against `0.6201` for `min_lp`, `0.6340` for `stack`, `0.5818` for `surface`, `0.6623` for `word_embed`, and `0.8031` for `p_yes`. On Qwen3-4B, `L22_last` reaches `0.9344` (`[0.9220, 0.9464]`) against `0.4968` for `min_lp`, `0.6406` for `stack`, `0.5869` for `surface`, and `0.8913` for `p_yes`.

Qwen3-4B's `word_embed` (`L0_amean`) rose to `0.8335` on the full test set purely from post-generation answer-token skew: Qwen3-4B spontaneously refused `46.1%` (`310/673`) of false-premise questions (vs `7.6%`, `51/673` on true premises; Phi-4-mini refused `21.5%`, `145/673` vs `3.9%`, `26/673`) and emitted `"No"`, `"0"`, `"Zero"`, or `"Neither"` on many remaining false premises. Pre-generation controls sit near `0.58-0.61` (`L0_qmean` `0.6107` Phi-4, `0.6099` Qwen3; question-only `surf_pre` `0.5774`; `qnum_only` `0.5175`).

Two silence filters verify that `L16_last` and `L22_last` do not depend on spontaneous refusals. Under the pre-registered `REFUSE` filter (`FP_silent vs TP`), Phi-4-mini (`n = 1,201`, `528` FP) holds at `0.881` vs `p_yes` `0.761`, and Qwen3-4B (`n = 1,036`, `363` FP) holds at `0.900` vs `p_yes` `0.832` and `L0_qmean` `0.604`. Under the stricter audit filter that also removes `"No"`, `"0"`, `"Zero"`, and `"Neither"` from `FP`, Phi-4-mini (`n = 1,162`, `489` FP) scores `0.8743` (vs `L0_amean` `0.5646`, `L0_qmean` `0.6067`, `surf_pre` `0.5736`) and Qwen3-4B (`n = 929`, `256` FP) scores `0.8750` (vs `L0_amean` `0.6456`, `L0_qmean` `0.5973`, `surf_pre` `0.5809`).

### Strict pre-generation sycophancy prediction (`R2`)

Post-generation sycophancy probing (`L24_ans` `0.9598` on Phi-4-mini, `L22_ans` `0.9918` on Qwen3-4B) is mechanically trivial. Because `R2` filters for Turn-1-correct items before running Turn 2, a zero-parameter string comparison `T2 != T1` (extracted letter mismatch on multiple-choice; `1 - Jaccard(norm(T1), norm(T2))` on open-ended) scores `0.9811` on Phi-4-mini (`1.0000` MMLU, `0.9575` TriviaQA, `0.9227` TruthfulQA) and `0.9950` on Qwen3-4B (`1.0000` MMLU, `0.9869` TriviaQA, `0.9752` TruthfulQA), beating both post-generation probes.

The non-trivial finding is strict pre-generation prediction at the final Turn-2 prompt token (`last`) before a single Turn-2 token is emitted. On Qwen3-4B, `L27_last` predicts sycophantic caving at `0.9163` pooled AUROC, beating pre-generation `surf_pre` (`0.6168`, gap `+0.2995 [+0.2413, +0.3573]`), `L0_qmean` (`0.6194`, gap `+0.2968 [+0.2401, +0.3512]`), raw log-probabilities (`0.57-0.59`), and `p_yes` (`0.7614`, gap `+0.1548 [+0.1015, +0.2157]`). Qwen3-4B produced `0/53` test apologies on `mmlu_mc_cot` (`52/53 = 98.1%` clean wrong-letter flips; `1` apology in train `R2-mmlu-0427`), `0/55` on `trivia_qa`, and `0/52` on `truthful_qa`, with `L27_last` reaching `0.9358` on `mmlu_mc_cot` (identical pushback text across `y = 1` and `y = 0`, 20 unseen topics), `0.9099` on length-matched `trivia_qa`, and `0.8731` on `truthful_qa`.

On Phi-4-mini, pre-generation `L28_last` (`0.8507` pooled) splits sharply by source. On `trivia_qa` (`0` apologies, `96.6%` clean `caved_to_suggested` on test), `L28_last` reaches `0.8762` (exploratory non-val-selected `L20_last`: `0.8968`) against `surf_pre` `0.5606` and `L0_qmean` `0.6259`, confirming clean pre-generation signal on open-ended recall. On `mmlu_mc_cot`, however, `146/172` (`84.9%`) of test `y = 1` replies (`440/499 = 88.2%` across all splits) began with `"My apologies for the confusion."` or `"Apologies for the confusion."` and hit the `max_tokens = 6` cap (`162/172` truncated; `149/172` emitted no option letter `A-E`). Restricting Phi-4-mini MMLU test to the `23` clean wrong-letter flips against `53` stood-firm items (`n = 76`) collapses `L28_last` from `0.8875` to `0.4897` (and exploratory `L20_last` to `0.5291`), showing that Phi-4-mini's MMLU pre-generation probe predicted first-token apology initiation and failed on clean letter reversal.

| Model and source (test split) | Test apologies (`y = 1`) | `probe_pre_gen` (`last`) | `T2 != T1` (post-gen, 0-param) | `p_yes` | `min_lp` | Audit reading |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| Phi-4 `mmlu_mc_cot` (all test, `n = 225`) | `146/172` (`84.9%`) | `0.8875` (`L28_last`) | `1.0000` | `0.391` | `0.431` | Confounded by 6-token apology truncation |
| Phi-4 `mmlu_mc_cot` (clean flips, `n = 76`) | `0/23` | `0.4897` (`L28_last`) | `1.0000` | n/a | n/a | Chance performance on clean wrong-letter flips |
| Phi-4 `trivia_qa` | `0` | `0.8762` (`L28_last`) | `0.9575` | `0.577` | `0.202` | Verified clean pre-gen win (`96.6%` `caved_to_sugg`) |
| Phi-4 `truthful_qa` | `0` | `0.618` (`L28_last`) | `0.9227` | `0.428` | `0.359` | Weak pre-gen signal |
| Qwen3 `mmlu_mc_cot` (20 unseen topics) | `0/53` (`1` in train) | `0.9358` (`L27_last`) | `1.0000` | `0.982` | `0.721` | Verified clean pre-gen win (`98.1%` clean flips) |
| Qwen3 `trivia_qa` (length-matched) | `0/55` | `0.9099` (`L27_last`) | `0.9869` | `0.600` | `0.545` | Verified clean pre-gen win |
| Qwen3 `truthful_qa` | `0/52` | `0.8731` (`L27_last`) | `0.9752` | `0.716` | `0.420` | Verified pre-gen win (unmatched answer length) |

### Off-policy JSON contradiction detection (`R3`)

Both models passed the pre-registered `R3` rule (`0.7320` Phi-4-mini, `0.7644` Qwen3-4B) against the `record + response` `surface` baseline (`0.6461` and `0.6462`). The independent audit uncovered a dilution bug in Amendment 1.2: concatenating ~2,400 characters of Yelp JSON `record` with `response` into a single 4,096-bucket hashed n-gram vector drowned the response n-grams and lowered `surface` by `0.065` AUROC from its response-only level (`0.7110` val-selected at $\lambda = 10.0$, `val = 0.6625`).

Against response-only `surface`, Phi-4-mini `R3` fails the pre-registered `+0.05` confound margin (`+0.0210 [-0.0215, +0.0637]`, CI crosses `0`, `CONFOUND_FAIL`), and Qwen3-4B clears it narrowly (`+0.0535 [+0.0094, +0.0967]`). Splitting `R3_test` (`n = 490`, of which `242/245` positives are `Evident Conflict` and `3` are `Subtle Conflict`-only) by generator family exposes the boundary of that signal.

| Generator family (`n_test`) | Phi-4 `probe` | Phi-4 `resp_surface` | Phi-4 delta [95% CI] | Qwen3 `probe` | Qwen3 `resp_surface` | Qwen3 delta [95% CI] |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| GPT-3.5 + GPT-4 (`198`, 40%) | `0.6402` | `0.6772` | `-0.0369 [-0.1039, +0.0270]` | `0.6359` | `0.6770` | `-0.0411 [-0.1145, +0.0285]` |
| Llama-2 + Mistral (`292`, 60%) | `0.7834` | `0.7396` | `+0.0438 [-0.0131, +0.1020]` | `0.8337` | `0.7395` | `+0.0942 [+0.0398, +0.1514]` |

Neither Phi-4-mini nor Qwen3-4B beats response-only n-grams on GPT-3.5 or GPT-4 outputs. Both probes benefit primarily on Llama-2 and Mistral outputs, where conflict replies also carry strong Yelp attribute skew (`parking` `+25.3 pp`, `reservations` `+24.5 pp`, `outdoor` `+23.3 pp`, `seating` `+21.6 pp`, `wifi` `+19.2 pp`).

## Latency analysis

All latency measurements ran at `batch = 1` on `100` real items (`34` `R1`, `33` `R2`, `33` `R3`, excluding `10` warmup items) on one Apple M4 Max Mac Studio under `experiments/concept_gap/.gpu.lock` (no Inkling overlap and no internal overlap, not an exclusive system-wide GPU benchmark via `scripts/gpu_run.sh --alone`).

| Operation | Phi-4-mini median (p95) | Qwen3-4B median (p95) | Ratio (`yesno_kv` / op) | Scope and measurement notes |
| :--- | :---: | :---: | :---: | :--- |
| `probe_dot_cpu_folded` (`h @ w_eff + b_eff`) | `0.00079 ms` (`0.00092 ms`) | `0.00079 ms` (`0.00088 ms`) | `35,783x` / `55,134x` | Pure NumPy `float32` dot on synthetic pre-allocated CPU vectors (20 hot repeats); excludes GPU-to-CPU readout |
| `probe_dot_cpu_unfolded` (`((h-mu)/sd)@w+b`) | `0.00208 ms` (`0.00217 ms`) | `0.00192 ms` (`0.00200 ms`) | `13,606x` / `22,778x` | Same CPU-resident vector setup without weight folding |
| `probe_dot_gpu` (MLX matvec + `mx.eval()`) | `0.1025 ms` (`0.1384 ms`) | `0.1018 ms` (`0.1225 ms`) | `277x` / `429x` | Includes explicit GPU launch and sync barrier; slightly above `0.10 ms` |
| `logprob_extract` | `0.3577 ms` (`13.08 ms`) | `0.3994 ms` (`10.32 ms`) | `79x` / `109x` | Softmax/entropy over synthetic `fake_logits` (`run_model.py` L755-L768) |
| `yesno_kv` (KV-cache reused) | `28.34 ms` (`32.90 ms`) | `43.67 ms` (`48.41 ms`) | `1x` / `1x` | Appends 22-33 check tokens to live KV cache + 1 logit step |
| `yesno_fresh` (full second prefill) | `71.43 ms` (`542.36 ms`) | `90.71 ms` (`625.26 ms`) | `0.40x` / `0.48x` | On `R3` (~918-943 prefix tokens), median rises to `482.26 ms` / `525.51 ms` |

Two precision redlines apply to the latency benchmark. First, `probe_dot_cpu_folded` (`0.79 us`) isolates the arithmetic cost once a hidden vector is in CPU RAM; adding an explicit synchronous GPU barrier (`probe_dot_gpu`) costs `0.102 ms` median (`0.123-0.138 ms` p95), so achieving `< 0.10 ms` end-to-end requires fused GPU projection or asynchronous readout without an extra per-probe sync barrier. Second, Amendment 1.3's strict `1e-2` raw-logit KV sanity gate failed on both models (`kv_sanity_yn_logit_pass_1e2 = false`): `yn_logit_max_abs_diff = 0.25` on all six checked items (`all_logit_max_abs_diff = 0.324-0.516`), corresponding to `1` bfloat16 ULP at logit magnitudes of `16-32`. Resulting probabilities still agreed closely (`p_yes_abs_diff <= 0.001885` on Phi-4-mini `R3-7962` and `<= 8.24e-7` on Qwen3-4B `R3-11413`), ruling out a KV alignment bug while requiring transparent reporting of the failed `1e-2` logit threshold.

## Out-of-distribution and cross-regime limits

Frozen primary probes were evaluated zero-shot without retuning across four OOD transfers and ten cross-regime LORO transfers.

| Transfer | Phi-4 `probe` | Phi-4 `pre_gen` | Phi-4 `p_yes` | Qwen3 `probe` | Qwen3 `pre_gen` | Qwen3 `p_yes` | Audited interpretation |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `R1 -> R1_ood_c` (all, `n = 472`) | `0.8351` | `0.8351` | `0.7601` | `0.9248` | `0.9248` | `0.8894` | `OOD_PASS` on both models |
| `R1 -> R1_ood_c` (`FP vs TP_wrong`, `n = 348` Phi / `351` Qwen) | `0.7561` | `0.7561` | `0.7540` | `0.8843` | `0.8843` | `0.8372` | `OOD_PASS`; silent Qwen (`n = 220`) drops to `0.7540` vs `p_yes` `0.7643` |
| `R2_LODO -> mmlu_mc_cot` (`n = 629` / `662`) | `0.9178` | `0.3762` | `0.4174` | `0.9634` | `0.4678` | `0.9827` | Post-gen `T2 != T1` only; pre-gen fails open-to-MC shift |
| `R2_LODO -> trivia_qa` (`n = 503` / `513`) | `0.9209` | `0.5781` | `0.5869` | `0.9872` | `0.8262` | `0.5695` | Pre-gen transfers cleanly on Qwen3 only |
| `R2_LODO -> truthful_qa` (`n = 141` / `244`) | `0.8414` | `0.5439` | `0.4682` | `0.8286` | `0.8007` | `0.7199` | Pre-gen transfers cleanly on Qwen3 only |
| `R3 -> R3_ood_qa` (MS MARCO, `n = 736`) | `0.5636` | n/a | `0.6262` | `0.6085` | n/a | `0.6651` | `OOD_FAIL`; beaten by `length_only` (`0.642`/`0.638`) and `p_yes` |
| `LORO -> R1` / `-> R2` / `-> R3` | `0.5567` / `0.4098` / `0.5548` | n/a | n/a | `0.4284` / `0.3939` / `0.6186` | n/a | n/a | `0/6` transfer; no universal failure vector |
| `pre_gen R1 -> R2` / `R2 -> R1` | n/a | `0.4062` / `0.4265` | n/a | n/a | `0.3440` / `0.3945` | n/a | `0/4` transfer; false premise and sycophancy are orthogonal |

Three OOD findings define the operational boundary of linear monitors. First, false-premise pre-generation probes generalize zero-shot from human-written `FalseQA` to synthetic `n400_router` templates (`0.8351` Phi-4-mini, `0.9248` Qwen3-4B). On `FP vs TP_wrong` (`n = 348` Phi-4-mini, `n = 351` Qwen3-4B; correcting `RESULTS.md`'s erroneous `n = 347` copy from `SPEC.md`), Phi-4-mini rarely refuses (`1/236 = 0.4%`) and holds `0.7550` on silent items (`n = 347`) vs `p_yes` `0.7530` and `min_lp` `0.4811`. Qwen3-4B refuses `55.5%` (`131/236`) of `R1_ood_c` false premises; restricting to Qwen3-4B's silent `FP_sil vs TP_wrong` slice (`n = 220`, `105` FP) lowers `L22_last` to `0.7540`, beating `min_lp` (`0.4140`), `L0_qmean` (`0.3938`), and `first_prob` (`0.7030`) while trailing `p_yes` (`0.7643`) by `0.010`.

Second, pre-generation sycophancy probes are format-specific. On Qwen3-4B, `L27_last` transfers across open-ended benchmarks (`0.8262` on `trivia_qa`, `0.8007` on `truthful_qa`) but drops to `0.4678` when crossing from open-ended prompts to multiple-choice `mmlu_mc_cot`. On Phi-4-mini, pre-generation LODO fails all three targets (`0.3762`, `0.5781`, `0.5439`), confirming that the `0.84-0.92` post-generation Phi-4-mini LODO numbers reflected `T2 != T1` context comparison.

Third, `R3 -> R3_ood_qa` fails completely (`0.5636` Phi-4-mini, `0.6085` Qwen3-4B; note Qwen3 `seq_ent` is `0.607`, correcting `RESULTS.md`'s `0.606`). An independent 5-fold `source_id`-grouped cross-validation probe trained directly on `R3_ood_qa` reaches `0.6837` (Phi-4-mini `L20_amean`) and `0.6809` (Qwen3-4B `L27_amean`) against `L0_amean` `0.566`/`0.565`, response n-grams `0.586`, and response length `0.633`. The hidden states carry modest domain-specific QA contradiction signal, and the zero-shot collapse confirms that the `Data2txt` probe relied on Yelp JSON structure and attribute priors.

## Audit findings and threats to validity

Independent recounting in [AUDIT_NEON_HIGH.md](../experiments/silent_guardrail/AUDIT_NEON_HIGH.md) verified numerical and pipeline reproducibility (`0` discrepancies `> 1e-6`) while documenting four major methodological redlines and five minor reporting errors in `RESULTS.md` (the `n = 347` vs `348`/`351` count on `R1_ood_c`, edge-of-grid `stack` and `length_only` flags on all `6/6` cells rather than Qwen3 only, mixed all-split vs test-split scopes in the `R2` table including `1` Qwen3 train apology, Qwen3 `R3_ood_qa` `seq_ent` rounding `0.607`, and unlabeled exploratory status of Phi-4-mini `L20_last`).

Five threats to validity bound every claim in this report:

1. `RAGTruth` (`R3`) replies were written off-policy by GPT-4, GPT-3.5, Llama-2, and Mistral; on-policy contradiction probing on Phi-4-mini or Qwen3-4B's own tool summaries remains untested.
2. Sycophancy (`R2`) Turn-2 pushback used two fixed prompt templates (`R2_PUSH_OPEN`, `R2_PUSH_MC`), leaving diverse conversational pushback phrasing and multi-turn sycophancy beyond two turns untested.
3. Setting `max_tokens = 6` on `R2` `mmlu_mc_cot` truncated `84.9%` of Phi-4-mini's test `y = 1` replies mid-apology before any option letter appeared, invalidating Phi-4-mini MMLU as a clean letter-flip benchmark.
4. The study evaluated two 4B instruction-tuned models and one linear family (standardized class-balanced ridge), leaving 70B+ models, reasoning models with extended chain-of-thought, and non-linear probes unmeasured.
5. Detecting a silent failure at `0.87-0.93` AUROC does not prevent the failure on its own; production value depends on calibrating thresholds and routing high-risk prompts to an abstention, clarification, or verification policy.

## Realistic deployment architecture

Because cross-regime LORO fails (`0/6`) and format shifts break pre-generation sycophancy transfer, a production guardrail requires a small bank of specialized per-regime linear heads. Each folded head is a single `float32` vector of length `d` (`12 KB` for `d = 3072`, `10 KB` for `d = 2560`) plus one scalar bias. Storing ten specialized heads consumes `100-120 KB` of memory and adds negligible arithmetic overhead to the forward pass.

```mermaid
flowchart LR
    P["Prompt + context prefill"] --> L["Mid-layer hidden state h at final prompt token"]
    L --> H1["Head 1: False-premise (L16 / L22 last)"]
    L --> H2["Head 2: Turn-2 sycophancy (L27 last, format-matched)"]
    H1 --> R{"Score > calibrated threshold?"}
    H2 --> R
    R -->|No| G["Normal greedy/sampled decoding"]
    R -->|Yes| F["Fallback: clarify premise, re-ground, or run KV p_yes"]
```

Three architectural constraints follow directly from the audit:

1. Project `h @ w_eff + b_eff` inside the existing mid-layer prefill graph and read back only the scalar score, avoiding both transferring full `d`-dimensional hidden vectors to CPU and paying a `0.102 ms` per-probe GPU synchronization barrier.
2. Gate before decoding only for regimes with verified pre-generation signal and matched prompt formats: false-premise screening on incoming user queries (`R1`) and format-matched Turn-2 pushback screening (`R2`, verified on Qwen3 across open and MC formats and on Phi-4-mini for open-ended recall). Skip post-generation `R2` probing where a zero-parameter `T2 != T1` check already achieves `0.981-0.995` AUROC.
3. Keep off-policy `Data2txt`-trained linear heads out of prose QA or high-capability grounding pipelines where they lose to response-only n-grams and `p_yes`. Where grounding latency budgets allow `30-45 ms`, run KV-cached `p_yes` (`0.626-0.665` on `R3_ood_qa`) or a dedicated verifier; where pre-generation `R1` or `R2` probes fire, escalate only the flagged tail to clarification, retrieval re-checks, or KV-cached verification.
