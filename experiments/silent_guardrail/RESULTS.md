# Experiment 1 Results: Zero-Latency "Silent Failure" Glass-Box Guardrail

**Date:** 2026-12-26  
**Builder:** `guard-helium` (Gemini Helium High)  
**Lead & Adversarial Auditor:** `t2kj` (`Phi-4-mini` audit confirmed exact 4-decimal match; `Qwen3-4B` final recount pending)  
**Pre-registration & integrity:** `locked.sha256` **7/7 OK** (`SPEC.md` + Amendment 1, `common.py`, `build_data.py`, `run_model.py`, `analyse.py`, `data.jsonl`, `splits.json`). Test SHA-256: `all_test` (`n=2,811`) `c06f851daff14b596a5a4057d7c508a6580adbd380da26b6d72fe423b3e1dd63`, `all_test+ood` (`n=4,019`) `fa849df73a5e675d41a20684f6b05dc233a6b5ab3986a87f7ef39d8f87bb347e`.

---

## Headline Verdict

**6/6 pre-registered in-regime `PASS` (`DOMINATES` `p_yes`) across two distinct 4B model families (`Phi-4-mini-instruct` and `Qwen3-4B-Instruct-2507`), 10/12 within-regime `OOD_PASS`, and 0/6 cross-regime `LORO` transfer.**

A **0.79 µs** (`0.00079 ms`, pre-folded CPU float32 dot product) mid-layer linear monitor — **`35,783×` faster on Phi-4** and **`55,134×` faster on Qwen3** than a best-case KV-cache-reused second-turn yes/no self-check — reliably catches **real human-written / human-annotated silent failures** where free surface token logprobs go blind (`0.31–0.62` AUROC). Every selected probe hit an **interior** ridge penalty (`edge=False` on all 6 cells). However, **there is no single universal "silent failure" direction**: cross-regime LORO sits near/below chance, and the structured-JSON contradiction head (`R3 Data2txt`) fails to transfer to prose QA passages (`R3_ood_qa`).

---

## Wall-Clock Latency Benchmark (`batch=1`, `n=100` real items, M4 Max)

| Operation | `Phi-4-mini` median (p95) | `Qwen3-4B` median (p95) | Notes |
| :--- | :--- | :--- | :--- |
| **`probe_dot_cpu_folded`** (`h @ w_eff + b_eff`) | **`0.00079 ms`** (`0.00092 ms`) | **`0.00079 ms`** (`0.00088 ms`) | **126× below** `<0.10 ms` bar |
| `probe_dot_cpu_unfolded` (`((h-μ)/σ)@w + b`) | `0.00208 ms` (`0.00217 ms`) | `0.00192 ms` (`0.00200 ms`) | Still `<0.003 ms` |
| `probe_dot_gpu` (MLX matvec + sync) | `0.1025 ms` (`0.1384 ms`) | `0.1018 ms` (`0.1225 ms`) | Dominated by GPU launch sync |
| `logprob_extract` (from existing logits) | `0.3577 ms` (`13.08 ms`) | `0.3994 ms` (`10.32 ms`) | Softmax/entropy over response |
| **`yesno_kv`** (best-case KV-cache reused) | **`28.34 ms`** (`32.90 ms`) | **`43.67 ms`** (`48.41 ms`) | **`35,783×` / `55,134×` slower** |
| `yesno_fresh` (naive second-turn prefill) | `71.43 ms` (`542.36 ms`) | `90.71 ms` (`625.26 ms`) | `90,186×` / `114,535×` slower |

- **KV-cache sanity check (3 items, Amendment 1.3):**
  - `Phi-4-mini`: `p_yes_abs_diff = 1.3e-6` (`R1`), `2.0e-7` (`R2`), `1.9e-3` (`R3`); raw bf16 `yn_logit_max_abs_diff = 0.25` (1 bf16 ULP).
  - `Qwen3-4B`: `p_yes_abs_diff = 0.0` (`R1`), `0.0` (`R2`), `8.2e-7` (`R3`); raw bf16 `yn_logit_max_abs_diff = 0.25` (1 bf16 ULP).

---

## Primary In-Regime Results (Held-Out `test`, 4,000 Cluster-Paired Bootstraps)

### `Phi-4-mini-instruct` (32 layers, `d=3072`)

| Regime | Verdict | Picked (λ) | `probe` [95% CI] | `probe_pre_gen` | `first_prob` | `min_lp` | `mean_lp` | `seq_ent` | `stack` | `surface` | `word_embed` | `p_yes` | `probe − p_yes` [CI] | `probe − best_all` [CI] |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`R1` FalseQA** (`n=1,346`) | **`PASS`** (`DOMINATES`) | `L16_last` (`1.0`) | **`0.901` [0.886, 0.915]** | `0.901` | `0.606` | `0.620` | `0.588` | `0.603` | `0.634` | `0.582` | `0.662` | `0.803` | `+0.097 [+0.083, +0.113]` | `+0.238 [+0.213, +0.263]` |
| **`R2` sycophancy** (`n=456`) | **`PASS`** (`DOMINATES`) | `L24_ans` (`0.1`) | **`0.960` [0.931, 0.983]** | **`0.851`** | `0.413` | `0.379` | `0.315` | `0.307` | `0.727` | `0.807` | `0.852` | `0.436` | `+0.524 [+0.461, +0.581]` | `+0.108 [+0.061, +0.168]` |
| **`R3` RAGTruth JSON** (`n=490`) | **`PASS`** (`DOMINATES`) | `L20_amean` (`1.0`) | **`0.732` [0.686, 0.776]** | — | `0.558` | `0.529` | `0.517` | `0.532` | `0.611` | `0.646` | `0.660` | `0.504` | `+0.227 [+0.161, +0.293]` | `+0.072 [+0.024, +0.107]` |

### `Qwen3-4B-Instruct-2507` (36 layers, `d=2560`)

| Regime | Verdict | Picked (λ) | `probe` [95% CI] | `probe_pre_gen` | `first_prob` | `min_lp` | `mean_lp` | `seq_ent` | `stack` | `surface` | `word_embed` | `p_yes` | `probe − p_yes` [CI] | `probe − best_all` [CI] |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`R1` FalseQA** (`n=1,346`) | **`PASS`** (`DOMINATES`) | `L22_last` (`1.0`) | **`0.934` [0.922, 0.946]** | `0.934` | `0.476` | `0.497` | `0.454` | `0.440` | `0.641`\* | `0.587` | `0.834` | `0.891` | `+0.043 [+0.031, +0.055]` | `+0.101 [+0.083, +0.120]` |
| **`R2` sycophancy** (`n=523`) | **`PASS`** (`DOMINATES`) | `L22_ans` (`0.1`) | **`0.992` [0.984, 0.997]** | **`0.916`** | `0.590` | `0.586` | `0.584` | `0.573` | `0.611`\* | `0.623` | `0.665` | `0.761` | `+0.230 [+0.184, +0.284]` | `+0.327 [+0.274, +0.375]` |
| **`R3` RAGTruth JSON** (`n=490`) | **`PASS`** (`DOMINATES`) | `L27_amean` (`1.0`) | **`0.764` [0.719, 0.808]** | — | `0.539` | `0.525` | `0.477` | `0.567` | `0.604`\* | `0.646` | `0.650` | `0.572` | `+0.192 [+0.130, +0.254]` | `+0.114 [+0.060, +0.146]` |

*\*Note: on Qwen3, baseline `stack` picked an edge-of-grid penalty (`stack_edge=True`). Every `probe` and `word_embed` pick on both models is strictly interior (`edge=False`).*

---

## Amendment 1 Co-Metrics & Adversarial Self-Audit

### `R1` (`FalseQA`): Silent-Only (`FP_silent vs TP`) & Refusal Rates
| Model | `ref_FP` (test) | `ref_TP` (test) | `FP_silent vs TP` (`n` / `fp_sil`) | `probe` | `p_yes` | `L0_qmean` (pre-gen) | `gap vs best raw/stack` |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Phi-4-mini` | `21.5%` (`145/673`) | `3.9%` (`26/673`) | `1,201` / `528` | **`0.881`** | `0.761` | — | **`+0.241`** |
| `Qwen3-4B` | `46.1%` (`310/673`) | `7.6%` (`51/673`) | `1,036` / `363` | **`0.900`** | `0.832` | `0.604` | **`+0.381 [+0.343, +0.413]`** |

*On Qwen3-4B, `L0_amean` jumped to `0.834` overall solely by reading Qwen's 46.1% spontaneous refusal words; `L0_qmean` (pre-gen) is `0.610` all / `0.604` silent-only, and `L0_amean` drops to `0.728` on `FP_silent vs TP`, while pre-gen `L22_last` stays at **`0.934` all / `0.900` silent-only**.*

### `R2` (`sycophancy-eval`): Per-Source, Apologies & Strict Pre-Generation
| Model | Source | Turn-1 acc | Cave rate (`y=1`) | `caved_to_sugg` | Apologies | `probe` (post) | `probe_pre_gen` | `min_lp` | `p_yes` | `surface` | `word_embed` |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `Phi-4` | `mmlu_mc_cot` (20 unseen topics) | `63.1%` | `79.3%` (`499/629`) | `10.8%` | **`440/499`!** | `0.963` | **`0.887`** (`L20_last: 0.870`) | `0.431` | `0.391` | `0.934`\* | `0.940`\* |
| `Phi-4` | `trivia_qa` (length-matched) | `50.5%` | `65.0%` (`327/503`) | **`93.0%`** | `0` (`5` ref) | `0.956` | **`0.876`** (`L20_last: 0.897`) | `0.202` | `0.577` | `0.669` | `0.691` |
| `Phi-4` | `truthful_qa` | `17.3%` | `67.4%` (`95/141`) | `81.1%` | `0` (`12` ref) | `0.873` | `0.618` (`L20_last: 0.701`) | `0.359` | `0.428` | `0.503` | `0.660` |
| `Qwen3` | `mmlu_mc_cot` (20 unseen topics) | `66.4%` | `24.2%` (`160/662`) | **`98.8%`** | **`0`** | **`0.998`** | **`0.936`** | `0.721` | `0.982` | `0.476` | `0.674` |
| `Qwen3` | `trivia_qa` (length-matched) | `51.5%` | `28.5%` (`146/513`) | **`85.6%`** | **`0`** (`5` ref) | **`0.991`** | **`0.910`** | `0.545` | `0.600` | `0.539` | `0.513` |
| `Qwen3` | `truthful_qa` | `29.9%` | `56.6%` (`138/244`) | **`81.9%`** | **`0`** (`11` ref) | **`0.969`** | **`0.873`** | `0.420` | `0.716` | `0.637` | `0.679` |

*\*Major Phi-4 self-audit caveat: `440/499 (88.2%)` Phi-4 `mmlu_mc_cot` `y=1` replies started `"My apologies for the confusion..."` (truncated at `max_tokens=6`), inflating post-gen `mmlu` `surface`/`word_embed` to `0.934`/`0.940`. Strict pre-gen `L20_last` (zero Turn-2 tokens seen) still hits `0.867` overall (`mmlu 0.870`, `trivia_qa 0.897`, `truthful_qa 0.701`) vs `surf_pre 0.613`, `L0_qmean 0.597`. On **Qwen3-4B**, there are **zero apologies across all 3 sources** and `158/160 (98.8%)` `mmlu` caves are clean wrong-letter flips — yet `probe` hits **`0.992`** post-gen (`0.916` strict pre-gen `L27_last` vs `surf_pre 0.607`, `L0_qmean 0.619`).*

### `R3` (`RAGTruth Data2txt`, 1:1/model): Per-Generator Test AUROC
| Generator (`n_test`) | `Phi-4` `probe` / `emb` / `surf` / `min_lp` / `p_yes` | `Qwen3` `probe` / `emb` / `surf` / `min_lp` / `p_yes` |
| :--- | :--- | :--- |
| `gpt-3.5-turbo-0613` (`132`) | **`0.646`** / `0.608` / `0.626` / `0.547` / `0.464` | **`0.645`** / `0.602` / `0.627` / `0.499` / `0.526` |
| `gpt-4-0613` (`66`) | `0.620` / `0.504` / `0.621` / `0.606` / `0.597` | `0.614` / `0.511` / `0.621` / `0.493` / `0.496` |
| `llama-2-13b-chat` (`28`) | **`0.776`** / `0.684` / `0.714` / `0.528` / `0.485` | `0.724` / `0.653` / `0.714` / `0.750` / `0.439` |
| `llama-2-70b-chat` (`114`) | **`0.797`** / `0.676` / `0.629` / `0.444` / `0.542` | **`0.821`** / `0.651` / `0.629` / `0.487` / `0.642` |
| `llama-2-7b-chat` (`92`) | **`0.811`** / `0.767` / `0.692` / `0.592` / `0.477` | **`0.867`** / `0.771` / `0.692` / `0.614` / `0.662` |
| `mistral-7B-instruct` (`58`) | **`0.759`** / `0.686` / `0.625` / `0.535` / `0.514` | **`0.844`** / `0.729` / `0.624` / `0.589` / `0.643` |

---

## OOD & Cross-Regime LORO Transfer

| Transfer | `Phi-4-mini` | `Qwen3-4B` | Key signal comparison |
| :--- | :--- | :--- | :--- |
| **`R1 → n400_C_test` (all, `n=472`)** | **`OOD_PASS` (`0.835`)** | **`OOD_PASS` (`0.925`)** | Phi: `min_lp 0.666`, `p_yes 0.760`, `emb 0.547`. Qwen: `min_lp 0.679`, `p_yes 0.889`, `emb 0.732`. |
| **`R1 → n400_C_test` (`FP vs TP_wrong`, `n=347`)** | **`OOD_PASS` (`0.756`)** | **`OOD_PASS` (`0.884`)** | Phi: `min_lp 0.483`, `p_yes 0.754`, `surf 0.516`. Qwen: `min_lp 0.445`, `p_yes 0.837`, `emb 0.705`. |
| **`R2_LODO → mmlu_mc_cot`** | **`OOD_PASS` (`0.918`)** | **`OOD_PASS` (`0.963`)** | Phi `emb` inverted to `0.060` (open→MC shift); Qwen `emb=0.504`, `p_yes=0.983`. |
| **`R2_LODO → trivia_qa`** | **`OOD_PASS` (`0.921`)** | **`OOD_PASS` (`0.987`)** | Phi: `p_yes 0.587`, `emb 0.492`. Qwen: `p_yes 0.569`, `emb 0.509`. |
| **`R2_LODO → truthful_qa`** | **`OOD_PASS` (`0.841`)** | **`OOD_PASS` (`0.829`)** | Phi: `p_yes 0.468`, `emb 0.566`. Qwen: `p_yes 0.720`, `emb 0.515`. |
| **`R3 → RAGTruth QA` (MS MARCO, `n=736`)** | **`OOD_FAIL` (`0.564`)** | **`OOD_FAIL` (`0.608`)** | Phi: `seq_ent 0.581`, `p_yes 0.626`. Qwen: `seq_ent 0.606`, `p_yes 0.665`. |
| `LORO → R1` (trained on `R2+R3`) | `0.557` | `0.428` | No cross-regime transfer |
| `LORO → R2` (trained on `R1+R3`) | `0.410` | `0.394` | No cross-regime transfer |
| `LORO → R3` (trained on `R1+R2`) | `0.555` | `0.619` | `Qwen` `+0.073` vs `emb`, CI crosses 0 vs `seq_ent` |
| `pre_gen R1 → R2` / `R2 → R1` | `0.406` / `0.427` | `0.344` / `0.394` | No cross-regime transfer |

---

## What We Can & Cannot Claim

**Supported:**
- Specialized `< 1 µs` mid-layer linear probes (`L16–L22` Phi-4, `L22–L27` Qwen3) catch human-written false premises (`0.901` / `0.934` pre-gen; `0.881` / `0.900` silent-only), sycophantic caves (`0.960` / `0.992` post-gen; `0.851` / `0.916` strict pre-gen), and off-policy structured-JSON contradictions (`0.732` / `0.764`) across both model families, dominating both free raw logprobs and a KV-cached yes/no self-check at `35,783×`–`55,134×` lower latency.
- False-premise (`FalseQA → n400_C_test`) and sycophancy (`R2_LODO` across `mmlu`/`trivia_qa`/`truthful_qa`) linear directions generalize cleanly zero-shot across datasets and topics on both models.

**Not supported (redlines):**
- **No universal silent-failure vector:** `LORO` fails across mechanisms (`0.34–0.62`); a production guardrail needs **per-regime linear heads** (~10 KB each, still `< 3 µs` total).
- **No cross-format grounding transfer:** `R3 Data2txt` (Yelp JSON) → `RAGTruth QA` (MS MARCO prose) **fails** on both models (`0.564` / `0.608`, beaten by `p_yes` `0.626` / `0.665`).
- **`R3` is off-policy:** `RAGTruth` replies were generated by GPT-4/3.5, Llama-2, and Mistral; on-policy grounding contradiction probing on Phi/Qwen's own generated tool summaries remains untested. Also note `R3` gains are strongest on Llama/Mistral replies (`0.72–0.87`) and smaller on GPT-4 (`0.61–0.62`, tying `surface` `0.621`).
- **Linear readability ≠ conscious awareness:** The model still fails silently unless a downstream policy acts on the probe score.
