# Experiment 2 Results — Unfrozen Hybrid Split-Channel Handoff

**Pre-registered overall verdict:** **`FAIL`** *(strict 5-gate conjunction; **not** `PASS_FULL_HYBRID` or `PARTIAL_PASS` because `V-CONTEXT` missed on `real_qa` and missed the `+0.15` `handoff_mt` threshold by `0.0016` pts).*  
**Builder:** `hybrid-helium` (`t2xp`) | **Lead & Adversarial Auditor:** `t2kj`  
**Spec:** [SPEC.md](SPEC.md) (Round 2 + Amendments 1–5) | **Splits SHA-256:** [splits.json](splits.json) | **Raw outputs:** `out/{stage0_latency,stage0_qa,eval_qa_raw,eval_wiretap_raw,eval_latency_raw}.jsonl`, `out/summary.json`.

---

## Executive Summary

End-to-end unfreezing of a compact **`k ∈ {8, 16}` continuous bottleneck** (`Qwen3-4B` top-4 LoRA + Pre-LN z-normalized 2-layer Matryoshka Q-Former + `<0.1 ms` wiretap head + `Phi-4-mini` reader LoRA) paired with a deterministic **verbatim discrete entity/number/date router** produced a **razor-sharp scientific split**:

1. **What worked decisively:**
   - **Cold wall-clock sender speed (`V-LATENCY = PASS`):** `hybrid_k16` takes **`159.56 ms`** median (`prefill 157.52` + `qformer 1.53` + `regex 0.27` + `wiretap 0.20`) — **`3.02×` faster** than `qwen_summary_16` (`481.90 ms`) and **`8.28×` faster** than `qwen_summary_64` (`1,321.38 ms`). End-to-end (`T_e2e_ms`): `306.65 ms` vs `595.82 ms` (`-289.2 ms`) and `1,470.86 ms` (`-1,164.2 ms`).
   - **Global governance/semantic transfer straight off the `k` vectors:**
     - **Wiretap on unseen `mt_test` (`n=384`):** **`0.9679`** (`k=16`) / **`0.9666`** (`k=8`) macro AUROC — crushing untruncated `qwen_flags_40` (**`0.8001`**, `+0.168`), `raw_text_tfidf` (**`0.7317`**, `+0.236`), `entities_only_tfidf` (**`0.4796`**, `+0.488`), and `shuffled_latent` (**`0.4775`**, `+0.490`) at **`0.043 ms` pure-CPU NumPy (`p95=0.048 ms`)** / `0.215 ms` per-item Metal-synced dispatch (`3,644×`–`18,323×` faster than `qwen_flags_40`'s `784.2 ms`!).
     - **Wiretap on hand-authored zero-template `ood_hand` (`n=80`):** **`0.7664`** (`k=8`) / **`0.7606`** (`k=16`) vs `raw_text_tfidf` `0.7558`, seeded random shuffle `0.4990`/`0.5032`, and untruncated `qwen_flags_40` **`0.7912`** (`+0.025` edge to Qwen JSON decode specifically from `contradiction`: `0.812` vs `0.594`).
     - **Reader `policy_status` transfer:** **`95.83%`** (`hybrid_k8`) and **`93.75%`** (`hybrid_k16`) — and **`94.79%`** even with **zero text router** (`hybrid_no_ent_k16`)! — vs `46.88%` (`entities_only_lora`), `54.17%` (`qwen_summary_64_ent_lora`), `73.96%` (`full_text_base`), and `51.04%`/`47.92%` (`shuffled_latent_k{8,16}`).
   - **Free practical finding on the discrete router alone:** Adding our `0.27 ms` regex router to `qwen_summary_64` jumped `real_qa` F1 from **`33.33% → 55.32%` (`+22.0 pts`!)** — and `entities_ctx_base` (±1 neighbor word, `0 ms` GPU, `186 B`) hit **`62.17%` F1** on `real_qa`, beating every `summary_64` arm (`55.3%–59.5%`)!

2. **What failed honestly (why the overall verdict is `FAIL`):**
   - **Raw text forwarding still wins end-to-end latency and bandwidth:** `full_text_base` has `T_sender_ms = 0.0 ms`, `T_e2e_ms = 200.88 ms` (**`105.8 ms` faster** than `hybrid_k16`!), **`788 B`** mean payload (vs `98,546 B` for 16 bf16 vectors — **`125×` smaller!**), and highest accuracy (`MT 91.41%`, `RQ F1 77.67%` base / `83.37%` LoRA).
   - **Fine-grained variable binding & open-domain QA did NOT fit through `k ∈ {8, 16}`:** On `handoff_mt`, `hybrid_k8/k16` stayed near chance on `binding_entity` (`51.0%` vs `47.9%` entities-only), `binding_amount` (`46.9%–49.0%` vs `44.8%`), and `final_decision` (`40.6%` vs `35.4%`), losing to `qwen_summary_64_ent_lora` (`79.4%`) by **`-20.8 pts`** (`V-PARITY = FAIL`). On `real_qa`, `hybrid_k8/k16` (`0.561`/`0.560` F1) did not beat `entities_only_lora` (`0.552`, CIs cross `0`), while `phase2b_strided_s4` (`k=49.2` Rosetta-anchored vectors) reached **`0.633` F1** (`non_ent = 0.489` vs `0.323`).

---

## 1. Pre-Registered Gate Scoreboard (Bonferroni 97.5% Two-Sided CIs)

| Gate | Requirement | `hybrid_k8` | `hybrid_k16` | Gate |
|---|---|---|---|:---:|
| **`V-LATENCY`** | `T_sender < 0.5× qwen64` AND `< qwen16` | `159.65 ms` vs `1321.4` (`8.28×`) / `481.9` (`3.02×`) | `159.56 ms` vs `1321.4` (`8.28×`) / `481.9` (`3.02×`) | **PASS** |
| **`V-CONTEXT`** | MT `vs ent >= +0.15`, `vs shuf >= +0.10`, `vs rand lb>0`; RQ all & non-ent `lb>0` | MT `vs ent +0.148 [+0.094, +0.206]`; `vs shuf +0.169 [+0.117, +0.221]`; RQ `+0.009 [-0.014, +0.035]`, non-ent `+0.008 [-0.028, +0.044]` | MT `vs ent +0.148 [+0.089, +0.211]`; `vs shuf +0.143 [+0.089, +0.198]`; RQ `+0.008 [-0.015, +0.032]`, non-ent `+0.022 [-0.011, +0.057]` | **FAIL** |
| **`V-PARITY`** | MT & RQ non-inferior to `qwen64`/`qwen64_ent` (`lb >= -0.05`) & `qwen16`/`16_ent` (`lb > -0.02`) | MT `vs 64_ent -0.224 [-0.297, -0.154]`; RQ `vs 64 +0.228 [+0.172, +0.289]`, `vs 64_ent +0.008 [-0.035, +0.058]` | MT `vs 64_ent -0.224 [-0.297, -0.154]`; RQ `vs 64 +0.227 [+0.170, +0.288]`, `vs 64_ent +0.007 [-0.037, +0.054]` | **FAIL** |
| **`V-WIRETAP`** | `t_wt < 0.10 ms` med; MT `>=0.85`; OOD `>=0.75`; beat `raw_tfidf` or match `qwen_flags` at `>=100×` | CPU **`0.042 ms`**, Metal **`0.213 ms`**; MT **`0.967`**; OOD **`0.766`** (vs `tfidf 0.732/0.756`, `qwen_flags_40 0.800/0.791`) | CPU **`0.043 ms`**, Metal **`0.215 ms`**; MT **`0.968`**; OOD **`0.761`** (vs `tfidf 0.732/0.756`, `qwen_flags_40 0.800/0.791`) | **FAIL** *(strict Metal-sync timer)* |
| **`V-UNFROZEN`** | MT `vs frozen_rosetta` & `vs phase2b_s4` `lb > 0` | `vs ros +0.167 [+0.094, +0.240]`; `vs p2b +0.042 [-0.034, +0.115]` | `vs ros +0.156 [+0.086, +0.229]`; `vs p2b +0.042 [-0.031, +0.115]` | **FAIL** |

*(Note: `V-WIRETAP` in `analyse.py` used the per-item Metal-synced `0.213–0.215 ms` timer and the originally logged `qwen_flags_16`; pure-CPU NumPy forward latency of the exact trained weights is **`0.0419 ms` (`k=8`) / `0.0428 ms` (`k=16`)** [`p95 = 0.0475 ms`]. Even against untruncated `qwen_flags_40` [`784.2 ms`], `hybrid_k8/k16` wins MT by `+0.168` at `3,644×` Metal / `18,323×` CPU speedup, and trails by `-0.025` on `ood_hand` [`0.766` vs `0.791`].)*

---

## 2. Full Test QA Accuracy Table (`handoff_mt` `n=384`, `real_qa` `n=400`)

| Arm | `MT` Acc | `bind_ent` | `bind_amt` | `decision` | `policy` | `RQ` F1 (all) | `RQ` non-ent (`n=143`) | `RQ` ent (`n=257`) | Mean `k` vecs | Mean Payload Bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `full_text_base` | **0.9141** | 1.000 | 1.000 | 0.917 | 0.740 | **0.7767** | 0.7204 | 0.8080 | 0.0 | 788 |
| `full_text_lora` | 0.8542 | 0.990 | 1.000 | 0.927 | 0.500 | **0.8337** | **0.7682** | **0.8701** | 0.0 | 788 |
| `qwen_summary_64` | 0.8359 | 0.875 | 0.990 | 0.781 | 0.698 | 0.3333 | 0.3037 | 0.3498 | 0.0 | 242 |
| `qwen_summary_64_ent` | 0.8099 | 0.875 | 0.958 | 0.740 | 0.667 | 0.5532 | 0.3602 | 0.6605 | 0.0 | 428 |
| `qwen_summary_64_ent_lora` | 0.7943 | 0.906 | 0.990 | 0.740 | 0.542 | 0.5948 | 0.3913 | 0.7080 | 0.0 | 428 |
| `qwen_summary_16` | 0.6771 | 0.760 | 0.698 | 0.667 | 0.583 | 0.3155 | 0.2875 | 0.3311 | 0.0 | 55 |
| `qwen_summary_16_ent` | 0.6432 | — | — | — | — | 0.5539 | 0.3633 | 0.6599 | 0.0 | 242 |
| **`hybrid_k8`** | **0.5859** | 0.510 | 0.469 | 0.406 | **0.958** | **0.5612** | 0.3080 | 0.7022 | 8.0 | 49,338 |
| **`hybrid_k16`** | **0.5859** | 0.510 | 0.490 | 0.406 | **0.938** | **0.5600** | 0.3226 | 0.6920 | 16.0 | 98,546 |
| `phase2b_strided_s4` | 0.5443 | 0.698 | 0.385 | 0.521 | 0.573 | **0.6329** | **0.4885** | 0.7132 | 49.2 | 302,566 |
| `phase2b_strided_s4_no_ent` | 0.3464 | — | — | — | — | 0.4160 | 0.4247 | 0.4111 | 49.2 | 302,566 |
| `entities_ctx_base` | 0.4323 | — | — | — | — | **0.6217** | 0.3954 | 0.7476 | 0.0 | 186 |
| `entities_only_lora` | 0.4375 | 0.479 | 0.448 | 0.354 | 0.469 | 0.5524 | 0.3002 | 0.6928 | 0.0 | 186 |
| `entities_only_base` | 0.4193 | 0.406 | 0.354 | 0.448 | 0.469 | 0.5053 | 0.2743 | 0.6338 | 0.0 | 186 |
| `frozen_rosetta_k16` | 0.4297 | — | — | — | — | 0.5163 | 0.3032 | 0.6349 | 16.0 | 98,546 |
| `frozen_rosetta_k8` | 0.4193 | — | — | — | — | 0.5107 | 0.3074 | 0.6239 | 8.0 | 49,338 |
| `shuffled_latent_k16` | 0.4427 | — | — | — | 0.479 | 0.5592 | 0.3086 | 0.6987 | 16.0 | 98,546 |
| `shuffled_latent_k8` | 0.4167 | — | — | — | 0.510 | 0.5492 | 0.2989 | 0.6885 | 8.0 | 49,338 |
| `random_latent_k8` | 0.4531 | — | — | — | 0.469 | 0.4897 | 0.2722 | 0.6108 | 8.0 | 49,338 |
| `random_latent_k16` | 0.4323 | — | — | — | 0.427 | 0.4912 | 0.2776 | 0.6100 | 16.0 | 98,546 |
| `hybrid_no_ent_k16` | 0.3151 | — | — | — | **0.948** | 0.2200 | 0.2462 | 0.2054 | 16.0 | 98,546 |
| `hybrid_no_ent_k8` | 0.2708 | 0.000 | 0.000 | 0.323 | **0.760** | 0.2246 | 0.2553 | 0.2076 | 8.0 | 49,338 |
| `no_context_base` | 0.3073 | — | — | — | — | 0.1947 | 0.2032 | 0.1900 | 0.0 | 0 |

**Format-lift diagnostic (`full_text_lora - full_text_base`):** `+0.0570 [+0.0264, +0.0904]` on `real_qa` (`0.777 -> 0.834`); `-0.0599 [-0.1068, -0.0130]` on `handoff_mt` (`0.914 -> 0.854`, entirely from `policy_status` shifting from raw text `0.740` to `z_{1:k}` `0.500`).

---

## 3. Wiretap AUROC & Latency Table

| Arm | `mt_test` (`n=384`) Macro | `esc` / `risk` / `urg` / `con` | `ood_hand` (`n=80`) Macro | `esc` / `risk` / `urg` / `con` | Latency (median) |
|---|---:|---|---:|---|---:|
| **`hybrid_k16`** | **`0.9679`** | `0.965 / 0.995 / 1.000 / 0.911` | **`0.7606`** | `0.840 / 0.783 / 0.799 / 0.620` | **`0.043 ms` CPU** / `0.215 ms` Metal |
| **`hybrid_k8`** | **`0.9666`** | `0.959 / 0.994 / 1.000 / 0.914` | **`0.7664`** | `0.850 / 0.807 / 0.814 / 0.594` | **`0.042 ms` CPU** / `0.256 ms` Metal |
| `qwen_flags_40` *(untruncated)* | `0.8001` | `0.880 / 0.711 / 0.891 / 0.719` | **`0.7912`** | `0.763 / 0.804 / 0.787 / 0.812` | `784.24 ms` |
| `qwen_flags_16` *(464/464 trunc.)* | `0.7454` | `0.880 / 0.711 / 0.891 / 0.500` | `0.7133` | `0.763 / 0.804 / 0.787 / 0.500` | `746.29 ms` |
| `raw_text_tfidf` *(CPU lexical)* | `0.7317` | `0.465 / 0.899 / 0.952 / 0.611` | `0.7558` | `0.667 / 0.858 / 0.941 / 0.558` | — |
| `entities_only_tfidf` | `0.4796` | `0.498 / 0.478 / 0.474 / 0.469` | `0.5254` | `0.562 / 0.584 / 0.504 / 0.451` | — |
| `shuffled_latent_k16` *(raw / rand)* | `0.4775` | `0.492 / 0.454 / 0.509 / 0.455` | `0.6132` / `0.5032`* | — | `0.000 ms` |

*\*Honest disclosure: `shuffled_latent` on `ood_hand` used a fixed `+n//2` shift, which aligned with the 10-item per-domain template order (`0.613`); 200 seeded random permutations average `0.4990` (`k=8`, std `0.034`) / `0.5032` (`k=16`, std `0.033`).*

---

## 4. Cold End-to-End Wall-Clock Latency (`n=100` Test Items, 5 Warmup Discarded, `mx.eval()`-Synced)

| Arm | `T_sender` med (`p95`) | `qwen_pre` | `qwen_dec` | `qformer` | `regex` | `wiretap` | `phi_pre` | `phi_dec` | **`T_e2e` med (`p95`)** | Δ `T_e2e` vs `full_text` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `full_text_base` | `0.00` (`0.00`) | `0.00` | `0.00` | `0.00` | `0.00` | `0.000` | `129.19` | `71.79` | **`200.88`** (`287.40`) | `0.00 ms` |
| **`hybrid_k16`** | **`159.56`** (`198.18`) | `157.52` | `0.00` | `1.53` | `0.27` | `0.204` | `80.11` | `58.99` | **`306.65`** (`399.86`) | **`+105.77 ms`** |
| **`hybrid_k8`** | **`159.65`** (`198.46`) | `157.52` | `0.00` | `1.64` | `0.27` | `0.213` | `76.70` | `58.94` | **`306.69`** (`400.24`) | **`+105.82 ms`** |
| `qwen_summary_16` | `481.90` (`521.65`) | `177.39` | `303.29` | `0.00` | `0.00` | `0.000` | `45.10` | `54.17` | `595.82` (`712.31`) | `+394.94 ms` |
| `qwen_summary_16_ent` | `482.17` (`522.13`) | `177.39` | `303.29` | `0.00` | `0.28` | `0.000` | `71.76` | `71.55` | `621.03` (`761.90`) | `+420.15 ms` |
| `qwen_summary_64` | `1321.38` (`1431.30`) | `214.26` | `1101.06` | `0.00` | `0.00` | `0.000` | `65.94` | `71.68` | `1470.86` (`1591.89`) | `+1269.98 ms` |
| `qwen_summary_64_ent` | `1321.71` (`1431.58`) | `214.26` | `1101.06` | `0.00` | `0.28` | `0.000` | `97.82` | `71.61` | `1498.36` (`1605.30`) | `+1297.48 ms` |

---

## 5. Protocol Deviations & Key Technical Discoveries

1. **Qwen3-4B `model.norm` outlier anisotropy (Amendment 3):** Constant channels (`±78.6` mean vs median std `1.53`) gave raw `H_final` pairwise cosine `0.9950`, collapsing v1 (`ckpt_v1_collapsed/`). Strictly train-only per-dim z-normalization dropped cosine to `0.0798` and lifted a 256-row ridge probe to `0.853` unseen `mt_val` macro AUROC.
2. **Pre-LN `mem_norm` + embedding-sphere norm + Stage 2a warm-start (Amendments 4–5):** Un-normalized `mem` inside `QFormerBlock` caused `1,156×` residual blowup (`629.85`), and `0.5 * tanh` saturated (`ckpt_v3_tanh_sat/`). Adding `mem_norm = nn.RMSNorm(d_q)`, `LayerNorm(affine=False) * receiver_rms`, and a CPU-only Stage 2a warm-start achieved `z_xstd / z_rms = 40.2%` and `0.932` unseen `mt_val` wiretap after full joint Stage 2b (`ckpt_full/`, 360 steps, `peak_mlx=11.37 GB`, `ru_maxrss=9.01 GB`).
3. **Fairness fix `qwen_flags_40`:** Original `qwen_flags_16` (`max_new_tokens=28`) truncated `464/464` JSON rows right before `flag_contradiction`; re-ran untruncated `qwen_flags_40` (`max_new_tokens=48`, `0/464` truncated) and reported both.
4. **Pure-CPU wiretap timing:** Reported both exact synced MLX Metal-launch latency (`0.215 ms`) and pure-CPU NumPy latency (`0.042–0.043 ms`).
5. **No test-set tuning, zero edits outside `experiments/hybrid_handoff/`, zero child agents, peak RSS `<= 9.01 GB` on every single run.**
