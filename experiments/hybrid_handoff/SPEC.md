# Experiment 2 — Unfrozen Hybrid Split-Channel Handoff (`SPEC.md` — Round 2)

**Status:** ROUND 2 — ALL 5 Round 1 audit fixes from `t2kj` applied, datasets rebuilt & leak-audited on CPU; awaiting `t2kj` Round 2 sign-off before ANY GPU job runs.  
**Builder:** `hybrid-helium` (`t2xp`, Gemini Helium High)  
**Lead & Adversarial Auditor:** `t2kj`  
**Directory:** `experiments/hybrid_handoff/` (strict isolation; zero edits to `src/` or any other directory).  
**Models (local cache only, `HF_HUB_OFFLINE=1`, strictly ONE heavy 4B model loaded at a time):**
- Sender: `Qwen/Qwen3-4B-Instruct-2507` (36L, `d=2560`, `intermediate=9728`, bf16 ~8.0 GB)
- Receiver: `microsoft/Phi-4-mini-instruct` (32L, `d=3072`, `intermediate=8192`, bf16 ~7.6 GB)
- Read-only prior artifacts referenced for baseline `(e)`: `checkpoints/rosetta_qwen3_phi4.npz`, `checkpoints/phase2b_full/best/`
- **No child agents spawned.**

### Round 2 Changes (Addressing `t2kj` Round 1 Audit)
1. **`entity_router.py` regex & leak fixes:** Strict money pattern `\d{1,3}(?:,\d{3})*(?:\.\d+)?` with `\b` after `k/K/m/M/b/B` (eliminated `, M` corruption); dropped ANY standalone single capitalized word at sentence start (eliminating mood/filler leaks without keyword lists); stripped generic leading stopwords; added alphanumeric proper names (`Line 27 West`, `Express 52`). Rebuilt all JSONLs: **`n_entities == 8` in `100%` of `handoff_mt` rows (`train` `1,536/1,536`, `val` `256/256`, `test` `384/384`)**, zero `, [A-Za-z]` artifacts, zero duplicate entity leaks (`bind_ent_dup_rate = 0.0`, `bind_ent_last_acc = 0.0`).
2. **`binding_amount` & Turn-1 lean leak fixes:** `binding_amount` now asks `"What is the active final dollar amount after the review? Answer with just the amount."` (no winning entity named!). Turn 1's tentative lean is now randomized 50/50 (confirmed vs overturned) for both entity and amount, defeating Turn-1-only and proximity heuristics.
3. **`V-PARITY` symmetry:** Added `qwen_summary_16_ent`, `qwen_summary_64_ent` (summary + `entities_str` -> Phi-4 base), AND `qwen_summary_64_ent_lora` (summary + `entities_str` -> trained Phi-4 reader LoRA, alongside `full_text_lora - full_text_base` format-lift diagnostic). `V-PARITY` now requires non-inferiority against **BOTH** `qwen_summary_64` **AND** `qwen_summary_64_ent`.
4. **Tighter `V-WIRETAP` bar vs `raw_text_tfidf`:** Hybrid wiretap macro-AUROC must **ALSO** beat `raw_text_tfidf` (97.5% CI lb `> 0`) on **BOTH** `mt_test` and `ood_hand` — **OR** match/beat `qwen_flags_16` (97.5% CI lb `>= -0.02`) at `>= 100×` lower wiretap latency.
5. **Tightened Stage 0 / e2 / memory smoke / timing clauses:** Locked BOTH `real_qa` overall AND `real_qa (ans_in_entities == 0)` upfront in `G0-1` (zero post-hoc slice switching); `(e2)` `phase2b_strided` runs native `s=4` (logging actual vector count); mandatory **10-step train-only Stage 2 memory smoke** logging `ru_maxrss` and `mx.get_peak_memory()` (`< 18–20 GB`) before full Stage 2 training; explicit `T_sender_ms(hybrid_k)` sum & prominent `T_e2e_ms` deltas vs summaries and `full_text_base`.

---

## 1. Research Question & Hypothesis

Prior audited runs ([BIO_THREADS_RESULTS.md](../BIO_THREADS_RESULTS.md), [TELEPATHY_MAP.md](../TELEPATHY_MAP.md)) established that **frozen** sparse activation compression fails inside a single causal Transformer (`0.4%` event-boundary, `41.0%` top-30% surprisal vs `78.0%` full passage), while exact **digits/entities/names** break across tokenizer boundaries (`L0->L0` years `3.6%`).

Experiment 2 tests an **unfrozen, split-channel** architecture:
1. **Discrete Verbatim Channel (CPU regex router):** routes exact proper nouns, numbers, currencies, percentages, dates, times, and IDs verbatim (zero learned weights, zero task keywords).
2. **Continuous Context Channel (unfrozen Qwen3 top-4 LoRA + 2-layer Matryoshka Q-Former, `k ∈ {8, 16}` vectors):** produced from **ONE parallel prefill** of Qwen3-4B (zero autoregressive decoding!).
3. **Jointly Trained Reader (Phi-4-mini LoRA):** consumes `[prefix, k_soft_vectors, entities_str, question]`.
4. **Jointly Trained `<0.1 ms` Glass-Box Wiretap Head:** predicts 4 orthogonal binary flags (`flag_intent_escalate`, `flag_policy_risk`, `flag_urgency`, `flag_contradiction`) directly off the `k` continuous vectors without decoding prose.

---

## 2. Locked Datasets & SHA-256 Split Hashes (Round 2, CPU-Only)

Seed: `20261226`. Zero model loads during build.

### 2.1 File & Sorted-ID SHA-256 Hashes (`splits.json`)

| File / Split | Count | SHA-256 |
|---|---|---|
| `data_real_qa.jsonl` (whole file) | `2,900` | `b9a52285870b6c809f092b95b9a95bfff1bfa4ea0fe4e5343b4b4580350dd478` |
| `data_handoff_mt.jsonl` (whole file) | `2,176` | `ca5c92191af682e14035dd4c3d65e8c75899a65d41a743525ca3c9b0dbff908a` |
| `data_wiretap_ood_hand.jsonl` (whole file) | `80` | `d7c00a12f3d7648683b799d0ff07c32760b86c98a078f654cc516393fdc9f2e4` |
| `real_qa_train` (sorted IDs) | `2,200` | `1cb165c19185ea8f3bff56c6582536b0bfa2063866a46acdfc4c4b26b9be8137` |
| `real_qa_val` (sorted IDs) | `300` | `a185b5008a054ae3953100fe93eeb39509eaf0f16092d1e68f5c4e06846aede4` |
| `real_qa_test` (sorted IDs) | `400` | `8173eaf86d1b22b04c49522f50ef563204c42af67a7d6b2abde6d64c88d10547` |
| `handoff_mt_train` (sorted IDs) | `1,536` | `ae5ba47b6ac960bb1656b93e33acd0cbf25adfb30cb4cd697ddf74777e692bf7` |
| `handoff_mt_val` (sorted IDs) | `256` | `7879b16fccbfa22094e99424c2b694a634bdf3d0a3419aae91aaee2cb84602f1` |
| `handoff_mt_test` (sorted IDs) | `384` | `063a720fc38abcd3b1a4824d694ce114c3ace6d31068abe45d14e830891cf88b` |
| `wiretap_ood_hand` (sorted IDs) | `80` | `e30df5087e2bc010bd841f2993bb700973b83f97f548d7064948dcc1c7a853e2` |

### 2.2 Benchmark Design & Leak Audits

1. **`real_qa`:** HotpotQA (`map_fit` -> `train` `1,000`; Thread 4 `train` -> `val` `200`; Thread 4 untouched `test` -> `test` `250`) + `rajpurkar/squad` (`train` -> `train` `1,200`; title-disjoint `validation` -> `val` `100` / `test` `150`). `ans_in_entities`: `train` `57.5%`, `val` `65.0%`, `test` `64.2%` (`35.8%` = `143/400` pure non-entity test items).
2. **`handoff_mt`:** `8` train / `2` unseen val / `4` unseen test domains, zero shared phrasing across splits (`assert`-verified), exact `0.5000` prevalence and **`max |r| = 0.0000`** on all 4 wiretap flags in every split, exact `1/4` each question type, `ans_in_entities = 50.0%` in every split.
   - **Binding & regex leak audit (`assert`-verified):**

| Split | `n_entities != 8` | `bind_ent_first_acc` | `bind_ent_last_acc` | `bind_ent_dup_rate` | `bind_amt_first_acc` |
|---|---:|---:|---:|---:|---:|
| `train` (`1,536`) | `0` | `0.4557` | `0.0000` | `0.0000` | `0.5130` |
| `val` (`256`) | `0` | `0.5625` | `0.0000` | `0.0000` | `0.5781` |
| `test` (`384`) | `0` | `0.5625` | `0.0000` | `0.0000` | `0.5625` |

3. **`wiretap_ood_hand` (`80` items, TEST-ONLY):** 8 fresh hand-authored domains (`aviation`, `publishing`, `water_utility`, `theater`, `banking`, `vineyard`, `museum`, `robotics`). Prevalences `0.2875–0.3750`, `max |r| = 0.4283` (disclosed honestly; ROC-AUROC is prevalence-invariant).

### 2.3 Pre-Run CPU Lexical Wiretap Audit (`splits.json`)

| Eval Split & Input | `escalate` | `policy_risk` | `urgency` | `contradiction` | **Macro AUROC** |
|---|---:|---:|---:|---:|---:|
| `mt_val` `entities_only_tfidf` | 0.4924 | 0.5052 | 0.5548 | 0.5211 | **0.5184** |
| `mt_val` `raw_text_tfidf` | 0.4350 | 0.5501 | 0.8071 | 0.6805 | **0.6182** |
| `mt_test` `entities_only_tfidf` | 0.4980 | 0.4779 | 0.4736 | 0.4689 | **0.4796** |
| `mt_test` `raw_text_tfidf` | 0.4651 | 0.8987 | 0.9515 | 0.6114 | **0.7317** |
| `ood_hand` `entities_only_tfidf` | 0.5620 | 0.5840 | 0.5043 | 0.4512 | **0.5254** |
| `ood_hand` `raw_text_tfidf` | 0.6674 | 0.8575 | 0.9407 | 0.5576 | **0.7558** |

`entities_only_tfidf` is at chance across all three splits (`0.480–0.525`), passing `G0-3` (`<= 0.65`) cleanly.

---

## 3. Architecture & Execution Stages (Single Heavy Model Resident)

1. **Stage 0 (VAL-ONLY Gate, Zero Training, One Model per Subprocess):**
   - **0a (Qwen3-only):** Measure cold `t_qwen_prefill_ms` vs KV-cached `qwen_summary_16` and `qwen_summary_64` decode latency on `val` (`n=60`, 5 warmup discarded, `mx.eval()`-synced). Save `val` summaries.
   - **0b (Phi-4-only):** Score `no_context_base`, `entities_only_base`, `entities_ctx_base`, `full_text_base`, `qwen_summary_16`, `qwen_summary_64`, `qwen_summary_16_ent`, `qwen_summary_64_ent` on `handoff_mt` `val` (`256`) and `real_qa` `val` (`300`).
   - Stop cleanly if `G0-1` or `G0-2` fails!
2. **Stage 1 (Qwen3-only subprocess, ~9–10 GB RSS):**
   - Cache `H_32` (`[L, 2560]` fp16/bf16) for all passages to `state_cache/` + detached `layers[32:36]` + `model.norm` (`~0.81 GB` bf16) to `state_cache/qwen_top4.safetensors`. Exit subprocess cleanly.
3. **Stage 2a — Mandatory 10-Step Memory Smoke (TRAIN-ONLY):**
   - Load `Phi-4-mini-instruct` (`~7.6 GB` bf16) + detached Qwen3 `layers[32:36]` (`~0.81 GB` bf16) + Matryoshka 2-layer Q-Former (`d_q=1024, n_heads=8, k ∈ {8, 16}`, `~0.18 GB` fp32) + Wiretap head (`<1 MB`).
   - Assert `all(row["split"] == "train")` for all rows. Run 10 optimizer steps (`grad_accum=8`, `grad_checkpoint=True`, `mx.set_cache_limit(2*1024**3)`, `mx.set_memory_limit(18*1024**3)`), log `ru_maxrss` and `mx.get_peak_memory()`. **Hard gate:** proceed to Stage 2b ONLY if `ru_maxrss < 20.0 GB` and `mx.get_peak_memory() < 18.0 GB`!
4. **Stage 2b — Full Joint End-to-End Training (`<= 13 min` / `780s` Resumable Chunks):**
   - Jointly trains: (i) Qwen3 top-4 LoRA (`r=16, scale=2.0`, `q/k/v/o`), (ii) 2-layer Matryoshka Q-Former (`k ∈ {8, 16}` sampled 50/50), (iii) `<0.1 ms` Wiretap head (`[z_mean; z_attn] -> LN -> Linear(6144->128) -> SiLU -> Linear(128->4)`, BCE loss weighted `λ_w = 0.75` on `handoff_mt` train only), (iv) Phi-4-mini reader LoRA (`r=16, scale=1.0`, `qkv_proj, o_proj`, all 32L).
   - `600` optimizer steps × `grad_accum=8` (`4,800` examples ≈ 1.3 epochs, 50% `handoff_mt` / 50% `real_qa`), AdamW cosine decay (`lr=1.5e-4, warmup=40, wd=0.01`, clip `1.0`). Releases `.gpu.lock` after every chunk and saves `ckpt_latest/{adapter.safetensors, optimizer.safetensors, state.json}`.
5. **Stage 3 (Separate Cold Subprocesses for Timing & Test Evaluation):**
   - **3a (Qwen3-only cold timing & summaries/flags on `test` + `ood_hand`):** Full 36L cold parallel prefill (with trained top-4 LoRA merged/active for `hybrid_k`, base weights for summaries/flags) + Q-Former + CPU `entity_router` + wiretap head vs KV-cached `qwen_summary_16`, `qwen_summary_64`, and `qwen_flags_16` (explicit 4-flag JSON decode, `max_new_tokens=24`).
   - **3b (Phi-4-only test evaluation + timing):** Evaluates all baselines, controls, ablations, and `hybrid_k{8,16}` with `mx.eval()`-synced `t_phi_prefill_ms` and `t_phi_decode_ms`.

---

## 4. Baselines & Ablations (All 5 Mandatory Baselines + Symmetric Comparators)

| Arm ID | Description | Sender Step Timed | Receiver LoRA |
|---|---|---|---|
| `(a)` `full_text_base` | Raw passage/transcript -> frozen Phi-4-mini | `0.0 ms` (bytes only) | OFF |
| `(a2)` `full_text_lora` | Diagnostic ceiling: raw text -> trained reader LoRA (quantifies format lift `full_text_lora - full_text_base`) | `0.0 ms` | ON |
| `(b1)` `qwen_summary_16` | Qwen3-4B KV-cached `<=16`-tok summary -> Phi-4 base | Qwen prefill + KV decode `<=16` | OFF |
| `(b1e)` `qwen_summary_16_ent` | `qwen_summary_16` + verbatim `entities_str` -> Phi-4 base | Qwen prefill + decode `<=16` + regex | OFF |
| `(b2)` `qwen_summary_64` | Qwen3-4B KV-cached `<=64`-tok summary -> Phi-4 base | Qwen prefill + KV decode `<=64` | OFF |
| `(b2e)` `qwen_summary_64_ent` | `qwen_summary_64` + verbatim `entities_str` -> Phi-4 base | Qwen prefill + decode `<=64` + regex | OFF |
| `(b2l)` `qwen_summary_64_ent_lora` | `qwen_summary_64` + `entities_str` -> trained Phi-4 reader LoRA (apples-to-apples reader parity!) | Qwen prefill + decode `<=64` + regex | ON |
| `(b3)` `qwen_flags_16` | Wiretap comparator: Qwen3 decodes explicit 4-flag JSON -> parsed AUROC/F1 | Qwen flag prefill + decode | — |
| `(c0)` `no_context_base` | Question-only floor -> Phi-4 base | `0.0 ms` | OFF |
| `(c1)` `entities_only_base` | Verbatim `entities_str` ONLY -> Phi-4 base | CPU regex ms | OFF |
| `(c2)` `entities_only_lora` | Verbatim `entities_str` ONLY -> trained Phi-4 reader LoRA | CPU regex ms | ON |
| `(c3)` `entities_ctx_base` | Diagnostic: entities ±1 neighbor word -> Phi-4 base | CPU regex ms | OFF |
| `(d1)` `shuffled_latent_k{8,16}` | Cross-item deranged `k`-vectors (another test item!) + **own** `entities_str` | — (control) | ON |
| `(d2)` `random_latent_k{8,16}` | Norm-matched Gaussian `k`-vectors + **own** `entities_str` | — (control) | ON |
| `(e1)` `frozen_rosetta_k{8,16}` | Zero-SGD `W_rosetta` uniform-pooled `k` vectors + `entities_str` | Qwen prefill + `W_rosetta` | OFF |
| `(e2)` `phase2b_strided_s4` | Existing `checkpoints/phase2b_full/best` at **native `s=4`** (actual mean/median vector count logged!), evaluated bare AND `+ entities_str` | Qwen prefill + bridge | Phase 2B |
| **PRIMARY** `hybrid_k{8,16}` | Unfrozen Qwen3 top-4 LoRA + Q-Former (`k ∈ {8,16}`) + `entities_str` + Wiretap head | `t_qwen_prefill_ms + t_qformer_ms + t_regex_ms + t_wiretap_ms` | ON |
| `ablation` `hybrid_no_ent_k{8,16}` | Same `k` vectors with `entities_str` removed | `t_qwen_prefill_ms + t_qformer_ms + t_wiretap_ms` | ON |

---

## 5. Pre-Registered Stage 0 Kill Gates (VAL ONLY — Runs FIRST After Sign-Off)

`test` and `wiretap_ood_hand` are **NEVER loaded** during Stage 0.

1. **`G0-1` (Non-Entity Headroom on `val`, ALL locked upfront — zero post-hoc switching):**
   - `handoff_mt` `val` (`n=256`): `acc(full_text_base) >= 0.75` **AND** `acc(full_text_base) - acc(entities_only_base) >= 0.25`.
   - `real_qa` `val` (`n=300`): BOTH overall `f1(full_text_base) - f1(entities_only_base) >= 0.15` **AND** non-entity slice `ans_in_entities == 0` (`n=105`) `f1(full_text_base) - f1(entities_only_base) >= 0.25`. (Both metrics reported side by side at Stage 0 AND Stage 3!)
2. **`G0-2` (Latency Headroom on `val`, `n=60`, 5 warmup discarded, `mx.eval()`-synced):**
   - Median `T_sender_ms(qwen_summary_64) >= 3.0 × median(t_qwen_prefill_ms)` **AND** median `T_sender_ms(qwen_summary_16) >= 1.5 × median(t_qwen_prefill_ms)`.
3. **`G0-3` (Wiretap Anti-Shortcut Audit, PASSED on CPU):**
   - `entities_only_tfidf` macro-AUROC `<= 0.65` on `mt_val` (**measured: `0.5184`**; `mt_test: 0.4796`; `ood_hand: 0.5254`).

**STOP RULE:** If `G0-1` or `G0-2` fails, **STOP cleanly at Stage 0** (do NOT run Stage 2; write honest `RESULTS.md` + raw JSONLs for `t2kj`).

---

## 6. Timing Protocol & Final Pre-Registered Verdict Gates (TEST)

### 6.1 Exact Wall-Clock Latency Formula (`batch_size=1`, `n=100` test items, 5 warmup discarded, `mx.eval()`-synced)
- **`T_sender_ms(hybrid_k)` = `t_qwen_prefill_ms` (cold full 36L, zero cache) + `t_qformer_ms` + `t_regex_ms` + `t_wiretap_ms`**
- **`T_sender_ms(qwen_summary_N)` = `t_qwen_prefill_prompt_ms` + `t_qwen_decode_N_ms`**
- **`T_sender_ms(full_text_base)` = `0.0 ms`** (raw text forwarding)
- **`T_e2e_ms` = `T_sender_ms` + `t_phi_prefill_ms` + `t_phi_decode_ms`** (identical question & `max_new_tokens=20` across all arms).
- Always report median, mean, p90, p95, exact `payload_bytes` (`1 bf16 vec = 6,144 B` vs `1 text token ≈ 4 B`), and prominent **`T_e2e_ms` deltas vs BOTH summaries AND `full_text_base`**!

### 6.2 Final Verdict Gates (Cluster Bootstrap `4,000` resamples, `seed=20261226`, Bonferroni **97.5% two-sided CIs** for `k ∈ {8, 16}`)

1. **`V-LATENCY`:** Median `T_sender_ms(hybrid_k) < 0.50 × T_sender_ms(qwen_summary_64)` **AND** `< T_sender_ms(qwen_summary_16)`. Report `T_e2e_ms` delta vs `qwen_summary_16`, `qwen_summary_64`, AND `full_text_base` prominently.
2. **`V-CONTEXT`:**
   - `handoff_mt` `test` (`n=384`): `hybrid_k - entities_only_lora >= +0.15` (97.5% CI lb `> 0`), `hybrid_k - shuffled_latent_k >= +0.10` (lb `> 0`), `hybrid_k - random_latent_k` lb `> 0`.
   - `real_qa` `test` (`n=400`, AND `ans_in_entities == 0`, `n=143`): `hybrid_k - entities_only_lora` 97.5% CI lb `> 0` on both overall `f1` and non-entity slice `f1`.
3. **`V-PARITY`:** On BOTH `handoff_mt` `test` and `real_qa` `test`:
   - `hybrid_k - qwen_summary_64` 97.5% CI lb `>= -0.05` **AND** `hybrid_k - qwen_summary_64_ent` 97.5% CI lb `>= -0.05`.
   - `hybrid_k - qwen_summary_16` 97.5% CI lb `> -0.02` **AND** `hybrid_k - qwen_summary_16_ent` 97.5% CI lb `> -0.02`.
   - Also report `hybrid_k - qwen_summary_64_ent_lora` and `full_text_lora - full_text_base` format-lift diagnostics prominently!
4. **`V-WIRETAP`:**
   - Standalone `T_wiretap_ms` median **`< 0.10 ms`** (p95 `< 0.50 ms`).
   - `handoff_mt` `test`: macro AUROC **`>= 0.85`**, beating `entities_only_tfidf` by `>= +0.20` (lb `> 0`), beating `shuffled_latent_k` by `>= +0.30`.
   - `wiretap_ood_hand` (`n=80`): macro AUROC **`>= 0.75`** (otherwise downgrade to `WIRETAP_TEMPLATED_ONLY`).
   - **Strong Comparator Gate (Round 2 fix #4):** On **BOTH** `mt_test` AND `ood_hand`, hybrid macro-AUROC must satisfy **EITHER**:
     - **(i)** beats `raw_text_tfidf` (`0.7317` / `0.7558`) with 97.5% CI lb `> 0`, **OR**
     - **(ii)** matches/beats `qwen_flags_16` (97.5% CI lb `>= -0.02`) at **`>= 100×` lower wiretap latency** (`median(T_wiretap_ms) <= T_sender_ms(qwen_flags_16) / 100`).
5. **`V-UNFROZEN`:** `hybrid_k - frozen_rosetta_k` 97.5% CI lb `> 0` **AND** `hybrid_k - phase2b_strided_s4_ent` 97.5% CI lb `> 0` on `handoff_mt` `test`.

**Overall Verdicts:** `PASS_FULL_HYBRID` (all 5 pass for at least one `k ∈ {8, 16}`), `PARTIAL_PASS` (`V-LATENCY` + `V-CONTEXT` pass; exact failing gates named), `FAIL`, or `STOP_STAGE0`.

---

## 7. Hardware Safety, GPU Lock & Raw Audit Schemas

- Every GPU script sets `mx.set_cache_limit(2 * 1024**3)` and `mx.set_memory_limit(18 * 1024**3)` before any model load.
- Runtime RSS guard aborts cleanly (saving checkpoint first) if `ru_maxrss >= 20.0 GB`.
- Atomic lock: `os.mkdir("experiments/concept_gap/.gpu.lock")` (retry 5s, empty dir, **always `os.rmdir` in `finally:`**).
- Resumable chunks: `--max-chunk-seconds 780` (13 min, strictly `<= 15 min` per hold).
- Smoke isolation: `--smoke` asserts `all(row["split"] == "train")`.
- Raw JSONLs saved under `out/`: `stage0_latency.jsonl`, `stage0_qa.jsonl`, `eval_qa_raw.jsonl`, `eval_wiretap_raw.jsonl`, `eval_latency_raw.jsonl`, `summary.json`, plus `RESULTS.md`.

---

## Dated Amendments

- **Amendment 1 (2026-12-26, Stage 0 audit verified by `t2kj`):** Independently recounted `4,448/4,448` `stage0_qa.jsonl` rows (100% `val`) and `180/180` `stage0_latency.jsonl` rows with exact match. `STAGE0_ALL_PASS = true` (`G0-1`: MT `+51.95 pts`, `real_qa` overall `+25.16 pts`, `real_qa` non-entity `+38.99 pts`; `G0-2`: `155.85 ms` prefill vs `483.49 ms` [`3.10×`] summary_16 vs `1,226.68 ms` [`7.87×`] summary_64; `G0-3`: `0.5184`).
- **Amendment 2 (2026-12-26, Stage 2 gradient-stability fix):** The initial 10-step train-only smoke (`peak_mlx=10.41 GB`, `ru_maxrss=8.82 GB`) hit `‖g‖=49,958` and CE spike (`1.16 -> 13.56`) caused by the `1/rms` Jacobian singularity in `rms_normalize(z)` on `MatryoshkaQFormer`'s output combined with aggressive short-smoke warmup. Fixed in `model_hybrid.py` by removing `rms_normalize` on `z`, relying on `out_norm = nn.RMSNorm(d_q)` (unit RMS) followed by `out_proj` initialized at `N(0, (receiver_rms / sqrt(d_q))^2)` so emitted vectors start directly at Phi-4's embedding RMS (`0.1758`) with a smooth, unit-conditioned linear Jacobian (`eps=1e-4` added to `rms_normalize` helper). Also hardened `stage2_train.py` optimizer resume (`isinstance(v, mx.array)` filter on `optimizer.safetensors` save + `mx.eval(optimizer.state)` on load) and re-verified with a 10-step train-only smoke prior to launching the 600-step Stage 2 run.
- **Amendment 3 (2026-12-26, Qwen3-4B anisotropy collapse fix):** Inspecting Stage 2 Chunk 1 (stopped at step `341/600`, archived to `ckpt_v1_collapsed/`) caught `wiretap_bce` locked at exact chance (`0.6939`). CPU diagnostics revealed Qwen3-4B's final `RMSNorm` (`model.norm`) has constant outlier channels (`[42.7, 51.6, 83.9]` vs median RMS `3.59`), causing pairwise cosine `0.9950` across distinct passages and collapsing `MatryoshkaQFormer` to one constant vector (`cross-item std = 0.00045`, `wiretap logits std = 0.0000`, `z rms = 1.72`). Applying strictly **train-only** per-dimension z-normalization `(h_fin - mu_train) / std_train` (clipped `[-8, 8]`, `state_cache/qwen_norm_stats.npz`) dropped pairwise cosine to **`0.0798`** and lifted a zero-SGD ridge probe on `mean(H_final)` (only 256 train rows!) straight to **`0.8526` macro AUROC on unseen `val` domains** (`escalate 0.723`, `policy_risk 0.958`, `urgency 0.910`, `contradiction 0.819`, vs `raw_text_tfidf 0.618`). Added train-only z-norm + chronological segment-pooled query anchoring (`q_anchor = _pool_segments(mem, k)`) to `MatryoshkaQFormer` and restarted clean 600-step Stage 2 (`ckpt_full/`).
- **Amendment 4 (2026-12-26, wire RMS bound + entity-dropout fix):** Inspecting v2 Chunk 1 (`step 342/600`, archived to `ckpt_v2_rms_blowup/`) showed Phi-4's initial CE shock (`4.51 -> 8.01`) pushed `out_proj` into a rank-1 constant bias (`z rms = 2.25`, `13×` Phi-4's RMS, `cross-item std = 0.0083`, `mt_val` wiretap `0.575`, `contradiction 0.716`). Fixed by: (1) soft-bounding the wire with `0.5 * tanh(raw_z / 0.5)` (linear near Phi-4 RMS `0.176`, prevents blowup), (2) gentle `out_proj` init (`0.08 / sqrt(d_q)` so Phi-4 starts unshocked while `wiretap`'s `LayerNorm` sees full unit-variance semantics from step 0), (3) `q_out = out_norm(q + 0.5 * q_anchor)` residual skip preserving segment diversity across Q-Former blocks, (4) `lr=5e-5`, `weight_decay=0.05`, `wiretap_weight=2.0`, and (5) train-only `ent_drop_prob=0.25` (forcing non-entity context through the `k` vectors; test-time prompts unchanged).
- **Amendment 5 (2026-12-26, BLIP-2/LLaVA two-stage warm-start + Pre-LN `mem_norm` + exact embedding-sphere norm):** Even `0.5 * tanh(raw_z / 0.5)` saturated (`z rms = 0.4866`, `cross-item std = 0.00061`, archived to `ckpt_v3_tanh_sat/`). Layer-by-layer CPU trace caught an un-normalized `mem` residual explosion inside `QFormerBlock` (`after_b1 rms = 629.85`, `1,156×` init!). Fixed by: (1) adding Pre-LN `self.mem_norm = nn.RMSNorm(d_q)` on cross-attention K/V + `0.2/sqrt(d)` residual output init (`co`, `fd`), (2) exact non-saturating embedding-sphere `LayerNorm(d_receiver, eps=1e-4, affine=False) * receiver_rms` (`mean=0.0, rms=0.1758`), and (3) CPU-only Stage 2a warm-start (`stage2a_pretrain_cpu.py`, strictly `train` -> `val`, zero `test`/`ood_hand`!). **Verified Stage 2a result (`step 100`, `z_rms=0.1758`, `z_xstd=0.0548` [`31.2%`]): unseen `mt_val` macro AUROC = `0.9441` (`k=8`) / `0.9497` (`k=16`: `escalate 0.868`, `policy_risk 0.999`, `urgency 0.991`, `contradiction 0.941`)**, beating both `raw_text_tfidf` (`0.6182`, `+0.332`) and the `mean(H_final_z)` ridge ceiling (`0.8842`, `+0.066`)! Stage 2b now fine-tunes ALL 4 components jointly end-to-end (`qwen_top4 LoRA + Q-Former + Wiretap + Phi-4 reader LoRA`) warm-started from `ckpt_stage2a_warm/`.

