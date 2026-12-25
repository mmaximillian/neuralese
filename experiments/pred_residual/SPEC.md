# Thread 4 (`pred_residual`) — Pre-Registered Specification (`SPEC.md`, Rev 2)

**Status:** Pre-real-run Rev 3 (smoke passed under `AUDIT_r3.md`; `P1`–`P3` applied) — awaiting `pred-opus` sign-off before the real run.
**Builder:** `pred-helium` (Gemini Helium High) | **Auditor:** `pred-opus` (Claude Opus) | **Lead:** `t2kj`
**Isolation:** All writes strictly under `experiments/pred_residual/`. Zero downloads; local cached models only (`microsoft/Phi-4-mini-instruct`, `Qwen/Qwen3-4B-Instruct-2507`). One model loaded at a time under atomic `mkdir experiments/concept_gap/.gpu.lock` (retry loop, `rmdir` in `finally`, released between chunks).

---

## 1. Core Question & Honest Reframing

Can transmitting **only a sparse subset of high-surprise passage positions** (`k = floor(b * N_phi)`, `b = 0.30` primary; `0.10, 0.20` descriptive) let `Phi-4-mini-instruct` answer multi-fact QA within **5 percentage points** of reading the full English passage (`WORTH IT`) at **<= 35% budget**?

**Important scope statement (`B2`, `F3`):**
- **The interactive predictive-coding protocol described in `BIO_THREADS_PLAN.md` (receiver predicts from what has arrived so far; sender transmits only errors over uplink rounds) is NOT tested here.**
- Instead, this experiment tests **small-model causal perplexity selection** (as in *LLMLingua* / *Selective Context*): `phi_surprisal` scores `-log P_phi(t_i | "Text: ", t_<i)` on the **full preceding passage** (including tokens we subsequently drop). This requires holding Phi's weights and is **not** the receiver's prediction error on the gapped message, nor is it claimed to be an upper bound.
- Because unquantized `h_hat + (W(h_q) - h_hat) == W(h_q)` identically, **we drop the word "residual"** and name the latent arm **`sparse_states_L7_L6`**. (Residual-variance diagnostic removed per `B8`.)

| Criterion | Pre-Registered Resolution |
| :--- | :--- |
| **B1 — Zero text leak in state arms** | In **every** state arm (`phi_own_L6`, `sparse_states_L7_L6`, `full_latent_L7_L6` at `b = 1.00`), **ALL `N_phi` passage input tokens entering layer 0 are `1175` (`" _"`)** — both selected `i in S` and dropped `j not in S`. Asserted in code before every forward pass; `n_real_passage_ids` logged on every row (must be `0`). |
| **F2 — Question blindness** | Strictly question-blind for ALL selectors (`phi_surprisal`, `qwen_surprisal`, `random`, `random_span`, `first_k`, `idf`, `entities_nums`) and for `qwen_summary_k`. No selector or summarizer ever sees the question or gold answer. |
| **F4 — Crossed medium x selector** | Primary comparisons use **identical selected Phi token indices `S_i`** (`\|S_i\| = k_i = floor(b * N_phi_i)`) for both `sparse_states_L7_L6` and `text_exact`. |
| **F5 — One cost ledger** | Denominator is **`N_phi`** (Phi token count of `passage` measured inside `"Text: " + passage` after stripping `"Text:"`; 1–2 tokens shorter than passage tokenized alone on 91/400 val items). `k = floor(b * N_phi)` is identical across media. Ledger reports: (1) `payload_count = k` (states or tokens), (2) `gap_tokens` and `separator_tokens` (`C3`), (3) `mask_bits_comb = ceil(log2(C(N_phi, k)))` (and raw `N_phi`-bit mask; charged to `text_with_gaps`, `text_compact`, AND `sparse_states_L7_L6`), and (4) uncompressed `payload_bits_raw`: **`49,152 * k` bits** for bf16 latent (`3072 * 16`) vs. **`17.61 * k` bits** for Phi tokens (`log2(200029)` — **~2,791x gap**). **Equal counts are NOT equal bytes.** |
| **F6 — Plain token surprisal** | Thread 1 (`n400_router`) killed the N400 linear probe on plain text (`0.773` vs `0.796` for lowest token log-prob). Primary signal is plain causal token surprisal `-log P(t_i \| "Text: ", t_<i)`; no hidden-state uncertainty probe. |

---

## 2. Dataset, Disjoint Splits & `sha256` Lock

**Source:** `/Users/guyma/code/curiosities/uor/data/external/hotpotqa/validation.json` (local, zero download).
Built by `experiments/pred_residual/build_data.py` (CPU-only, already audited in `AUDIT_r1.md`):
- Excludes all `2,400` HotpotQA IDs (`regime == "B"`) and all `6,688` bare titles appearing in ANY `n400_router` row (regimes A, B, C).
- Non-yes/no answer, `1 <= len(norm(ans).split()) <= 6`, `>= 2` supporting paragraphs, `len(passage) <= 1600` chars, `norm(ans) in norm(passage)`, unique normalized question.
- Split whole **connected components of bare supporting titles** (`seed = 4204`):

| Split | Items | Clusters | Unique Bare Titles | Bridge / Comparison | Role |
| :--- | ---: | ---: | ---: | ---: | :--- |
| `map_fit` | 1,996 | 1,883 | 3,853 | 1,724 / 272 | Fit `W_{7->6}` scaled ridge + IDF table |
| `train` | 300 | 282 | 577 | 259 / 41 | **Smoke runs only** (enforced in code) + IDF table + summary word/token ratio |
| `val` | 400 | 375 | 771 | 340 / 60 | Gates `G1`/`G2`/`G3`, text format pick, best-English arm pick for `V3` |
| `test` | 1,000 | 940 | 1,927 | 873 / 127 | **Final locked evaluation** (`83/127` comparison golds appear in the question — report separately per `C7`) |

**Edge item noted (`AUDIT_r1.md`):** `HP-5ab9180b5542991b5579f0f3` (`'South Korea'`) is a substring match rather than whole-word match in the passage. Retained as built (zero hash change).

**Locked `sha256` hashes (verified independently in `AUDIT_r1.md`):**
- `sha256_sorted_test_ids`: `afdb06e75a3a7f1874c24fe63ac79491c617480fdef710331a8f57b318ec26ab`
- `sha256_sorted_test_clusters`: `5fbe313ac439de9bdc33a6b95bb90cc9faa46cdd039a10960c1da5e25ad65a07`
- `sha256_sorted_val_ids`: `fba0c338ba305836c2fb58d600c46cb30bdc8994cedcebd808b57220b661721f`

**Power disclosure (`C6`):** `630` independent items gives ~80% power for a 5-point non-inferiority margin at 20% discordant pairs **only if the true gap is `0`**. If the true gap is `-2` points, ~`1,750` items are required — so a small real loss will likely read as `FAIL` on `1,000` items (`940` clusters).

**Smoke enforcement:** `--smoke` loads **only** `split == "train"` (hard assert forbids any `val` or `test` ID), re-splitting `train` internally by cluster into `12` smoke-`val` / `12` smoke-`test`, with `80` `map_fit` rows for map plumbing.

---

## 3. Framing, Alignment, Selectors & Formats (`C1`–`C4`, `B5`)

### 3.1 Single Prompt & Framing Everywhere (`C1`, `C4`)
- **Feature-extraction framing (identical for `s_phi`, `s_qwen`, `map_fit`, `phi_own_L6`, and Qwen `L7` states):**
  `"Text: " + passage` (strictly question-blind). Strip the leading `"Text: "` token prefix (verified exact token boundary) before offset alignment and passage indexing `0 .. N_phi - 1`.
- **Answering prompt (Phi-4, no chat wrapper, identical across every arm):**
  - `PRE = tok_phi("Read the text, then answer the question with just the short answer, no explanation.\nText:", add_special_tokens=False)`
  - `SUF = tok_phi(f"\nQuestion: {question}\nAnswer:", add_special_tokens=False)`
  - `input_ids = PRE + PASS_OR_MASK + SUF`
  - Greedy decoding, **`max_new_tokens = 20`**, stop at first `\n` (`C4`: covers all 5 test golds with `>= 12` Phi tokens, max `15`).
- **Anchors:** `no_passage` (`"Answer the question with just the short answer, no explanation.\nQuestion: {q}\nAnswer:"`), `title_only` (`PRE + tok_phi(titles_only) + SUF`), `full_english` (`PRE + PASS + SUF`), `full_latent_L7_L6` (`b = 1.00`, `PASS_OR_MASK = [1175] * N_phi`, all `N_phi` positions overwritten with `W_{7->6}(h_qwen^{L7})` at layer 6).

### 3.2 `W_{7->6}` Map & Strictly Causal Position Alignment (`C2`, `B1`)
- Exact Exp D `ridge_scaled` map (`G + 0.1 * trace(G)/d * I`, target-variance rescaling), fitted **strictly on `map_fit`** (`1,996` passages, ~`396k` exact shared end-offset pairs, skipping token `0` of the passage). Zero vocab lookup; zero SGD.
- Qwen `L7` state storage: `stage1_qwen_states.py` writes `map_fit` Qwen `L7` paired states temporarily in bf16 to `tmp/` (deleted after `W_{7->6}` sums are computed) so Qwen and Phi are **never** in RAM simultaneously.
- **Mapping Qwen `L7` to Phi token `i` (strictly causal, `C2`):**
  - Exact shared char end-offset `v_q == v_i` if present (~`98.6%` of tokens).
  - Fallback (~`1.4%`): last Qwen token with **`v_q <= v_i`** (strictly never peeks past `v_i`, except the index-0 fallback when no Qwen token ends `<= v_i`, ~9/~80,000 val tokens).
  - Log `exact_offset_matches` on every latent row.
- **Placeholder token:** `" _"` (Phi token ID `1175`, length 1). In **every** state arm (`phi_own_L6`, `sparse_states_L7_L6`, `full_latent_L7_L6`), `PASS_OR_MASK = [1175] * N_phi` (asserted in code; `n_real_passage_ids == 0`). Entering layer `6` (`model.layers[6]`), positions `len(PRE) + i` for `i in S` are overwritten with `W_{7->6}(h_qwen^{L7}[q(i)])` (or Phi's own `L6[i]` in `G2`).

### 3.3 Question-Blind Selectors (`k = floor(b * N_phi)`)
1. **`phi_surprisal` (primary):** Top-`k` by `-log P_phi(t_i | "Text: ", t_<i)` (ties: smaller `i`). Full preceding passage seen by Phi (`B2`).
2. **`qwen_surprisal` (matched sender-only):** `-log P_qwen(q_j | "Text: ", q_<j)` projected onto Phi token `i`'s char span `(u_i, v_i)` by proportional char-overlap sum `sum_j s_qwen(j) * overlap(i, j) / len(j)` (ties: smaller `i`).
3. **`random`:** Uniform random without replacement from `{0, ..., N_phi - 1}` (`5` seeds `100..104` at `b = 0.30`; `2` seeds `100, 101` at `b = 0.10, 0.20`). Averaged per item before bootstrap.
4. **`random_span`:** Match contiguous run-length multiset of `phi_surprisal` at the same item & `b`; shuffle run order and place non-overlapping randomly (`5` seeds `200..204` at `b = 0.30` only). Averaged per item before bootstrap.
5. **`first_k`:** `{0, ..., k - 1}`.
6. **`idf`:** Token-ID IDF table fitted strictly on `map_fit + train` (`log((D + 1) / (df + 1))`; unseen IDs get `log(D + 1)`). Top-`k`, ties by smaller `i`.
7. **`entities_nums`:** Indicator `1` if token span overlaps `\d` or non-sentence-initial `[A-Z][a-zA-Z]+`. Sort by `(indicator DESC, idf DESC, index ASC)`, top-`k`.

### 3.4 Text Formats (`T1`, `C3`) & Budgeted Summary (`B5`)
- **`text_with_gaps`:** `PASS_OR_MASK[i] = PASS[i]` if `i in S`, else `1175` (`" _"`). `separator_tokens = 0`, `gap_tokens = N_phi - k`.
- **`text_compact`:** Concatenate contiguous selected runs `[PASS[a:b+1]]` joined by single space token `220` (`" "`). **Charge `mask_bits_comb` to `text_compact`** (run breaks encode mask boundaries) and log `separator_tokens` (`num_runs - 1`) and `gap_tokens = 0`.
- **Format choice (`chosen_text`):** On `val` at `b = 0.30` under `phi_surprisal`, whichever of `text_with_gaps` or `text_compact` scores higher (tie -> `text_with_gaps`).
- **`qwen_summary_k` (`B5`, fair length target):** Word-to-Phi-token ratio measured on **`train` only** (`p10=0.616, p50=0.698, mean=0.697`). Fixed formula: **`n_words = max(1, floor(0.65 * k))`**. Qwen generates **separately per budget** `b in {0.10, 0.20, 0.30}` with prompt:
  `"Summarize the key facts, names, dates, and numbers from this text in at most {n_words} words, using plain English keywords or short phrases.\nText: {passage}\nSummary:"`
  (`max_new_tokens = max(20, int(2.0 * k))`, greedy). Strictly truncated to `tok_phi(summary)[:k]`. Log `uncut_phi_tokens`, `was_truncated`, and `share_truncated`.

---

## 4. Compute Grid & Chunked Execution (`B6`, `C5`)

**Budget-cut matrix (~`54` generations/item on `test`, ~`54,000` total if G3 passes; ~`28,000` if text-only):**
- **Anchors (`4`):** `full_english`, `no_passage`, `title_only`, `full_latent_L7_L6` (if G3 passes).
- **`b = 0.30` (primary, `32`):**
  - `all 7 selectors` (`15` masks: 5 deterministic + 5 `random` + 5 `random_span`) × `{latent_L7_L6, chosen_text}` = `30`
  - `alt_text` for `phi_surprisal` only = `1`
  - `qwen_summary_k` = `1`
- **`b = 0.10` and `b = 0.20` (descriptive only, NO pass/fail claims per `C5`, `9` each = `18`):**
  - `phi_surprisal`, `qwen_surprisal`, `random` (`2` seeds: `100, 101`) × `{latent_L7_L6, chosen_text}` = `8` per budget
  - `qwen_summary_k` = `1` per budget
- **`val` (Stage 0 + `V3` best-English pick):** Stage 0 runs `12` gens/item (`4,800` total); Stage 2 runs BOTH text formats for all 5 deterministic selectors + 2-seed `random` + 2-seed `random_span` + `qwen_summary_k` (`R4`), and adds the val-winning English arm to `test` if not already in the test grid.
- **Chunking & lock:** Release `experiments/concept_gap/.gpu.lock` between stages and between chunks (`500` items for `map_fit` and `test`; `350` items for `qwen_summary_k`), freeing the model + `gc.collect()` + `mx.clear_cache()` before every release. Measured smoke speeds (`batch_size=16`, mostly size 1–2 on 12 items): Stage 0 `4.2 gen/s`, Stage 2 `val` `4.3 gen/s`, Stage 2 `test` `5.9 gen/s` (peak `8.0–9.9 GB`); Qwen `map_fit` `80` items `3.4s`, Phi `map_fit` `80` items `4.5s`, Qwen `summary` `36` gens `34.0s` (peak `8.72 GB`).

---

## 5. Metric, Grader & Gates (`G1`–`G3`, `B7`)

- **Primary metric:** Deterministic whole-word `match(ans, golds)` copied verbatim from `experiments/n400_router/common.py`. Secondary diagnostics: SQuAD token-F1, exact match (EM), `answer_in_selection` (and accuracy split on `answer_in_selection == 1` vs `0`), and **Jaccard overlap** between `phi_surprisal` and `qwen_surprisal` masks (`C9`).
- **Bootstrap:** `B = 4,000` paired resamples clustered by `cluster` (connected-title component), `seed = 0`, percentile 95% CI, unrounded numbers for every verdict.
- **Gates (strict order):**
  - **G1 — Headroom (`val`, Phi-4 only):** `full_english - no_passage >= +25.0` pts **AND** `full_english - title_only >= +25.0` pts. Fail -> STOP (`UNINFORMATIVE`).
  - **G2 — Same-Model Ceiling (`val`, Phi-4 only, `b = 0.30`, `phi_own_L6` with all `1175` inputs):** (a) `phi_own_L6(phi_surprisal) >= full_english - 5.0` pts, **AND** (b) `phi_own_L6(phi_surprisal) - phi_own_L6(random_5seed) >= +5.0` pts (95% paired CI low `> 0`).
    - **If G2 fails (`B7`):** **Latent arms END immediately** (do not compute `L7` states). Inside Stage 0, evaluate `text_with_gaps` and `text_compact` (`phi_surprisal, b = 0.30`) on `val`. If `chosen_text >= full_english - 10.0` pts on `val`, continue with **text arms only** (`qwen_surprisal` + `qwen_summary_k`, skipping `map_fit` `L7`). Otherwise **STOP completely**.
  - **G3 — 100% Cross-Model Ceiling (`val`, Qwen -> Phi, `b = 1.00`, all `1175` inputs):** `full_latent_L7_L6 >= full_english - 10.0` pts. Fail -> disable latent arms; run **text arms only** on `test` (applying the same `chosen_text >= full_english - 10.0` val check already run in Stage 0) and report `LATENT_G3_FAIL`.

---

## 6. Pre-Registered Verdicts (`b = 0.30` Primary; `0.10, 0.20` Descriptive Only)

1. **`V1 — LATENT_WORTH_IT` (`sparse_states_L7_L6`, `phi_surprisal`, `b = 0.30`):** PASS iff ALL four hold on `test` (unrounded 95% paired cluster-bootstrap CI):
   - `arm - full_english`: CI lower bound `> -5.0` pts (non-inferiority)
   - `arm - sparse_states_L7_L6(random)`: CI lower bound `> 0`
   - `arm - sparse_states_L7_L6(random_span)`: CI lower bound `> 0`
   - `arm - sparse_states_L7_L6(qwen_surprisal)`: CI lower bound `> 0`
   - **Cheap-rule honesty clause (`B4`):** If `V1` or `V2` passes, compare `arm` against **all three** cheap rules (`first_k`, `idf`, `entities_nums`) in the same medium on `test`. If ANY has `arm - cheap` 95% paired CI lower bound `<= 0`, the headline verdict MUST read **`"PASS — surprisal adds nothing over a cheap rule"`**.
2. **`V2 — TEXT_WORTH_IT` (`chosen_text`, `phi_surprisal`, `b = 0.30`):** Exact same four criteria and exact same `B4` cheap-rule honesty clause in the text medium.
3. **`V3 — LATENT_VS_TEXT` (`b = 0.30`, reported separately):**
   - **Head-to-head practical verdict (`B3`):** Let `best_english_arm` be the single highest-scoring English arm on `val` at `b = 0.30` across ALL selectors, BOTH formats (`text_with_gaps`, `text_compact`), AND `qwen_summary_k`. Compare `sparse_states_L7_L6(phi_surprisal) - best_english_arm` (two-sided 95% paired CI): **`LATENT_WINS`** iff CI low `> 0`, **`TEXT_WINS`** iff CI high `< 0`, else **`"TIE (no difference detected, not equivalence)"`**.
   - **Same-positions mechanism contrast:** Separately report `sparse_states_L7_L6(phi_surprisal) - text_exact(phi_surprisal)` at identical `S_i` and `k`.
4. **Subgroup & secondary reporting (`C7`, `C5`):** Separate `bridge` (`873`) vs `comparison` (`127`) tables; descriptive `b = 0.10, 0.20` table with **no claims**.

---

## 7. Known Redlines & What We Cannot Claim
- **Dropping low-surprise English tokens is prior art** (*Selective Context*, *LLMLingua*). A `TEXT_WORTH_IT` win is a replication / practical baseline, **not** a discovery.
- **Not the interactive predictive-coding protocol, and not a residual.**
- **`L7` contextual leakage:** Qwen `L7` states attend causally to earlier dropped tokens `j < i`; a `30%` latent message can carry information from dropped earlier positions. (`phi_own_L6` in G2 shares this property.)
- **Equal count != equal bytes:** One bf16 state is `49,152` bits vs. `17.61` bits for one Phi token (**~2,791x**).
- **No receiver compute savings:** Gapped inputs keep sequence length `N_phi` (`C8`).
- **Gold paragraphs only, no distractors; `W_{7->6}` fitted on same dataset (disjoint titles)** (`C8`).
- **Nothing here proves how brains communicate.**
- **One model pair (`Qwen3-4B -> Phi-4-mini`), one dataset (`HotpotQA`), one map (`L7 -> L6` scaled ridge), one grader (`match()`).**

---

## 8. Raw Logs for Independent Recount (`C9`)
- `out/raw_stage0.jsonl`, `out/raw_stage2_val.jsonl`, `out/raw_stage2_test.jsonl`: one row per `item x medium x selector x budget x seed` with fields: `id, cluster, split, type, medium, selector, budget, seed, N_phi, k, payload_count, gap_tokens, separator_tokens, mask_bits_comb, payload_bits_raw, n_real_passage_ids, selected_positions, exact_offset_matches, uncut_phi_tokens, was_truncated, raw_output, golds, correct, f1, em, answer_in_selection`.
- `out/surprisals_val.jsonl`, `out/surprisals_test.jsonl` (and the same filenames under `out_smoke/` in `--smoke`): per-item `id, split, N_phi, phi_token_ids, phi_offsets, s_phi, s_qwen_on_phi, qwen_offsets, s_qwen_raw, q_map_idx` so `pred-opus` can independently rebuild every `S_i` and check every Jaccard overlap.
- `out/summaries_val.jsonl`, `out/summaries_test.jsonl`: per-item per-budget `id, budget, k, n_words, raw_summary, uncut_phi_tokens, truncated_text, kept_phi_tokens, was_truncated`.
- `out/cost_ledger.json`, `out/results.json`, `out/SUMMARY.md`.
