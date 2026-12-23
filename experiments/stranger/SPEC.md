# Experiment A: The Zero-Vocab Stranger Hub (`O(N)` Cross-Model Composition)

Owner: `t2kj`. Written 2026-12-22, **before any result was seen**. Changes after the first run go in a dated "Amendments" section at the end; never edit a threshold in place.

## Prior Work (Cite — Do Not Claim `O(N)` Shared-Hub Chaining as Novel)
- **Plato's Key** (`arXiv:2612.33762`, Cheng et al., Stanford/Hazy Research, MIT code + 8,800 facts): already demonstrates `O(N)` shared-space chaining (`A → B → C` keeps `97.9%`) using centering + orthogonal rotation + 1 scalar on single deep subject-token hidden states.
- **Teach One, Read Another** (`arXiv:2612.15723`, Schindler): ridge maps transfer newly fine-tuned facts about invented entities between models (16–25% top-1 of 32).
- **Universal Neuralese** (`arXiv:2612.08683`, Bandyopadhyay): shared KV space with new senders added by rotation.
- **Relative Representations** (`arXiv:2209.15430`, Moschella et al., ICLR 2023) & **vec2vec** (Jha et al., Cornell 2025): coordinate-free & unsupervised static embedding translation.
- **What is distinct in Exp A:** Word-layer (`Layer-0`) sentence-mean calibration without explicit vocab-table access, full multi-sentence generative Q&A/reconstruction transfer (not 1-token factual swaps), unseen-token generalization, the `M ≈ d` generative phase transition, and the 1-digit vs. 3-digit BPE boundary effect.

## Research Question
Can a **3rd stranger LLM** (`Llama-3.1-8B-Instruct`) join an existing cross-model hub (`Qwen3-4B ↔ Hub ↔ Phi-4-mini`) and communicate with existing models via **`A → Hub → C`** and **`C → Hub → B`**:
1. **Without ever being paired or trained against `A` or `B`** (`O(N)` scaling vs. `O(N²)` pairwise bridges)?
2. **Without using any overlapping vocabulary table or token-to-token alignment** (purely from `M` shared conceptual calibration sentences, testing how alignment scales with `M ∈ {0, 25, 100, 500, 2000, 5000}`)?
3. **Without even sharing the calibration language** (adversarial zero-lexical-overlap control: English Hub ↔ Spanish-calibrated Stranger)?

## Models (All Local — Zero Downloads)
1. **Member A:** `Qwen/Qwen3-4B-Instruct-2507` (`d=2560`, 36 layers, vocab `151,936`, cached)
2. **Member B:** `microsoft/Phi-4-mini-instruct` (`d=3072`, 32 layers, vocab `200,064`, cached)
3. **Stranger C:** `/Users/guyma/code/curiosities/uor/vendor/meta-llama-3.1-8b-instruct` (`d=4096`, 32 layers, vocab `128,256`, full bf16, ~16 GB)

## Solving the Two Core Traps

### Trap 1: Mismatched Tokenizers (No Token-to-Token Pairs)
Each calibration sentence `S_i` (`i = 1..M`) is tokenized **independently** by each model `m` with **`add_special_tokens=False`** (strictly excluding BOS, EOS, and all special tokens) into its own native token sequence of length `L_{m,i}`. Model `m` emits **one mean-pooled Layer-0 embedding vector per sentence**:
$$x_m(S_i) = \frac{1}{L_{m,i}} \sum_{t=1}^{L_{m,i}} E_m(\text{tok}_{m,i,t}) \in \mathbb{R}^{d_m}$$
All calibration matrices are scaled by model `m`'s own `core_rms` and centered by `μ_m = mean(X_m / rms_m)`. Thus every linear map is **affine**: at test time, each sender token vector `e_A` is mapped via:
$$\hat{e}_C = \text{rms\_norm}\Big(\big((e_A / \text{rms}_A - \mu_A)\, W_{A\to\text{Hub}}\, W_{\text{Hub}\to C} + \mu_C\big)\Big) \cdot \text{rms}_C$$
and fed directly into Receiver C's Layer-0 `inputs_embeds` with **zero SGD**.

**Scope honesty:** Because this maps Layer-0 token embeddings, it tests Max's "strangers" question at the **word/lexical-manifold level** (with no explicit vocab access). To also test **whole-concept geometry**, we prominently report our **Mid-Layer (`L/2`) Contextual Hub Diagnostic** (held-out sentence cosine, top-1/top-5 retrieval, and Hub vs. Pairwise retention on contextual representations).

### Trap 2: No-Explicit-Vocab Access vs. True Zero-Lexical-Overlap
1. **Strict API Firewall (Arms H1 & H2 — "No Explicit Vocabulary Access"):** `fit_hub_adapter(X_m, Z_hub)` accepts **only** float matrices `(X_m, Z_hub)` and never accesses `tokenizer.get_vocab()` or token strings. However, same-language English sentences still share lexical co-occurrence — so we explicitly test an **Unseen-Word Stratification** (comparing test Q&A F1 on answers whose content words **never appeared** in the `5,000` calibration sentences vs. words that did, exposing any implicit dictionary memorization!).
2. **Adversarial Zero-Lexical-Overlap Arm (H3 — Cross-Lingual EN→ES):** Members `{A, B}` build the frozen Hub in **English**; Stranger `C` (`Llama-3.1-8B`) fits its Hub adapter **only on Spanish translations** of those sentences, **strictly filtered to drop pairs sharing proper nouns, numbers, or ≥20% cognate/identical words** (also reporting the unfiltered set for transparency). At test time, `Llama-3.1` is instructed to answer concisely in English (with Spanish gold-answer translations checked if it answers in Spanish, so H3 cannot fail falsely due to response language!).

## Experimental Arms (All Zero-SGD Closed-Form)
- **Primary Pre-Registered Arm:** **`H1 (Linear Spectral Hub)` at `M = 5,000`** (`Qwen3-4B → Frozen Hub → Llama-3.1-8B`).
- **Exploratory Arms (reported alongside primary, not counted as extra passes):**
  - `H1` scaling curve at `M ∈ {25, 100, 500, 2000}` (noting `M < 2560` underdetermines a `2560`-d space and reflects Ridge rank/shrinkage).
  - `H2` (Moschella Relative Representations `arXiv:2209.15430`, coordinate-free inverse relative projection).
  - `H3` (Cognate-filtered Cross-Lingual EN→ES Hub at `M ≤ 1000`).
  - Multi-pair directions at `M = 5000`: `Phi-4 → Hub → Llama-3.1` and `Llama-3.1 → Hub → Phi-4`.
- **Controls (Floors & Ceilings):**
  - **Floor 0 (Blind Receiver):** `Llama-3.1-8B` answers test questions with zero passage context (also defines the **Blind-Missed Subset**: items where blind `F1 < 0.25`, isolating pure wire transfer from SQuAD memorization!).
  - **Floor 1 (Random Map, `M = 0`):** Random Gaussian orthogonal matrix `d_A × d_C`, RMS-matched to `rms_C`.
  - **Effective Floor:** `max(Floor 0 Blind, Floor 1 Random)` — required because garbage vectors can push Llama *below* blind!
  - **Ceiling 1 (Direct Pairwise Sentence-Calibrated `A → C`):** Ridge `X_A → X_C` on the exact same `M` sentences → measures exact **Hub Tax** (`1 − F1_Hub / F1_Pairwise`).
  - **Ceiling 2 (Subword-Overlap Rosetta `A → C`):** Shared-vocab Ridge directly between `Qwen3` and `Llama-3.1` → measures exact **Vocab-Free Tax**.
  - **Ceiling 3 (English Oracle):** Receiver reads the real English passage directly.

## Datasets & Strict Disjointness
- **Calibration Pool (`5,000` train + `500` cal_val sentences):** Single sentences (8–24 words) from `rajpurkar/squad` **train split** (seed=2026), verified **0 shared titles and 0 shared 8-grams** against all test passages.
- **Test Set (fixed before running, seed=42):**
  - **`N = 150` Blind Q&A items** from `rajpurkar/squad` **validation split** (for tight paired-bootstrap CIs on primary arms `Blind`, `Random`, `H1@5000`, `C1@5000`, `C2`, `English`, `H3`; `N = 50` subset for intermediate `M` curve).
  - `N = 20` Reconstruction passages from `rajpurkar/squad` **validation split**.
  - Qualitative sidebars (not counted in pass/fail): `OAKRIDGE_PASSAGE` and `VOYAGER_PASSAGE`.

## Pre-Committed Pass / Inconclusive / Fail Criteria (Pre-Registered Before Any Eval)
All CIs use **paired bootstrap** (2,000 resamples) over test items. Primary test is **`H1 @ M = 5,000`** (`Qwen3 → Frozen Hub → Llama-3.1`) on `N = 150` Q&A items (plus Blind-Missed Subset reported separately):
1. **Criterion 1 — Zero-Explicit-Vocab Stranger Transfer (`H1 @ M = 5,000` vs. `Effective Floor = max(Blind, Random)`):**
   - **PASS:** F1 lift **≥ +20 pts** above `max(Blind, Random)` (95% paired CI > 0) **AND** Recon ROUGE-L **≥ 0.45** (and positive lift on the Blind-Missed Subset!).
   - **INCONCLUSIVE:** F1 lift in **`[+10, +20)` pts**, OR F1 ≥ +20 pts with Recon ROUGE-L `< 0.45`.
   - **FAIL:** F1 lift **`< +10` pts** (or CI includes 0).
2. **Criterion 2 — True `O(N)` Scaling / Hub Tax (`H1 @ M = 5,000` vs. `C1 Pairwise @ M = 5,000`):**
   - **PASS:** Paired bootstrap retention `F1_H1 / F1_C1` **≥ 80%** (Hub Tax ≤ 20%).
   - **INCONCLUSIVE:** Retention in **`[60%, 80%)`** (Hub Tax 20–40%).
   - **FAIL:** Retention **`< 60%`** (Hub Tax > 40%).
3. **Criterion 3 — Cross-Lingual Zero-Lexical-Overlap (`H3` cognate-filtered EN→ES):**
   - **PASS:** Beats `max(Blind, Random)` by **≥ +10 pts** (95% paired CI > 0, crediting exact Spanish translations if Llama replies in Spanish).
   - **INCONCLUSIVE:** Lift in **`[+5, +10)` pts**.
   - **FAIL:** Lift **`< +5` pts** (proving sentence-mean alignment relies on shared same-language lexical structure rather than language-agnostic concepts).

*Pre-run Amendment Log (2026-12-22, before any eval run): Incorporated all 7 peer-review tightening points from `t2pw` (`max(blind, random)` floor + Blind-Missed subset, cognate-filtered H3 + bilingual scoring, single primary arm `H1@5000` + explicit Inconclusive band, affine centering & `add_special_tokens=False`, `N=150` paired bootstrap power, unseen-calibration-word stratification, and explicit Layer-0 vs. Mid-Layer scope framing).*

## Amendments (Dated Post-Run Log)
### Amendment 2 (2026-12-22, Pre-Registered Before Exploratory H3 @ M=5,000 Run)
Following `t2pw`'s independent audit of `stranger_eval.json`:
1. **Wording & Reporting Precision:** `H1@5000` is statistically tied with `C2_vocab_rosetta` (paired diff `+1.6 [-3.5, +6.9]` under strict single-gold F1 — report as equal, not superior). Scope all Layer-0 results strictly as **word-layer alignment** (reserving "concept layer" for the Mid-Layer `L/2` diagnostic). Report a separate **digits-only / exact-digit match** breakdown on numeric SQuAD items. Classify original H3 (`M=136/1000`) as **FAIL (underdetermined at `M < d = 2560`)**.
2. **Exploratory Full-Rank Cross-Lingual Stranger (`H3-5k`, `M = 5,000` EN Hub ↔ `M = 5,000` ES `Llama-3.1`):**
   - **Arms (`N = 150` Q&A, `N = 20` Recon, same test set):**
     - `H3_5k_raw`: Frozen EN Hub (`M=5000`, `{Qwen3, Phi-4}`) ↔ Stranger `Llama-3.1` calibrated on `5,000` Spanish translations (raw sentence means).
     - `H3_5k_nostop`: Same, with Spanish & English high-frequency function words/stopwords stripped before pooling (testing `t2pw`'s function-word mixing hypothesis).
     - `H3_5k_perm_control`: **Sentence-permuted Spanish control** (same `5,000` Spanish sentences randomly permuted across rows — destroys EN↔ES semantic pairing while keeping exact Spanish marginal distribution; note within-sentence word shuffling is an exact no-op for mean pooling!).
     - `H1_5k_en_control`: Same-size English Hub (`M = 5,000`, already measured: `65.2%` F1 / `0.945` RL).
   - **Bilingual Scoring & Cognate Breakdown:** Instruct `Llama-3.1` to reply concisely in English; also auto-translate any non-English responses back to English with `Qwen3-4B` (saving both raw EN F1 and bilingual-credited F1 so Spanish answers never cause false failures!). Report separate scores for **proper-noun/cognate answers** vs. **non-cognate English answers**.
   - **Pre-Committed Exploratory Pass / Inconclusive / Fail Line for `H3-5k` (Primary Arm = `H3_5k_raw`; `H3_5k_nostop` is exploratory only):**
     - **Frozen Cognate Split (`experiments/stranger/data/h3_cognate_split.json`, fixed before run):** Numbers, Unicode capitalized proper nouns (`len ≥ 2`), and Latinate/cognate suffixes counted as `cognate/shared`; complement counted as `strictly non-cognate`.
     - **PASS:** Primary **`H3_5k_raw`** beats `max(Blind, Random, H3_5k_perm_control)` by **≥ +15 F1 pts** (95% paired CI > 0) AND shows positive lift on the frozen **non-cognate subset** (`≥ +10` pts, CI > 0).
     - **INCONCLUSIVE:** Lift in **`[+7, +15)` F1 pts** (or passes only on cognate/proper-noun answers).
     - **FAIL:** Lift **`< +7` F1 pts** (or CI includes 0) — meaning this word-layer sentence-mean method did not transfer cross-lingually at `M = 5,000` (not a universal impossibility proof).
   - **Digit-Chunking Confirmation (`N = 27` numeric items):** Run `Phi-4 → Hub → Llama-3.1` and `Llama-3.1 → Hub → Phi-4` on all `27` numeric-answer SQuAD items (extending `t2pw`'s `n=9` finding where matched 3-digit tokenizers hit `9/9` vs `4/9` for mismatched 1-digit Qwen3).
   - **Mid-Layer Wording Precision:** Refer to Mid-Layer `L/2` retrieval (`76.7%` ret@1 on `150` held-out sentences) strictly as **mid-layer sentence matching** rather than "concept layer".

### Audited Results Summary (2026-12-23, `results/stranger_eval.json` & `results/h3_5k_eval.json`, independently audited by `t2pw`)
- **Primary Exp A (`H1_spectral_M5000`, word-layer, 0 SGD, 0 vocab access, `N=150` Q&A / `N=20` Recon):** **PASS** on Criterion 1 (`65.2%` F1 `[59.8, 70.9]` vs. Effective Floor Blind `19.5%`, lift `+45.7` pts `[+38.7, +52.6]`, `+61.7` pts on `106` blind-missed items, Recon ROUGE-L `0.945`) and **PASS** on Criterion 2 (`98.9%` `[95.4%, 102.5%]` paired retention of direct pairwise `C1@5000`, **Hub Tax `1.14%`**). Statistically tied with 109k-anchor Vocab Rosetta `C2` (`62.3%` F1; strict single-gold paired diff `+1.6 [-3.5, +6.9]`). Generalizes to never-seen-in-calibration answer words (`64.7%` unseen vs `65.7%` seen; Qwen subword token level `64.2%` unseen vs `55.6%` seen). Sharp generative phase transition at `M ≈ d` (`5.3%` at `M=500` → `36.7%` at `M=2000` → `65.2%` at `M=5000`).
- **Numeric Tokenizer Boundary (`N=27` numeric items, `18` fresh outside initial 50):** Exact digits `8/27` (`Qwen3→Llama`, 1-digit vs 3-digit; `4/18` fresh) vs. `18/27` (`Phi4→Llama`, 3-digit vs 3-digit; `9/18` fresh; paired exact `p = 0.006`, `11 vs 1` discordant) vs. `23/27` (`Llama→Phi4`; `14/18` fresh; English `24/27`). Digit chunking is a **major cause** (though not the sole cause, as sender identity also varies).
- **Exploratory `H3 @ M=5,000` Spanish (`h3_5k_eval.json`):** **FAIL** (`H3_5k_raw` Bilingual F1 `16.4%` `[13.1, 20.2]` vs Blind `19.5%`, lift `-3.1` pts `[-7.4, +1.1]`; 24 strictly non-cognate items `+1.1` pts `[-5.4, +7.1]`; `H3_5k_nostop` `11.9%`; `H3_5k_perm_control` `3.0%`). Sentence retrieval hit `90.4%` (`cos = 0.260`) and occasional topic traces crossed, but usable generative content did not under this word-layer sentence-mean linear map.
- **Moschella Relative Reps (`H2 @ M=5,000`):** **FAIL** generatively (`8.9%` F1, `RL = 0.081`; mid-layer sentence matching `1.3%` ret@1).
- **Mid-Layer `L/2` Sentence Matching (`350` fit / `150` held-out):** `H1 Hub` `76.7%` ret@1 / `100.0%` ret@5 (`cos = 0.419`) vs. direct pairwise `78.0% / 100.0%` (Random `0.0% / 2.0%`).

## Resource & Hygiene Rules
- Write **only** under `experiments/stranger/`. Never edit `src/`, `web/`, `results/`, `checkpoints/`, or `PLAN.md`.
- **Sequential 1-model-at-a-time execution:** Extract and cache activations one model at a time (`≤ 16–18 GB` peak RAM, well under the 40 GB alert threshold). Take lock `mkdir experiments/stranger/.gpu.lock` during any MLX run and release it immediately when done. Leave the running `neuralese-lab` server untouched.
- Every script supports `--limit N` for fast smoke verification. Save all raw predictions, prompts, and bootstrap stats to `experiments/stranger/results/`.
