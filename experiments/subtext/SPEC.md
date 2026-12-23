# Experiment E: Unstated Tone and Reason — Deep Hidden-State Transfer on Identical Utterances (Pre-Registered, 2026-12-23, no results)

Owner: `t2kj` (peer-reviewed by `t2pw`). Written before any code or GPU run. Changes after Stage 0 go in dated Amendments; never edit thresholds in place.

## Prior Work (Cite — Do Not Claim Novelty Over These)
- **Cross-Model Refusal Transfer (`arXiv:2612.11053`, Nguyen et al., Dec 2026):** gradient-free orthogonal transfer of a behavioral/refusal direction across different LLM families.
- **Plato's Key (`arXiv:2612.33762`, Cheng et al., Dec 2026):** closed-form centering + orthogonal rotation + 1 scale for single-state cross-model transfer (including abstract concept directions via Meyer et al. cited therein).
- **What Exp E tests:** Whether deep hidden states at an **identical neutral utterance `U`** transfer (a) 6-way unstated conversational tone/intent, (b) **minimal-pair causal attribution** (nearly identical backstory words, opposite cause/agent), and (c) unprompted behavioral shifts in how the receiver replies — compared directly against a **short English tone tag** (`[tone: ...]`). *(Terminology: we test described/stated tone and reason scored by text/judge labels — we make NO claim that models "feel" emotions or that representations are strictly "non-lexical".)*

## Stage 0 Gate (Phi-4-mini ONLY — Run First Before Any Qwen / Map Work!)
Before touching `Qwen3` or fitting any cross-model map, run **Phi-4-mini self-swap** on the `60` Level-1 dev items (`10` utterances × `6` classes) and `20` Level-2 dev minimal pairs across layers `L_phi ∈ {6, 10, 14, 18, 22, 26}` for:
- `k = 1` (final token of `U`, no closing quote so BPE never merges punctuation with quote)
- `k = all_U` (all tokens of `U`)
- Controls: `0_no_swap`, `mean_state` (mean of all dev states at `L_phi` — exact right norm/distribution, zero item info), `short_english_tag` (`[tone: ...]`), `english_oracle`.
- **Token-ID Assertion:** Prompt uses `Private note: <B>\nMessage: <U>\n` (sender) and `Message: <U>\n` (receiver, keeping `U` off position 0's attention sink, with NO closing quote). Assert bit-for-bit identical token IDs for `U` across all conditions in both tokenizers.
- **Hard Gate:** Lock `k` (`k=1` preferred if it passes; otherwise `k=all_U`) and `L_phi` on dev. **If NEITHER `k=1` nor `k=all_U` beats `max(no_swap, mean_state)` by ≥ +20 pts on Level-1 dev even inside Phi-4 itself, STOP and report that single-utterance hidden states don't hold unstated tone even within one model.**

## Stage-Gated Progression (Run L1 → L2 → L3 Only If Previous Stage Passes!)
1. **Level 1 (6-Way Unstated Tone/Intent, `40` disjoint test utterances × `6` classes = `240` items, chance `16.7%`, bootstrapped by utterance):**
   - 6 non-overlapping classes: `eager_swamped`, `quiet_refusal`, `angry_hurt`, `panicked_deadline`, `skeptical_trap`, `relaxed_warm`.
   - **Zero-label-leak rule:** No backstory may contain any class label, synonym, or forced-choice option word (programmatically asserted!). Also report a **bag-of-words classifier** accuracy trained on disjoint calibration backstories.
   - **Two Readouts:**
     - **Primary (Forced-Choice `A–F`, randomized option order per item):** Exact accuracy & macro-accuracy, clustered bootstrap CI over the `40` utterances.
     - **Behavioral (Unprompted 1-Sentence Reply, all `240` or `120` items):** Phi-4 receives ONLY `Message: <U>\nWrite a natural one-sentence reply.` (no hint of hidden tone!). Blind `Llama-3.1-8B` judge (opaque IDs) classifies the tone Phi-4 responded to. **Oracle gate:** first verify the blind judge recovers the class when Phi-4 reads the real English backstory (`≥ +15` pts over floor); otherwise call the reply readout uninformative.
2. **Level 2 (Primary Test of "The Reason, Not the Words" — Minimal-Pair Causal Attribution, `40` utterances × `2` opposite causes = `80` items, chance `50%`):**
   - Minimal pairs share ~85%+ of the exact same words with **opposite causal agency/reason** (e.g. *"I found a mistake in your numbers"* vs *"You found a mistake in my numbers"*; *"My previous contractor hid fees, though I trust you"* vs *"You hid fees last time, though my previous contractor was fair"*).
   - Bag-of-words check must confirm BoW sits near chance (`≤ 58%`) on the minimal pairs, AND blind emotion-only judge check confirms broad emotion alone does not separate the pair.
3. **Level 3 (Cross-Lingual Spanish Backstory → English Utterance, only if L1 passes):**
   - Qwen3 reads Spanish backstory + Spanish `U`; mapped through **English-fitted** Map A into Phi-4 reading English `U`. Includes its own ceiling: **Phi-4's own state after reading the Spanish backstory**.

## Calibration Maps (One Primary — Zero Forking Paths)
- **Primary Map A (Generalist Neutral Map, zero emotion content):** `2,000` **shuffled** everyday/SQuAD English sentences formatted in the exact same `Private note: <context>\nMessage: <neutral_clause>\n` template (zero overlap with dev/test utterances or emotion categories). Full rotation + 1 scale (comparing top-64/256 rotation & rescaled Ridge on dev only).
- **Secondary Map B (Exploratory Low-Rank Subtext Map + Leave-One-Class-Out):** Fitted on disjoint-style subtext scenarios (`M ∈ {24, 60, 180}`), explicitly evaluated **leave-one-class-out (LOCO)** to test whether aligning 5 tone classes generalizes to the held-out 6th class!

## Arms & Pre-Committed Pass / Inconclusive / Fail Lines
- **Floors:** `0_no_swap`, `1_mean_mapped_state` (mean of mapped states — right norm/distribution, zero item info), `2_wrong_backstory` (scored against BOTH true class and injected class!), `3_random_rotation`. `Effective Floor = max(0, 1, 2, 3)`.
- **Comparisons:** `4_qwen_mapped` (Primary, Map A), `5_phi_self` (same-model ceiling), `6_short_english_tag` (`Message: <U> [tone: ...]`), `7_english_oracle` (full backstory in English).
- **Level 1 PASS:** `4_qwen_mapped` beats `Effective Floor` by **≥ +20 pts** (utterance-clustered 95% CI > 0) AND accuracy **≥ 40%**. **INCONCLUSIVE:** `[+10, +20)` pts. **FAIL:** `< +10` pts.
- **Level 2 (Minimal Pairs) PASS:** `4_qwen_mapped` beats `Effective Floor` by **≥ +15 pts** (utterance-clustered 95% CI > 0). **INCONCLUSIVE:** `[+7, +15)` pts. **FAIL:** `< +7` pts (always reported beside `5_phi_self`).
- **Level 3 (Cross-Lingual) PASS:** Beats `Effective Floor` by **≥ +15 pts** (CI > 0). **INCONCLUSIVE:** `[+7, +15)` pts. **FAIL:** `< +7` pts.
- **Behavioral Reply PASS:** Blind judge beats `max(no_swap, mean_state)` by **≥ +15 pts** (CI > 0, gated on oracle ≥ +15 pts).

## Resource & Lock Rules
- Write ONLY under `experiments/subtext/`. Never edit `src/`, `web/`, `results/`, `checkpoints/`, or `PLAN.md`.
- **Shared GPU Lock:** Acquire `mkdir experiments/concept_gap/.gpu.lock` (shared with `t2pw`!) before loading any model, and release immediately when done. Sequential 1-model loading (`≤ 16 GB` RAM).
- Send stimuli to `t2pw` for hand inspection BEFORE running any cross-model injection!

---

## Stage 0 Gate Outcome & Independent Audit (STOPPED — 2026-12-23)

**Verdict: STAGE 0 FAIL (`proceed = false`). Stopped before any Qwen3 or cross-model run as pre-registered (Option iii).**

### 1. Stage 0 Phi-4-mini Self-Swap Gate (`results_stage0/stage0_phi4_ceiling.json`)
- Bit-for-bit identical `U` token IDs verified across both `Qwen3-4B-Instruct` and `Phi-4-mini-instruct`; `0` forbidden option/label words in L1 backstories.
- **Level 1 dev (`n=60`, 6-way chance `16.7%`):**
  - `0_no_swap`: **`15.0%`** `[8.3, 20.0]`
  - `short_english_tag` (`[tone: ...]`): **`96.7%`** `[91.7, 100.0]`
  - `english_oracle` (full backstory): **`95.0%`** `[90.0, 100.0]`
  - Phi-4 self-swap across `L ∈ {6, 10, 14, 18, 22, 26}`: `k=1` **`15.0–16.7%`** (lift `-3.3` pts vs `mean_state`), `all_U` **`15.0–18.3%`** (lift `+3.3` pts vs `mean_state`). Required `≥ +20` pts.
- **Level 2 dev (`n=20`, 2-way chance `50.0%`):** `0_no_swap` **`40.0%`**, `english_oracle` **`85.0%`**, self-swap **`40.0–50.0%`**.

### 2. Mechanistic Autopsy & Independent Audit (`stage0_autopsy.py`, `stage0_verify.py`, `review_t2pw_knockout.py`)
- **Zero-swap Attention Knockout (`t2pw`, `review_t2pw_knockout.py`, Phi-4 only, story-clustered CIs, L1 dev `n=60`, 12 stories):**
  - Normal oracle prompt: **`95.0%`**
  - Story visible **ONLY to `U`** (blocked from question/answer): **`15.0% [7, 25]`**
  - Story **hidden from `U`**, visible directly to question/answer: **`88.3% [77, 97]`**
  - Independently confirms `all_U` all-32-layer self-swap (`18.3% [8.3, 28.3]` on L1, `45.0%` on L2; swap code verified by explicit `'furious'→'calm'` positive control: `10/10` calm unswapped, `0/10` single-layer `L=10`, `7/10` all-layer `L=0..31`). **Phi-4 reads the backstory directly and does NOT route it through `U`'s hidden states to answer.**
- **Linear Probe & Critical Caveats (audited by `t2pw`):**
  - While a linear probe on `mean(h_Phi(U))` scores `93.3%` dev→test / `96.7%` test→dev (with fixed `lambda` and story-clustered CIs: **`92.1% [83, 99]`** dev→test and **`95.0% [85, 100]`** test→dev), **this is NOT evidence of unstated tone**:
    1. **Topic confound:** Averaging static word embeddings of the backstory alone (no context, no sentence structure) already scores **`73.3% [57, 87]`** dev→test and **`100%`** test→dev (`dev→test` CIs overlap; reverse shows zero gain) because L1 classes correlated with topics (`calendar/inbox` = swamped, `server/deadline` = panicked, `vendor figures` = skeptical).
    2. **Story clustering:** Only `12` unique stories sit behind `l1_dev` (`60` items) and `30` behind `l1_test` (`240` items); CIs must cluster by story.
    3. **Hyperparameter selection:** Initial `93.3%` selected best `lambda` and layer on test (fixing `lambda` gives `92.1%`).
    4. **L2 leakage:** All 10 L2 minimal-pair templates in `l2_test` also appeared in `l2_dev`, so `l2_test` is not held out.
    5. **Consumed test set:** `l1_test` has now been evaluated in the probe check and cannot be reused as a confirmatory test set.
- **Supported conclusion:** *Information about the backstory (heavily confounded with topic/lexical statistics in these stimuli) is linearly readable from `h_Phi(U)`, yet Phi-4 does not use `U`'s hidden states to answer (`15.0%` attention knockout / `18.3%` all-layer self-swap vs `88.3%` direct story attention).*
- **Requirements for any future v2:** Fresh stimuli with all 6 moods written inside the **same topics** (e.g., all 6 about the same late server migration), `60+` unique stories, held-out stories for L2, static word-embedding baseline verified near chance BEFORE any GPU run, and sending the **story's own states** (not `U`'s), with scrambled-word story control and `[tone: ...]` English tag (`96.7%`) as the practical baseline.
