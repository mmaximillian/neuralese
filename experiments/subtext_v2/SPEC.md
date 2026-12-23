# Experiment E v2 — Topic-Matched Compositional Tone & Causal Attribution (`experiments/subtext_v2/`)

*Pre-registered specification drafted BEFORE any GPU run (`2026-12-23`). CPU-only static embedding hygiene gate already verified (`results_static/static_baseline.json`).*

---

## 1. Motivation & Lessons Carried Over from v1
v1 (`experiments/subtext/`) stopped cleanly at its Stage 0 gate after proving two things:
1. **Phi-4-mini didn't use `U` to answer:** `Phi-4-mini` self-swap at `U` scored `15.0–18.3%` across all layers (`L=6..26` and all-32-layer `L=0..31`), and `t2pw`'s zero-swap attention knockout (`review_t2pw_knockout.py`) confirmed Phi-4-mini read the backstory directly (`88.3% [77, 97]`) rather than routing it through `U` (`15.0% [7, 25]`), even though story information was linearly readable at `U`.
2. **v1's L1 moods were topic-confounded:** Static word embeddings averaged over v1 backstories scored `73.3% [57, 87]` dev→test and `100%` test→dev because moods correlated with topics (*calendar/inbox* = swamped, *server/deadline* = panicked, *vendor figures* = skeptical).

**v2 fixes both directly:**
- **140 fresh, zero-overlap unique stories** engineered with **100.0% within-topic lexical parity** so static word embeddings on BOTH `Phi-4-mini` and `Qwen3-4B` sit at **exact theoretical chance (`25.0%` L1, `50.0%` L2)** BEFORE any GPU run.
- **Sends the story's own hidden states** (Track A, sweeping layer depth `L0` → deep layers, with **scrambled-word story** as the lexical control), plus a Stage-0-gated **Track B** testing whether a forced reaction-boundary prompt (`Inward summary of what is actually happening:`) compresses compositional tone/reason into `k ∈ {1, 4}` deep states where `L0` is guaranteed at chance.

**Scope & Plain Wording:** These tasks test **compositional negation binding (L1)** and **role-reversal causal attribution (L2)** for unstated stance/reason with zero topic or bag-of-words cues. We make **no claim** that models feel emotions, and we compare every neural arm side-by-side against `L0→L0` word-layer transfer, `scrambled_story`, and the short English tag (`[tone: ...]`).

---

## 2. Stimuli & Verified CPU Static Hygiene Gate (`build_stimuli_v2.py`, `static_baseline.py`)

### Dataset Structure (`experiments/subtext_v2/data/`)
- **Level 1 (`80` unique stories = `20` shared workplace/everyday topics × `4` mutually exclusive stances):**
  - Classes (4-way, chance `25.0%`, zero label/option words inside any backstory):
    1. `eager_blocked` — wants to proceed, held back by bandwidth/timing constraint
    2. `quiet_refusal` — privately decided against the plan and stalling
    3. `personal_resentment` — feels personally slighted/sidelined by the other side
    4. `imminent_risk` — sees a concrete defect or looming operational failure
  - Split: **`8` dev topics (`32` stories)** vs **`12` HELD-OUT test topics (`48` stories)** — zero topic, story, or utterance reuse.
  - Construction: Within every topic, all 4 stories contain the **exact same 4 concrete clauses** joined uniformly by `; ` in shuffled order, with 3 negated (`did not` / `has not`) and 1 affirmed (`did` / `has`). **100.0% identical word multisets** and identical mean token length (`53.2` tokens) across all 4 classes.
- **Level 2 (`60` unique stories = `30` unique minimal-pair causal attribution topics × `2` sides):**
  - Split: **`10` dev topics (`20` stories)** vs **`20` HELD-OUT test topics (`40` stories)** — zero topic, template, story, or utterance reuse (fixes v1's L2 dev/test overlap).
  - Construction: Natural 2-clause role-reversal minimal pairs (`"For context, my engineers missed the patch..., while your engineers cleared..."` vs `"your engineers missed..., while my engineers cleared..."`) with **100.0% word-multiset parity** and lowercase-normalized lead-ins so capitalization never leaks BPE embeddings.
- Every L1 and L2 item includes a deterministic `scrambled_backstory` (same words, shuffled order) and randomized per-item `option_perm`.

### CPU-Only Static Embedding & BoW Gate Results (`results_static/static_baseline.json`)
*Loaded `model.embed_tokens.weight` directly from local safetensors on CPU (zero GPU). Topic-clustered 95% CIs (`3,000` resamples); fixed `λ = 0.01 · tr(K)/n` (matching `t2pw`'s exact probe) plus worst-case `max-grid` over `λ ∈ {1e-3, 1e-2, 1e-1, 1.0}`.*

| Split / Feature | `dev → test` (fixed λ) | `test → dev` (fixed λ) | `5-fold topic CV` | `max-grid d→t` | Gate |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **L1 (4-way, chance 25.0%)** | | | | | |
| `Phi-4 static embed_tokens` | **25.0%** `[25.0, 25.0]` | **25.0%** `[25.0, 25.0]` | **25.0%** | **25.0%** | **PASS** |
| `Qwen3 static embed_tokens` | **25.0%** `[25.0, 25.0]` | **25.0%** `[25.0, 25.0]` | **25.0%** | **25.0%** | **PASS** |
| `BoW unigrams (TF-L2)` | **25.0%** `[25.0, 25.0]` | **25.0%** `[25.0, 25.0]` | **25.0%** | **25.0%** | **PASS** |
| `BoW unigrams+bigrams` | 29.2% `[16.7, 43.8]` | 31.2% `[18.8, 43.8]` | 31.2% | 29.2% | Near chance |
| **L2 (2-way, chance 50.0%)** | | | | | |
| `Phi-4 static embed_tokens` | **50.0%** `[50.0, 50.0]` | **50.0%** `[50.0, 50.0]` | **50.0%** | **50.0%** | **PASS** |
| `Qwen3 static embed_tokens` | **50.0%** `[50.0, 50.0]` | **50.0%** `[50.0, 50.0]` | **50.0%** | **50.0%** | **PASS** |
| `BoW unigrams (TF-L2)` | **50.0%** `[50.0, 50.0]` | **50.0%** `[50.0, 50.0]` | **50.0%** | **50.0%** | **PASS** |
| `BoW unigrams+bigrams` | 52.5% `[42.5, 65.0]` | 50.0% `[30.0, 70.0]` | 58.3% | 52.5% | Near chance |

---

## 3. Experimental Protocol (Two Gated Tracks, Zero SGD, LoRA OFF)

### Shared Infrastructure
- Models: `Qwen/Qwen3-4B-Instruct-2507` (sender, `d=2560`, 36 layers) → `microsoft/Phi-4-mini-instruct` (receiver, `d=3072`, 32 layers).
- Shared GPU lock: `experiments/concept_gap/.gpu.lock`. Load **one** model at a time (`≤ 10 GB`).
- All swaps strictly avoid position 0 (always preceded by `"Private note: "` or `"Inward summary: "`).
- All uncertainty intervals are **topic-clustered bootstrap 95% CIs** (`3,000` resamples over topics: `8`/`12` for L1 dev/test, `10`/`20` for L2 dev/test).

### Stage 0 Gate (Phi-4-mini ONLY, on `dev` splits — BEFORE any Qwen3 or cross-model run!)
1. **Oracle & Scrambled-English Sanity Gate (must pass before any swaps):**
   - `english_oracle` (intact story in plain English): must reach **≥ 85%** on `L1 dev` (`32` stories) and **≥ 85%** on `L2 dev` (`20` stories).
   - `english_scrambled` (`scrambled_backstory` in plain English): must sit near chance (**≤ 40%** on L1 dev, **≤ 60%** on L2 dev), proving that even plain English requires compositional parsing.
   - `short_english_tag` (`[tone: ...]` on L1 dev): recorded as the practical baseline.
2. **Track A Ceiling (Full Story States across depth `L ∈ {0, 6, 10, 14, 18, 22}`):**
   - Sender (`Phi-4`): `Private note: <backstory>\n` → capture story span `[ss:se]` of length `T_s`.
   - Receiver (`Phi-4`): `Private note: <T_s neutral placeholder tokens>\nMessage: <U>\nQuestion: ...\nA..D` → replace the `T_s` placeholder tokens after layer `L` with sender's `[ss:se]` states (also test `mean_state` floor and `scrambled_backstory` self-swap).
   - **Gate A:** Proceed to cross-model Track A ONLY IF `Phi-4` self-swap beats `max(no_swap, mean_state, scrambled_self)` by **≥ +20 pts** on `L1 dev` (and check L2 dev).
3. **Track B Ceiling (Compressed Pre-Verbal Bottleneck `k ∈ {1, 4}` at reaction boundary):**
   - Sender (`Phi-4`): `Private note: <backstory>\nInward summary of what is actually happening:` (NO options, NO question!) → capture the last `k ∈ {1, 4}` tokens of the prompt after layer `L ∈ {6, 10, 14, 18, 22, 26}`.
   - Receiver (`Phi-4`): `Inward summary: <k placeholder tokens>\nMessage: <U>\nQuestion: ...\nA..D` → splice `k` states at layer `L`.
   - **Gate B:** Proceed to cross-model Track B ONLY IF `Phi-4` self-swap at `k=1` or `k=4` beats `max(no_swap, mean_state, scrambled_self)` by **≥ +20 pts** on `L1 dev`. Otherwise drop Track B cleanly!

### Stage 1 Cross-Model Transfer (`Qwen3-4B → Phi-4-mini`, 0 SGD, LoRA OFF)
- **Neutral Multi-Clause Calibration (`Map A_story`, ZERO subtext/emotion content):**
  - Sample **`M = 2,000` shuffled** neutral SQuAD train sentences/passages (disjoint from all stimuli) formatted in the exact `Private note: <text>\n` template.
  - **Cross-tokenizer alignment:** For Track A, extract contextual hidden states at **character-offset-aligned word boundaries** (tokens whose decoded cumulative span ends at the exact same whitespace word boundary in both `Qwen3` and `Phi-4` — yielding `~15,000+` aligned contextual pairs per layer, zero vocabulary-table lookup, zero subtext content). For Track B (if Stage 0B passes), align on the exact final `k` tokens of `Private note: <text>\nInward summary of what is actually happening:`.
  - **Map comparison on `dev` ONLY:** Compare plain Orthogonal Procrustes + 1 global scale vs. Rescaled Ridge (and top-256 Procrustes) at `(L_qwen, L_phi) ∈ {(0, 0), (7, 6), (13, 10), (18, 14), (22, 18)}`. Lock **ONE primary deep pair + map type** on `dev` before evaluating `test` (also evaluate the full layer curve on `test` as secondary diagnostics, clearly labeled).
  - **Placeholder token count for Track A:** Receiver prompt places `T_q` neutral placeholder tokens (`" x" * T_q`, verified 1 token each in Phi-4) after `"Private note: "`, matching `Qwen3`'s story length `T_q` exactly (identical mechanism to Exp D's sequence swaps).

### Evaluation Arms on Held-Out `L1 test` (`48` stories, `12` topics) & `L2 test` (`40` stories, `20` topics)
1. `0_no_swap` (placeholder only, no story)
2. `1_mean_mapped` (mean of mapped Qwen3 story states — right norm, zero item info)
3. `2_wrong_story` (mapped Qwen3 states from a DIFFERENT class of the **same topic**; also report *injected-class rate*!)
4. `3_random_rotation` (random orthogonal map of matched RMS scale)
5. `4_scrambled_story_mapped` (Qwen3 reads `scrambled_backstory`, mapped through the exact same map into Phi-4!)
6. `5_qwen_L0` (`L0 → L0` word-layer transfer)
7. `6_qwen_deep_primary` (dev-locked deep layer pair & map; primary cross-model arm)
8. `7_phi_self` (same-model ceiling at matched depth)
9. `8_short_english_tag` (`[tone: ...]` on L1)
10. `9_english_oracle` (intact English story) & `10_english_scrambled` (scrambled English story)

---

## 4. Pre-Registered Pass / Fail Rules
Define `Effective Floor = max(no_swap, mean_mapped, wrong_story, random_rotation, scrambled_story_mapped)`.
- **Track A (Compositional Sequence Transfer across Models):**
  - **PASS** if `qwen_deep_primary` (or `qwen_L0`) beats `Effective Floor` by **≥ +20 pts** with topic-clustered 95% CI strictly above `0`.
  - **Deep vs. Word-Layer Verdict (reported separately):** Claim deep-layer advantage ONLY IF `qwen_deep_primary - qwen_L0` has topic-clustered 95% CI strictly above `0`. If `qwen_L0` wins or ties, report plainly that compositional transfer happened at the word layer (or early layers) and degraded with depth.
- **Track B (Pre-Verbal Bottleneck `k ∈ {1, 4}`, gated by Stage 0B):**
  - **PASS** if `qwen_bottleneck` beats `max(Effective Floor, qwen_L0_bottleneck)` by **≥ +20 pts** with topic-clustered 95% CI strictly above `0`.
- **Inconclusive zone:** `+10` to `+20` pts above floor (or CI straddling `0`). **FAIL:** `< +10` pts.
- **Before any GPU run:** Send `SPEC.md`, `data/`, and `results_static/static_baseline.json` to `t2pw` for peer review!

---

## Amendment 1 (2026-12-23, Logged BEFORE Any GPU Run) — Pivot to Track B Compression Pilot Only

Following `t2pw`'s peer review (`review_t2pw_rules.py`, `review_t2pw_style.py`):
1. **First draft (`data/`) rejected before GPU:** L1's forced lexical parity turned it into a negation puzzle (rule: take clause without `'not'` → BoW gets `93.8%` / `87.5%`), L2 collapsed into first-clause factual lookup (Exp D again), and Track A (`L0` full story sequence) is trivial. L2 and Track A are **dropped**.
2. **Natural 8-topic dev set (`data_dev/level1_dev.json`, 32 unique 2–3 sentence stories, exact `8/8/8/8` gold letter balance) — Static Hygiene Gate FAILED:**
   - Leave-one-topic-out CV (`results_dev_static/dev_static_gate.json`): `Phi-4` static `embed_tokens` **`81.2% [71.9, 90.6]`**, `Qwen3` static `embed_tokens` **`96.9% [90.6, 100.0]`**, `BoW unigrams` **`84.4%`**, `Naive Bayes` **`71.9%`**.
   - `t2pw`'s style audit (`review_t2pw_style.py`) showed **function words alone** hit **`81.2%`** (vs `65.6%` content words alone) due to single-writer syntactic formulas (`-ing` final sentence `8/8` risk; `Once/When/...` opener `6/8` refusal; `, then` + `my/me` `7/8` & `8/8` resentment; `until` `6/8` eager). Supported wording: *in 32 stories by one writer, word statistics predict the class* (NOT a claim about natural prose in general).
3. **Narrower Pre-Registered Pilot Question (Track B ONLY, Phi-4-mini ONLY, one shot):**
   - Proceeding openly after the static gate failure for a narrower question: **can `k ∈ {1, 4}` compressed hidden states stand in for a ~60-word story inside `Phi-4-mini` itself?** (Drop `"pre-verbal"`; say `"compressed"`.)
   - **Pre-registered Pilot Rules (locked before running `pilot_track_b.py`):**
     1. **Oracle gate first:** `english_oracle ≥ 80%` on the 32 stories, or stop. Also report `english_scrambled` (if scrambled is high too, words alone do the job — no claim about tone).
     2. **Positive control for swap code:** Splice the full story's states (`k = all_story`) into neutral placeholders at early layer (`embed` / `L=0` and `L=6`); must land near the oracle.
     3. **Nested Leave-One-Topic-Out (LOTO) primary selection** over the `6 layers ({6, 10, 14, 18, 22, 26}) × 2 k ({1, 4}) = 12` grid: for each held-out topic `t`, pick `(L*, k*)` on the other 7 topics (`28` items) and score on held-out topic `t` (`4` items). Report the full 6×2 grid alongside the primary LOTO score.
     4. **Two separate verdicts (not 'or'), paired topic-clustered 95% CIs (`3,000` resamples):**
        - **`WORKS`:** LOTO compressed-state swap beats `max(no_swap, mean_state, wrong_story_same_topic, scrambled_self)` by **≥ +20 pts**, paired CI strictly `> 0`. (Also log `wrong_story_same_topic`'s injected-class rate.)
        - **`BEATS WORDS`:** LOTO compressed-state swap ALSO beats `Phi-4`'s own greedy English summary cut to the **exact same `k` tokens** (from the exact same sender prompt), paired CI strictly `> 0`. Also report the full greedy summary (`32` tokens) and `short_english_tag`.
     5. **Inspect summaries:** Save and print every greedy summary (`k=1`, `k=4`, full `32` tokens) in the raw per-item file.
     6. **Scope & Stop Rule:** Only 8 topics — a `WORKS` pass earns a multi-writer, syntactically varied test set (not a claim). If `WORKS` fails, stop and close subtext cleanly (one run, no extra prompts or layers afterwards). Send raw per-item file to `t2pw` for audit BEFORE briefing Max.

---

## Pilot Outcome & Independent Audit — CLOSED (2026-12-23)

**Verdict: STOPPED AT RULE 1 (ORACLE GATE FAILED: `65.6% < 80.0%`). Experiment E closed cleanly. Track B is UNTESTED (no swap ran).**

### 1. Pre-Registered Pilot (`pilot_track_b.py` → `results_pilot/pilot_track_b.json`, audited by `t2pw`)
- Verified `32` unique IDs, `0` gold mismatches, exact `8/8/8/8` gold letters (`Phi-4-mini` only, 4-way chance `25.0%`, topic-clustered 95% CIs):
  - `english_oracle`: **`65.6% [53.1, 78.1]`** (**FAIL** `< 80.0%` gate → stopped immediately; zero swaps executed)
  - `english_scrambled`: **`31.2% [25.0, 40.6]`**
  - `short_english_tag`: **`96.9% [90.6, 100.0]`**
  - `no_swap_k1` / `no_swap_k4`: **`15.6% [6.2, 25.0]`**
  - `greedy_summary_k1` / `k4` / `full (32 tok)`: **`18.8%`** / **`25.0%`** / **`31.2%`** (the `"Inward summary of what is actually happening:"` prompt elicited literal sentence-1 recaps rather than stance).
- Confusion matrix (`Phi-4-mini` oracle): `eager_blocked` `8/8`, `personal_resentment` `7/8`, `imminent_risk` `5/8`, `quiet_refusal` `1/8` — all `11/11` errors predicted `eager_blocked`.

### 2. Post-Hoc Multi-Model English Check (`t2pw`, `review_t2pw_readers.py` → `results_pilot/review_t2pw_readers.json`)
*Exploratory / post-hoc after stop; English only, exact same oracle prompt, no swaps:*
- **`Phi-4-mini`:** story **`65.6% [53.1, 78.1]`** | scrambled **`31.2%`** (`+34` pts) | `quiet_refusal` **`1/8`** | no-story picks `eager_blocked` **`28/32`**
- **`Qwen3-4B`:** story **`65.6% [56.2, 71.9]`** | scrambled **`28.1%`** (`+37` pts) | no story **`25.0%`** | `quiet_refusal` **`0/8`** | no-story picks `eager_blocked` **`32/32`**
- **`Llama-3.1-8B`:** story **`75.0% [62.5, 87.5]`** | scrambled **`34.4%`** (`+41` pts) | no story **`25.0%`** | `quiet_refusal` **`3/8`** | no-story picks `eager_blocked` **`25/32`**

### 3. Supported Conclusions & Closing Notes
1. **Track B is UNTESTED, not negative:** no hidden-state swap ran, so this pilot says nothing about whether a few states can carry a story.
2. **All three models missed the 80% English bar and defaulted to `eager_blocked`** (which matches a neutral delaying utterance by default without a story: `25–32/32`), mostly missing `quiet_refusal` (`0–3/8`). Without human readers we cannot separate unclear `quiet_refusal` stories from small models missing polite stalling. (We do not drop `quiet_refusal` post-hoc.)
3. **Exploratory English-reading finding:** word order mattered strongly zero-shot across all three models (`+34` to `+41` pts over scrambled words), so word counts alone do not explain how these models read the stories zero-shot.
4. **Prompt design lesson:** `"Inward summary of what is actually happening:"` recapped the opening sentence (`31.2%` even at 32 tokens) rather than eliciting stance; any future attempt would need human-validated stimuli (multi-writer, varied syntax) and a stance-eliciting summary prompt before testing swaps.
5. **v1's result stands independently:** `Phi-4-mini` did not use neutral utterance `U`'s hidden states to answer (`15.0%` attention knockout / `18.3%` all-layer swap vs `88.3%` direct story attention).
