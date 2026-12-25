# Thread 5 (`event_boundary`) — Adversarial Pre-Run Audit r0 (`ev-helium`)

**Status: HOLD — 5 required fixes before Stage 0 sign-off. Do NOT take GPU lock yet.**

I audited `SPEC.md`, `build_data.py`, `common.py`, `stage0.py`, `gates0.py`, `test_engine.py`, `data.jsonl`, and `splits.json` (plus read-only overlap checks against `experiments/stranger/data/calibration_en.json` and `calibration_es_5k.json`).

---

## Verified Clean (PASS)
- **Hashes verified:** `data.jsonl` (`480b9e9c...`), test IDs (`c7383f5c...`), test content (`0ec3ee6d...`), train/val ID & content hashes all match `splits.json`.
- **Zero digits & zero proper names:** `digit_hits = 0`, `mid_sentence_caps = set()`.
- **Split disjointness:** `train`/`val`/`test` have zero overlap on English golds, Spanish answers, and templates; `gold_in_question_words = set()`; `foil_overlap_issues = 0`; `bad_foil = 0`.
- **Edit-sim non-cognate filter executed as coded:** `max_gold_es_sim = 0.429` (`hall`/`pasillo`), `max_gold_any_es_word_sim = 0.571` (`cabinet`/`camino`), `prefix3_hits = []`. (See **F1** for etymological cognates that slipped past `< 0.5`!)
- **Memory caps & hard stop:** `MEM_LIMIT=15 GB`, `CACHE_LIMIT=2 GB`, `HARD_MLX=18 GB`, `HARD_RSS=20 GB` (`ru_maxrss` verified bytes on `darwin`), `NO_LOCK_AFTER=23:00 ET`, `STOP_AT=23:10 ET`, Llama-3.1-8B excluded cleanly, atomic `mkdir` lock with `rmdir` in `finally`.
- **Smoke isolation:** `load_rows(..., smoke=True)` returns strictly `train` rows (`tr[:3]`, `tr[3:6]`). Note `raw_stage0.jsonl` in `out_smoke/` labels `tr[3:6]` as `"val"`, so smoke must never be cited.
- **Splicing & masking logic:** `surp` alignment (`surp[ends[i-1]+1 : ends[i-1]+6]`), `GAP_ID` assertion on state arms, and per-question averaging of 5 seeds before bootstrap in `gates0.py` are all correct.

---

## Required Fixes (Blocking Sign-Off)

### F1. Five clear etymological/phonetic cognates slipped past edit-sim `< 0.5`
Manual scan of all 112 EN/ES pairs found cognates that violate "strictly non-cognate":
- **test (25/480 Qs, 5.2%):** `cave`/`cueva` (sim=0.40), `jacket`/`chaqueta`, `market`/`mercado`
- **val (9/240 Qs, 3.8%):** `school`/`escuela` (sim=0.43)
- **train (11/160 Qs, 6.9%):** `tower`/`torre` (sim=0.40)

(Borderline to disclose, optional drop: `kitchen`/`cocina` [val], `goose`/`ganso` [train].)

**Fix:** Drop (or replace) those 5 pairs in `build_data.py`, regenerate `data.jsonl` + `splits.json`, and update hashes in `common.py` and `SPEC.md` (and verify `TEST_CONTENT_SHA` in `common.py` too, alongside `DATA_SHA` and `TEST_ID_SHA`). While regenerating, also fix the minor Spanish gender glitch in `place2` (`"se quedó dormido"` → `"dormida"` for the 7 feminine roles; currently 9 occurrences such as `"La viuda se quedó dormido en la playa."`).

### F2. `wrong_story` (`S[(i+1)%len(S)]`) contains the target answer word on 8–19% of questions
Because adjacent stories often share a template/answer from the same split:
- `train`: **30/160 (18.8%)** same answer, 62/160 (38.8%) same template
- `val`: **28/240 (11.7%)** same answer, 56/240 (23.3%) same template
- `test`: **40/480 (8.3%)** same answer, 70/480 (14.6%) same template

With `G0` capping `wrong_story <= 20%`, this injects avoidable noise and weakens the floor.

**Fix:** Select each story's `wrong_story` deterministically as the first `S[(i + offset) % len(S)]` (`offset >= 1`) that shares **zero** gold answers (and ideally zero templates) with `S[i]`, asserting no overlap (or if impossible on tiny `train`, minimizing overlap and logging the exact rate).

### F3. `GX_LAYERS = (8, 10, 12, 14, 16)` omits `L20` and `L24`
`BIO_THREADS_PLAN.md` proposes testing deep layers `L12–L24`, yet `stage0.py` stops at `L16` (halfway through Phi-4-mini's 32 layers).

**Fix:** Expand `GX_LAYERS` to `(8, 10, 12, 14, 16, 20, 24)` (marginal cost: `own_all` only; `GB` already runs 20 and 24).

### F4. Stage 1 `X PASS` must require binding (`correct - named_foil` CI > 0)
In a 2-event same-template pair, a **bag-of-words** transfer that completely loses who-did-what binding can score ~50% correct **and** ~50% `named_foil` (`diff ≈ 0`), sailing past `+15` over blind (`0%`).

**Fix:** Split/tighten the Stage 1 verdict in `SPEC.md` §5:
- Require `correct - named_foil` 95% CI > 0 (all 3 clusterings) for **`X PASS`** (or formally distinguish `X_WORD_PASS` from `X_BINDING_PASS` — never claim situation-model / QA transfer without binding!).
- Upgrade `deep_en_fit - L0_es_fit` from "reported" to an **explicit paired comparison with CIs** (all 3 clusterings), and disclose in `SPEC.md` that `calibration_es_5k.json` was translated by `Qwen/Qwen3-4B-Instruct-2507` itself.

### F5. `GB` sentence-type breakdown & `SPEC.md` §5 control tightening (answering Q1–Q4)
- **Q1 (`GX >= 60%`, `+40`):** Keep strict as drafted (just add `L20, L24`).
- **Q2 (missing/weak floors):**
  - `L0_sentmean_es_en`: note in `SPEC.md` that direct pairwise Qwen(ES)→Phi(EN) sentence-mean mapping is *stronger* than Exp A's `H3-5k` hub (no hub bottleneck).
  - `sentence_permuted`: specify a fixed **derangement** (no sentence paired with itself) and verify token-pairing logic does not collapse into pure NaN/empty alignment.
  - `short_english`: prevent an Exp E v2 strawman (translating only the opening sentences and hitting the 30% cap!). Specify a concise 4-event summary prompt capped at `floor(0.30 * n_phi_tokens)`, and plan to report how many of the 4 events survive.
  - **Calibration overlap (measured read-only on current data):** `cal_en["train_sentences"]` contains **11/27 train, 19/42 val, 29/64 test** English golds (`35/64 = 55%` test golds are unseen!), and `cal_es_5k["train_sentences"]` contains **12/22 train, 15/34 val, 18/56 test** Spanish answers (`38/56 = 68%` unseen!). Pre-register reporting primary `X` accuracy split by **both** `en_in_cal_en` and `es_in_cal_es` (for ES-fit arms).
  - Note: Stage 1 script + `LOCK_stage1.json` will require its own pre-run check before any Stage 1 GPU run.
- **Q3 (`detected` boundary detector):** Because `SETUP` (12 strings) and `CLOSE` (10 strings) are fixed while `FACT` holds novel template+noun tokens, `FACT` starts may dominate surprisal peaks — causing `detected` to pick **`SETUP` ends (before the fact is even read!)**. Add to `gates0.py`:
  1. Print the fraction of selected positions in each sentence type (`SETUP` / `FACT` / `CLOSE`, i.e., `sentence_idx % 3`) plus true-event-end hit rate.
  2. Explicitly label the two levels of `GB`: **`GB_SENTENCE_END`** (beats `random_mid` & `uniform`) vs **`GB_EVENT_BOUNDARY`** (also beats `random_ends`, CI > 0).
- **Q4 (shared `SETUP`/`CLOSE` across splits):** Acceptable for frozen `X`, but for `GB` those 12/10 strings repeat identically in `train` and `val` — add one line to `SPEC.md` §8 ("What we will not claim") stating `detected`'s surprisal behavior is coupled to this fixed `SETUP`/`CLOSE` pool.

---

## Minor Notes (Non-Blocking, fix while editing)
- `common.py` `grade()`: handle `"goose"` → `"geese"` (train only), and consider logging `named_foil_es` (Spanish foil word) in Stage 1.
- `common.py` `gpu_lock()`: save/restore previous signal handlers in `finally`.
- Run `test_engine.py` on CPU once after edits (confirms the 4D boolean attention mask works with `mlx_lm.models.phi3` before taking the GPU lock).
- Add `splits.json` (or `TEST_CONTENT_SHA`) check to `common.py`.
- Re-send updated `SPEC.md` + `LOCK.json` hashes + `test_engine.py` output for quick r1 sign-off.
