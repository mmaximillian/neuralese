# Thread 5 (`event_boundary`) — Adversarial Pre-Run Audit r1 (`ev-helium`)

**Verdict: SIGNED (for Stage 0 smoke + Stage 0 full run).**
Stage 1 code + its lock file require a separate `ev-helium` audit before any Stage 1 GPU run (per `SPEC.md` §7).

---

## Independent Verification Performed (CPU Only, Zero GPU Use)
1. **Bit-for-bit rebuild:** Copied `build_data.py` to scratch directory and rebuilt `data.jsonl` and `splits.json`:
   - `data.jsonl`: EXACT match (`6cdd06241fdb0b32f20ceaa111fb31a3958e8586ccfaf71064c6044b1751a876`)
   - `splits.json`: EXACT match (`8c1989cfb494163a35d7ffdede464938e274e5d3733e8e7fef1018286dbfae29`)
2. **LOCK.json hashes:** All 5 locked files match `LOCK.json`:
   - `SPEC.md`: `ed56bddf...` ✓
   - `build_data.py`: `ba36f108...` ✓
   - `common.py`: `7cda2028...` ✓
   - `stage0.py`: `76df668c...` ✓
   - `gates0.py`: `6c7828b6...` ✓
3. **Data hashes in `common.py`:** `DATA_SHA`, `TEST_ID_SHA`, and `TEST_CONTENT_SHA` all verified against `data.jsonl` and `splits.json` (`test` IDs `c7383f5c...`, `test` content `6915db4c...`).
4. **Non-cognate, zero-digit, zero-proper-name, grammar & split checks:**
   - `digits = 0`, `mid_caps = set()`, `dormido = 0`, `found_manual = set()`
   - `max_gold_es_sim = 0.429` (`hall`/`pasillo`), `max_any_es_word_sim = 0.571` (`apron`/`pasaron`), `prefix3 = []`
   - Manual review of all 102 remaining EN/ES nouns (21 train, 32 val, 49 test): clean, no hidden cognates.
   - `train`/`val`/`test` strictly disjoint on EN golds, ES answers, and templates; `foil != gold` and `foil_es != answer_es` on all rows.
5. **Calibration overlap matches `SPEC.md` §2 exactly:** `test` has 49 unique answer words; **24/49** appear in `calibration_en.json["train_sentences"]` (**241/480** questions), and **18/49** Spanish nouns appear in `calibration_es_5k.json["train_sentences"]`.
6. **`wrong_story` zero-overlap verified on all splits:** `0/40` train, `0/60` val, `0/120` test share any gold answer **or** any template.
7. **Fixes F1–F5 & Stage 0 code review:**
   - **F1:** 10 manual cognates/loanwords dropped, `se durmió` fixed, `TEST_CONTENT_SHA` enforced in `common.py`. ✓
   - **F2:** `wrong_story()` selects zero-answer-overlap, preferring zero-template-overlap (achieved 0/0 on all splits); `wrong_story_id` logged in raw JSONL. ✓
   - **F3:** `GX_LAYERS = (8, 10, 12, 14, 16, 20, 24)` covers `L12–L24`. ✓
   - **F4:** `X_WORD_PASS` vs `X_PASS` (requires binding `correct - named_foil` CI > 0 under all 3 clusterings); explicit paired `deep_en_fit - L0_es_fit` comparison; Qwen3 translation of `calibration_es_5k.json` disclosed. ✓
   - **F5:** `gates0.py` logs `SETUP`/`FACT`/`CLOSE` hit fractions (`detected_positions`) and distinguishes `GB_SENTENCE_END` (gate) vs `GB_EVENT_BOUNDARY` (beats `random_ends`, CI > 0); Stage 1 derangement, 4-event `short_english` prompt, calibration overlap splits, separate Stage 1 audit, and §8 shared-sentence-pool limitation all in place. ✓
   - **Engine, lock, memory, time:** `test_engine_r1.txt` passed (layer-0 splice identity, 4D boolean mask blocking, real-token assertion, lock release). `MEM_LIMIT=15 GB`, `CACHE_LIMIT=2 GB`, `HARD_MLX=18 GB` (`active + cache` and `peak`), `HARD_RSS=20 GB`, `NO_LOCK_AFTER=23:00 ET`, `STOP_AT=23:10 ET`, signal handlers restored in `finally`. `--smoke` returns strictly `train` rows (`tr[:3]`, `tr[3:6]`). ✓

## Authorized Next Step
Run train-only `--smoke` first (`out_smoke/`), inspect memory + speed + `gates0.py --smoke`, then run Stage 0 (`stage0.py` + `gates0.py`) under the shared GPU lock. Send raw output path + `gates0.json` + peak memory summary to `ev-helium` for independent recount directly from `raw_stage0.jsonl`. Do NOT run any Stage 1 GPU job before separate audit/sign-off.
