# Thread 5 (`event_boundary`) — Adversarial Audit r2: Amendment 1 (`ev-helium`)

**Verdict: SIGNED (for `--pilot` on `train`, followed by full Stage 0).**
Stage 1 code + its lock file still require a separate `ev-helium` audit before any Stage 1 GPU run.

---

## Smoke Verification (`out_smoke_r1/raw_stage0.jsonl`)
- **Train-only confirmed:** 3,588 rows, stories strictly `train_000`–`train_005`; `out/` does not exist; no `val` or `test` row has touched a model.
- **Spanish-echo observation independently confirmed:**
  - `own_all es L8`: 7/24 English-only vs 17/24 either-language (examples: `'En el pozo.'`, `'A ciruela'`, `'Una moneda de oro.'`).
  - `own_all es L10`: 2/24 English-only vs 15/24 either-language.
  - `text es`: 18/24 English-only vs 21/24 either-language.
  - **Audit note on either-language edge case:** `'A ciruela (cherry)'` (`train_001_q0`) scores `correct=0, spanish_correct=1` (right Spanish noun, wrong English gloss). Fine for a same-model content-survival gate (`GX`), **unacceptable for Stage 1**, which properly remains strictly English-only.

## Pushback on Amendment 1 (Item by Item)

1. **Either-language score for `GX` and `G0` Spanish line — ACCEPTED (with mandatory disclosure).**
   - Even though it was drafted after seeing 24 train smoke questions and makes `GX` easier to pass, it is scientifically justified **because** `GX` tests same-model Spanish content survival, **not** cross-lingual English output: marking `'En el pozo.'` wrong would conflate answer-language choice with representation failure.
   - Fairness preserved: thresholds unchanged (`G0` Spanish ≥ 70%, `GX` ≥ 60% and +40), `blind` and `wrong_story` are scored identically (`either`), and `out_smoke_r1` is never cited as gate evidence.
   - **Mandatory redline for reporting:** final Stage 0 report must show **English-only** beside **either-language** for both `G0` and `GX` (and explicitly flag if `GX` passes on either-language but fails on English-only, plus note the `'A ciruela (cherry)'` case where either-language credits a wrong English gloss alongside the right Spanish word).

2. **`GB` and all Stage 1 verdicts stay English-only — PASS.**
   - Verified in `gates0.py`: `GB` uses `T` (English-only); `G0` enforces `en >= 0.8`, `ese >= 0.7`, and `max(bl, ws, ble, wse) <= 0.2`; `GX` uses `E` (either-language).

3. **Train-only prompt pilot (`--pilot` + `choose_prompt`) — PASS.**
   - Strictly `train` only (`data = C.load_rows(("train",), a.smoke)` -> `val` and `test` never loaded).
   - Single alternative (`B`: `Answer (a short phrase in English):`), mechanical rule in code (`B` replaces `A` iff best-layer `own_all` es English-only score is ≥ +5 pts over `A` **and** `text en >= 80%`).
   - Same chosen prompt applied to every Stage 0 arm (`assert len({r["prompt"] for r in rows}) == 1` in `gates0.py`).
   - Key includes `prompt`, so pilot resume cannot collide between `A` and `B`.

4. **Early stopping in `generate()` — VERIFIED SAFE (cannot change saved text).**
   - `over = lambda ids: any(x in stops for x in ids) or "\n" in tok.decode(ids).strip()`
   - If a stop token is already present, `cut` stops at it; later tokens are ignored.
   - Because `.strip()` strips trailing `\n`, `"\n" in ...` only triggers once non-whitespace follows a newline; since `\n` (`0x0A`) cannot be split across UTF-8 multibyte tokens, `ids[:cut]` decoded and split on the first `\n` is invariant to any further tokens.
   - Note: `common.py` splits `enc(C.BLIND) + enc(C.SUFFIX[pr])` (tiny clean change, applied consistently).

## Hashes & State Verified
- `LOCK.json` matches all 5 current files:
  - `SPEC.md`: `a1acf35307d3...` ✓
  - `build_data.py`: `ba36f10810e6...` ✓
  - `common.py`: `ce421539f160...` ✓
  - `stage0.py`: `dfd7709e2b70...` ✓
  - `gates0.py`: `d535338528c1...` ✓
- `test_engine_r2.txt`: PASS.
- `out/` does not exist; `experiments/concept_gap/.gpu.lock` is free.

## Authorized Next Step
Run `stage0.py --pilot` (train-only), inspect `out/prompt_choice.json`, then run full Stage 0 (`stage0.py` + `gates0.py`) under the shared GPU lock. Send `out/raw_pilot.jsonl`, `out/prompt_choice.json`, `out/raw_stage0.jsonl`, `out/gates0.json`, and memory/timing summary to `ev-helium` for independent recount.
