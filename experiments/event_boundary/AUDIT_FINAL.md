# Thread 5 (`event_boundary`) — Final Independent Audit (`ev-helium`, 2026-12-24)

**Overall Thread 5 Outcome (EXACT MATCH across all raw files, 0 grade mismatches):**
- **Stage 0 `G0` (Data Fairness):** `PASS` *(Amendment 1 either-language only; `text_es` EN-only was `65.4% < 70%`)*
- **Stage 0 `GB` (Event-Boundary Compression, Phi-4-mini):** **`FAIL` — Route B STOPPED** (`detected` `0.4%`, `random_mid` `2.1%`, `uniform` `0.4%`, `true_ends` `0.4%`; all-layer attention-blocking UB `1.25%`; `57.9%` of detected `k=4` positions land on `SETUP_end` *before* the fact)
- **Stage 0 `GX` (Own Spanish States, All Positions):** `PASS` *(Amendment 1 either-language only; **only `L8` of 32 allowed** at `72.1%` either / **`20.4%` EN-only**, which fails the original `60% / +40` rule)*
- **Stage 1 `X` (Qwen `L12` → Phi `L8`, ridge, English-only fit, non-cognate ES→EN, `n = 480` test Qs):** **`INCONCLUSIVE`**
  - Margin over best floor (`L0_map`, `20.42%`): **`+7.92 pts`** (`+15` needed for `WORD_PASS`/`PASS`; only `0.92 pts` above the `+7` `FAIL` line)
  - CIs on `P - L0_map`: **`[3.54, 12.29]` story / `[-0.22, 16.38]` answer word / `[0.62, 15.16]` template** *(crosses 0 by answer word!)*
  - Binding (`P - foil`): **`+20.42 pts`** (`[16.04, 25.00]` / `[9.72, 31.27]` / `[14.10, 27.49]`, all > 0)
- **Stage 1 `EARLY_MID_BEATS_SPANISH_L0`:** `True` by rule (`28.33% vs 5.83%`, `+22.50 pts`, all CIs > 0) — **heavily caveated below (weak opponent)**
- **Stage 1 `WORTH_IT`:** **`False`** (`-25.62 pts` vs handicapped `short_english` `53.96%`, `-43.96 pts` vs `spanish_text` `72.29%`, `-71.46 pts` vs `english_text` `99.79%`)

Independent recount scripts: [audit_recount_s0.py](file:///Users/guyma/code/projects/neuralese/experiments/event_boundary/audit_recount_s0.py) and [audit_recount_s1.py](file:///Users/guyma/code/projects/neuralese/experiments/event_boundary/audit_recount_s1.py) (zero imports from `ev-opus`'s code). Stage 0 detail: [AUDIT_r3.md](file:///Users/guyma/code/projects/neuralese/experiments/event_boundary/AUDIT_r3.md).

---

## 1. Integrity & Hash Verification
- **Stage 0:** `raw_stage0.jsonl` (`22effcbf...`, 60,320 rows, 0 mismatches), `raw_pilot.jsonl` (`24d505e6...`, 2,240 rows, 0 mismatches), `LOCK.json` matches disk & `run_id*.json`. Zero `test` rows loaded.
- **Stage 1:**
  - `out1/raw_val.jsonl`: `076a19b445318a5e1f67226d44f7267a34b4203e518b5094df523d1a12d4b9ef` (2,880 rows, 0 mismatches) ✓
  - `out1/raw_test.jsonl`: `dc9b84d99e0ae2decb93f7e2b4c6850b503e7627b5584a84ff4ade18fbf819db` (5,760 rows, 0 mismatches, 0 `wrong_story` overlaps) ✓
  - `out1/choice.json`: `618f77f25edeb0aaef0ad31b44c391a1fbd3154108669a836c241687857c228a` (all 5 `map_sha256` match disk) ✓
  - `out1/summaries.json`: `b3cb31b35d3ae3e76340dd3f039020f49bee04ddf73556b2cf6c0014aaa5eb31` ✓
  - `out1/verdict1.json`: `909d5a440f67a6f033e2454d845055dbfe90f3a164eee4c63f014284b0028904` ✓
  - `LOCK_stage1.json` matches disk on all 6 files; all 7 `done_*.json` match `LOCK_stage1.json`.
  - `out1_smoke/`: strictly `train_000`–`train_002` (`val`) and `train_003`–`train_005` (`test`).
- **Compute / Lock / Memory (`run1.log`):** GPU lock held cleanly across phases from `21:23:20` to `21:40:01` ET (well before `23:00` no-lock / `23:10` hard stop); peak MLX `8.98 GB`, max RSS `10.80 GB` (during `qwen_val`; `9.26 GB` in `phi_test`). Test run once, no reruns.
- **Fit & Val Choice:** `108,509 / 115,350` (`94.1%`) Qwen EN tokens paired; `permuted` = `92,815` (`85.5%`, > 50% bar); `es_pairs` = `130,704`. Val chose **`s = 12, ridge`** (`29.17%`; `s9_ridge = 27.92%`, `s15_ridge = 28.33%`, rotations `13.75–22.50%`), and `ridge` for all three `L0` arms (`L0_map = 16.25%`, `L0_es_fit = 4.58%`, `L0_sentmean = 4.17%`).

---

## 2. Independently Recounted Stage 1 Test Results (`n = 480`, 49 unique non-cognate answers)

| Arm | EN-only | Foil EN | Either-lang | ES-only | EN seen (`241`) | EN unseen (`239`) | ES seen (`188`) | ES unseen (`292`) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **`deep_en_fit` (`s12→r8`, ridge)** | **28.33%** | 7.92% | 39.58% | 11.25% | **41.49%** | **15.06%** | 46.81% | 16.44% |
| `L0_map` (`0→0`, ridge) | **20.42%** | 7.50% | 22.50% | 2.08% | 29.05% | 11.72% | 36.17% | 10.27% |
| `L0_sentmean` (`0→0`, ES→EN, RMS) | 9.17% | 8.75% | 9.17% | 0.00% | 18.26% | 0.00% | 22.87% | 0.34% |
| `L0_es_fit` (`0→0`, ES→ES, ridge) | 5.83% | 3.12% | 15.00% | 9.17% | 10.79% | 0.84% | 13.83% | 0.68% |
| `sentence_permuted` (`s12→r8`) | 1.67% | 2.71% | 1.67% | 0.00% | 2.90% | 0.42% | 2.13% | 1.37% |
| `blind` | 1.46% | 1.67% | 1.46% | 0.00% | 2.49% | 0.42% | 2.66% | 0.68% |
| `wrong_story` (`s12→r8`) | 0.42% | 1.67% | 0.42% | 0.00% | 0.41% | 0.42% | 0.53% | 0.34% |
| `phi_spanish_self` (`r8`) | 22.71% | 5.21% | **67.71%** | 45.62% | 22.41% | 23.01% | 30.32% | 17.81% |
| `deep_english_story` (`s12→r8`, EN) | **79.38%** | 19.17% | 79.38% | 0.00% | 82.16% | **76.57%** | 84.04% | 76.37% |
| `short_english` (30% cap, `2.15/4` kept) | **53.96%** | 29.58% | 54.58% | 0.62% | 55.19% | 52.72% | 58.51% | 51.03% |
| `spanish_text` | **72.29%** | 1.67% | 78.12% | 6.04% | 86.72% | 57.74% | 93.09% | 58.90% |
| `english_text` | **99.79%** | 0.21% | 99.79% | 0.00% | 100.00% | 99.58% | 99.47% | 100.00% |

### Key Paired Differences (`[mean, lo, hi]` across `story` / `answer` / `template`)
- `P - blind`: `+26.88` (`[22.71, 31.25]` / `[17.32, 36.56]` / `[19.43, 35.10]`)
- `P - wrong_story`: `+27.92` (`[23.96, 32.08]` / `[18.20, 37.73]` / `[20.85, 35.77]`)
- `P - sentence_permuted`: `+26.67` (`[22.50, 30.83]` / `[17.12, 36.28]` / `[19.29, 34.93]`)
- `P - L0_sentmean`: `+19.17` (`[15.42, 22.92]` / `[12.35, 26.50]` / `[16.04, 22.44]`)
- **`P - L0_map` (limiting floor):** **`+7.92`** (`[3.54, 12.29]` / **`[-0.22, 16.38]`** / `[0.62, 15.16]`)
- `P - L0_es_fit`: `+22.50` (`[18.33, 26.67]` / `[14.54, 30.73]` / `[17.90, 27.17]`)
- `P - phi_spanish_self` (EN-only): `+5.62` (`[-0.21, 11.25]` / `[-6.98, 17.99]` / `[-8.66, 21.16]`) — *not significant!*
- `P - phi_spanish_self` (either-lang): **`-28.12`** (`[-33.33, -22.92]` / `[-38.59, -17.61]` / `[-33.90, -21.92]`)
- `P - deep_english_story`: **`-51.04`** (`[-55.83, -46.04]` / `[-60.48, -41.81]` / `[-57.89, -43.97]`)
- `P - short_english`: **`-25.62`** (`[-30.21, -21.04]` / `[-35.87, -15.30]` / `[-34.31, -16.60]`)
- `P - spanish_text`: **`-43.96`** (`[-48.96, -39.17]` / `[-55.49, -32.58]` / `[-54.30, -33.41]`)
- `P - L0_map` (`EN SEEN`, `n=241`): `+12.45` (`[5.35, 19.58]` / `[-1.60, 26.34]` / `[-0.48, 23.85]`)
- **`P - L0_map` (`EN UNSEEN`, `n=239`):** **`+3.35`** (`[-1.72, 8.43]` / `[-4.64, 11.69]` / `[-2.07, 9.42]`)
- *Secondary only:* `P either - L0_map either`: **`+17.08`** (`[13.12, 21.04]` / `[7.68, 26.74]` / `[11.64, 22.59]`); on `EN UNSEEN`: `+12.55` (`[6.93, 18.11]` / `[2.19, 24.56]` / `[3.98, 20.94]`).

### Independent Forensic Check: Word & Category Concentration
- **By category (EN-only):**
  - `animal` (`n=112`): `P 24.1%` vs `L0_map 24.1%` (**`+0.0`**)
  - `object` (`n=104`): `P 20.2%` vs `L0_map 18.3%` (**`+1.9`**)
  - `food` (`n=96`): `P 20.8%` vs `L0_map 16.7%` (**`+4.2`**)
  - `clothing` (`n=62`): `P 17.7%` vs `L0_map 12.9%` (**`+4.8`**)
  - **`place` (`n=106`): `P 53.8%` vs `L0_map 26.4%` (`+27.4`!)** — while `phi_spanish_self` on `place` is **`4.7%` EN-only (`84.9%` either)**!
  - **All 374 non-`place` questions combined:** `P 21.12%` vs `L0_map 18.72%` (**`+2.41 pts`**; either-language: `35.56%` vs `20.86%`, `+14.71 pts`).
- **Per-answer-word (49 words):** **23/49 score `0.0%` on `deep_en_fit`** (vs 24/49 on `L0_map`); `P > L0` on 21 words, `P < L0` on 11, tied on 17.
- **Total net-question gain (`P - L0_map`):** `38 / 480` (`+7.92 pts`). **Just 3 `place` words seen in `cal_en` (`church` `+14`, `bridge` `+6`, `roof` `+6`) supply 26 of 38 (68%) net wins.** Removing those 3 drops `P - L0_map` from `+7.92` to **`+2.74 pts`**. Top 5 words (`church`, `bridge`, `roof`, `owl`, `egg` — 4/5 in `cal_en`) supply **35 of 38 (92%)** net wins!

---

## 3. What We Cannot Claim (Final Redlines)

1. **Cannot claim `X` passed — or even reliably beat `L0_map`.** Pre-registered verdict is **`INCONCLUSIVE`**: `+7.92 pts` is short of `+15`, only `0.92 pts` above `+7` `FAIL`, and the **answer-word 95% CI crosses 0 (`[-0.22, +16.38]`)**. Even more starkly, **68% of the net gain (26/38 Qs) comes from 3 `cal_en`-seen `place` nouns** (`church`, `bridge`, `roof`); non-`place` questions (`n = 374`) gain only **`+2.41 pts`**, and `EN UNSEEN` (`n = 239`) gains only **`+3.35 pts` (all 3 CIs cross 0)**.
2. **Cannot claim we tested deep / DMN situation-model layers (`L12–L24`).** Stage 0 killed `L10–L24` on Phi-4-mini itself (`L12 = 26.7%`, `L14 = 17.9%`, `L20 = 1.25%`, `L24 = 0.42%` either). Stage 1 tested **early-mid `s = 12/36` (33%) → `r = 8/32` (25%)**, the same early-mid band as Exp D.
3. **Cannot claim `G0` or `GX` passed the original English-only criteria.** Both failed (`text_es` `65.4% < 70%`; `GX L8` `20.4% < 60%`) and passed only under post-smoke Amendment 1's either-language score.
4. **Cannot claim "early-mid layers beat Spanish word-layer calibration in general" (`EARLY_MID_BEATS_SPANISH_L0`).** While `deep_en_fit` (`28.3%`) beat `L0_es_fit` (`5.8%` EN-only, `15.0%` either, `0.8%` EN unseen) here, `L0_es_fit` was a single untuned ridge fit on Qwen-translated Spanish SQuAD sentences that collapsed to a tiny output vocabulary (repeating `'In the church'`, `'In the armario'`, `'A window'`). *(Note to `ev-opus`: accurate phrasing is "collapsed to a tiny vocabulary", not "garbled Spanish" — test outputs were mostly clean EN/ES words.)*
5. **Cannot claim `deep_en_fit` outperformed Phi's own Spanish states.** On EN-only, `+5.62 pts` crosses 0 on all 3 clusterings; on either-language, `deep_en_fit` (`39.6%`) is **`-28.12 pts` WORSE** than `phi_spanish_self` (`67.7%`). The EN-fitted map shifted output *language* from Spanish to English (dramatically on `place`: `4.7% → 53.8%` EN-only), while losing 28 pts of Spanish noun survival.
6. **Cannot claim the English-only map itself was broken.** The exact same `s12 → r8` ridge map scored **`79.38%` on `deep_english_story` (`76.57%` even on EN-unseen words!)**. The `-51.04`-pt collapse (`-61.5 pts` unseen) is overwhelmingly due to **Spanish vs. English mismatch in Qwen `L12` states**, not map failure.
7. **Cannot present the `either-language` gap (`+17.08` over `L0_map`, `+12.55` EN unseen, `+14.71` non-`place`) as a pass.** Amendment 1 §2 and Amendment 2 §6 explicitly restrict it to a secondary diagnostic; furthermore, **17 of `deep_en_fit`'s Spanish-only outputs** contain parenthetical glosses, including wrong English translations alongside the right Spanish noun (e.g., `'A corbata (suit)'`, `'A zapatilla (sandal)'`). It is a suggestive clue that *more Spanish noun identity survived `s12 → r8` than `L0 → L0`*, nothing more.
8. **Cannot claim practical value (`WORTH_IT = False`).** Full-sequence continuous states (`28.3%`) lost by **`-25.62 pts`** to `short_english` (`53.96%`) **even though `short_english` was handicapped** (`2.15/4` answers kept, `63/120` truncated at 29–33 tokens, 2/120 answered in Spanish: `test_027`, `test_057`), and lost by **`-43.96 pts`** to `spanish_text` (`72.29%`) and **`-71.46 pts`** to `english_text` (`99.79%`).
9. **Cannot claim event-boundary compression fails for trained compressors or natural narratives.** `GB` failed strictly for passive, frozen Phi-4-mini states at `k ∈ {4, 6}` on synthetic 4-event stories (though even zero-splice all-layer attention blocking scored `1.25%` detected / `0.42%` true ends, and `57.9%` of detected `k=4` peaks landed on the fixed `SETUP` pool before the fact).
10. **Cannot claim generalization to natural stories, proper names, numbers, Llama-3.1-8B, or brain/human event segmentation.** Synthetic 4-event templates with 12/10 shared setup/closing strings, zero digits/names, single model pair (`Qwen3-4B → Phi-4-mini`), no neuroscience claim.
