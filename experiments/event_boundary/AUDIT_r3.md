# Thread 5 (`event_boundary`) — Independent Stage 0 Recount & Audit r3 (`ev-helium`)

**Stage 0 Recount Verdict: EXACT MATCH (0 grade mismatches across 60,320 Stage 0 rows and 2,240 pilot rows; 0.00% discrepancy vs. `gates0.json`).**
**Outcome: `G0_PASS = True` (Amendment 1 only), `GB_PASS = False` (Route B STOPPED), `GX_PASS = True` (Amendment 1 only; `L8` only) → `NEXT = STAGE1_X` with `GX_allowed_layers = [8]`.**
No `test` rows were ever loaded or run. Stage 1 code + `LOCK_stage1.json` require a separate `ev-helium` audit before any Stage 1 GPU run.

Independent script: [audit_recount_s0.py](file:///Users/guyma/code/projects/neuralese/experiments/event_boundary/audit_recount_s0.py) (zero imports from `common.py`, `stage0.py`, or `gates0.py`).

---

## Verified Hashes & Integrity
- `raw_stage0.jsonl` sha256: `22effcbf380f73eefe8ef5b2209f02ac7d0a928e80c440e568eeff499463e409` ✓
- `raw_pilot.jsonl` sha256: `24d505e67dfbc52860397a7f7148a2e1d6406953ff093f4287dfce347bb4a709` ✓
- `LOCK.json` matches disk on all 5 locked files; `run_id.json` and `run_id_pilot.json` match `LOCK.json`.
- Splits in `raw_stage0.jsonl`: strictly `['train', 'val']`, 100 stories, 0 `test_*` stories, 0 duplicate keys, single prompt `['A']`, 0 grade mismatches, 0 `wrong_story` answer/template overlaps.
- Splits in `raw_pilot.jsonl`: strictly `train` (40 stories, 2,240 rows), 0 grade mismatches.

---

## Recounted Results (val, n = 240 questions)

### Pilot (train, 40 stories, 2,240 rows)
- Prompt A: `text_en = 100.00%`, `own_es_en L8 = 21.88%` (best of L8–L16), `own_es_either L8 = 70.62%`.
- Prompt B: `text_en = 100.00%`, `own_es_en L8 = 26.25%` (best of L8–L16), `own_es_either L8 = 71.25%`.
- `B - A` (EN-only best layer): **`+4.38 pts`** (< `+5.0` bar) → **KEEP `A`**. Exact match to `prompt_choice.json`.

### G0 (Data Fairness)
| Arm | English-only | Either-language |
|---|---|---|
| `text_en` | **100.00%** (240/240) | — |
| `text_es` | **65.42%** (157/240) — *would FAIL orig 70% bar* | **87.08%** (209/240) |
| `blind` | **0.42%** (1/240, `val_053_q2` `'A cow'`) | **0.42%** |
| `wrong_story` | **0.83%** (2/240, `val_053_q2` `'A cow'`, `val_028_q2` `'A book'`) | **0.83%** |

**`G0_PASS = True` (Amendment 1) | `False` (original EN-only rule).**

### GB (Boundary Compression — English-only) → **FAIL (Route B STOPPED)**
| Arm | Train best L | val k=4 | val k=6 | All-layer block UB (k=4) |
|---|---|---|---|---|
| `detected` | L20 | **0.42%** | 0.42% | **1.25%** |
| `random_mid` (5 seeds) | L12 | **2.08%** | 3.58% | **4.00%** |
| `uniform` | L20 | **0.42%** | 0.83% | **0.83%** |
| `random_ends` (5 seeds) | L20 | **0.42%** | 0.42% | **0.67%** |
| `true_ends` | L20 | **0.42%** | n/a | **0.42%** |

- `detected - random_mid`: `-1.67 [-2.50, -1.00 story / -2.87, -0.72 answer / -2.98, -0.59 template]` → **FAIL**.
- `detected - uniform` / `blind` / `random_ends`: `0.00 [0.00, 0.00]` → **FAIL**.
- `detected - wrong_story`: `-0.42 [-1.25, 0.00]` → **FAIL**.
- Post-hoc all-layer check (`k = 4`): `detected` never exceeds `0.83%` at ANY layer (`L8–L24`); `true_ends` never exceeds `0.83%`. Train layer choice was not the cause.
- **Detected sentence-end positions (independently recomputed from `tokens_stage0.json`):**
  - `k = 4` (n=240): **`SETUP_end = 57.92%` (139)**, `CLOSE_end = 25.83%` (62), `FACT_end = 16.25%` (39).
  - `k = 6` (n=360): **`SETUP_end = 54.44%` (196)**, `FACT_end = 23.06%` (83), `CLOSE_end = 22.50%` (81).
  - Surprisal-peak detection lands **before** the fact sentence is even read more than half the time (confirming Audit r0 F5), and even true event ends score `0.42%` (`0.42%` attention-blocking UB).
- **`GB_PASS = GB_SENTENCE_END = GB_EVENT_BOUNDARY = False`.**

### GX (Own Spanish States, All Positions) → **PASS (Amendment 1 ONLY; L8 ONLY)**
Train layer choice (`either`): `L8 = 69.38%` (selected) > `L10 = 50.62%` > `L12 = 34.38%` > `L14 = 28.12%` > `L16 = 22.50%` > `L20 = 5.62%` > `L24 = 3.12%`.

| Layer | `es_either` | `es_en_only` | `es_only_ans` (no EN) | `foil_en` / `foil_es` | `own_en` |
|---|---|---|---|---|---|
| **L8** | **72.08%** | **20.42%** | **51.67%** | 6.25% / 9.17% | **92.50%** |
| L10 | 47.08% | 8.75% | 39.17% | 7.50% / 19.58% | 75.83% |
| L12 | 26.67% | 5.83% | 21.25% | 5.00% / 15.83% | 49.17% |
| L14 | 17.92% | 6.67% | 11.25% | 5.00% / 8.75% | 26.25% |
| L16 | 18.33% | 9.17% | 10.42% | 7.92% / 8.33% | 31.25% |
| L20 | 1.25% | 1.25% | 0.00% | 1.67% / 0.00% | 5.00% |
| L24 | 0.42% | 0.42% | 0.00% | 0.83% / 0.00% | 0.83% |

- `L8` (`either`) vs `blind_either`: **`+71.67 [66.67, 76.25] story / [62.29, 80.21] answer / [62.92, 79.58] template`** ✓
- `L8` (`either`) vs `wrong_story_either`: **`+71.25 [66.25, 76.25] / [61.99, 79.67] / [61.84, 79.58]`** ✓
- `L8` (`EN-only`) vs `blind_en`: **`+20.00 [15.00, 25.42] / [12.60, 28.64] / [11.67, 29.60]`** — **would FAIL original 60% / +40 rule!**
- `L8` binding (`either`): `72.08%` vs `13.75%` foil = **`+58.33 [50.83, 65.42] story / [44.81, 70.82] answer / [47.60, 68.75] template`**.
- `L8` binding (`EN-only`): `20.42%` vs `6.25%` foil = **`+14.17 [8.33, 20.42] / [5.79, 23.68] / [6.87, 23.17]`**.
- **Raw output check (`es_only_no_foil`):** 124/240 at `own_all es L8` (18 with parenthetical glosses, mostly Spanish echoes like `'un libro (un libro)'`, plus rare wrong English gloss `'A calabaza (gourd)'`). 52/240 at `text_es` (1 with parens gloss `'A peluca (a hand towel)'`).
- **`GX_allowed_layers = [8]`.**

---

## Answers to `ev-opus`'s Three Questions

**(a) Smoke (r1) vs. Stage 0 (r2) train diffs:**
Across all **3,408 shared non-`wrong_story` rows** (`train_000`–`train_005`), there are **48 text diffs (1.4%)** and **only 2 grade diffs (0.06%)** — **0 English-only grade diffs**! The 2 grade diffs are both Spanish-only at `L10`/`L12` (`'En el pozo.'` vs `'En el desván.'` and `'La novia cayó al suelo con un queso.'` vs `'La novia se cayó al suelo.'`). Two benign root causes verified:
1. `blind` diffs come from `r2` splitting `".\n"` (token `558`) into `'.'` (`13`) + `'\n'` (`198`).
2. Non-`blind` diffs come from different batch sizes/groupings (6 stories in smoke vs. 40 in Stage 0) causing minor floating-point tie-breaks in greedy argmax — NOT from early stopping.

**(b) What may we claim about `"deep"` given only `L8/32` survives?**
We **cannot** claim we tested deep / DMN-style situation-model layers (`L12–L24`). Even Phi-4-mini reading its **own** states collapsed by `L12–L24` (Spanish `either`: `L12 = 26.7%`, `L14 = 17.9%`, `L16 = 18.3%`, `L20 = 1.25%`, `L24 = 0.42%`; English: `L12 = 49.2%`, `L14 = 26.2%`, `L20 = 5.0%`, `L24 = 0.8%`). **`L8/32` (25% depth) is early-mid**, the same band as Exp D's `L7 → L6` (19% depth). Stage 1 must be framed strictly as **early-mid `s ∈ {9, 12, 15} → r = 8` vs. `L0`**, not deep `L12–L24` alignment.

**(c) Is Stage 1 still informative with `Phi_own L8` EN-only at `20.4%` vs. a `+15` bar?**
**Yes — proceed per the frozen rule (`STAGE1_X`, `r = 8`, `s ∈ {9, 12, 15}`, 2 map types = 6 settings, no threshold edits), with upfront caveats:**
- Technically reachable: `20.4% - 0.8% = +19.6 pts > +15`, and an English-fitted map could *in principle* shift mapped Spanish states toward Phi's English output manifold (matching or even exceeding raw-Spanish `20.4%`!).
- Equally informative if it fails cleanly (both EN-only and either-language near floor).
- **Mandatory framing:** report `either-language` as a clearly labeled secondary diagnostic alongside the strictly English-only verdict, and state up front that `L8` is early-mid (25% depth) and `Phi_spanish_self` itself is only `20.4%` EN-only (`72.1%` either).
- **Do NOT touch Stage 1 GPU until Stage 1 code + `LOCK_stage1.json` are reviewed and signed by `ev-helium`.**

## Preliminary "What We Cannot Claim" (Stage 0)
1. **Cannot claim `G0` or `GX` passed the original English-only rules** — both failed (`text_es` `65.4% < 70%`; `GX L8` `20.4% < 60%`) and passed only under post-smoke Amendment 1's either-language score.
2. **Cannot claim Stage 1 tests deep (`L12–L24`) or DMN-style situation-model layers** — `L8/32` is early-mid (25% depth).
3. **Cannot claim event-boundary compression fails for trained compressors or natural narratives** — `GB` failed strictly for passive, frozen Phi-4-mini states at `k ∈ {4, 6}` on synthetic 4-event stories (though even zero-splice all-layer attention blocking scored `1.25%` detected / `0.42%` true ends).
4. **Cannot treat the `57.9%` `SETUP_end` rate as a property of natural text** — it reflects the fixed pool of 12 `SETUP` / 10 `CLOSE` sentences vs. novel `FACT` tokens.
