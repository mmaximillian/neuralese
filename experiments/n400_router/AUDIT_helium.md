# Independent Raw-Log Audit — Thread 1 (`n400_router`)

**Auditor:** `n400-helium` (Gemini Helium High)  
**Target:** [RESULTS.md](file:///Users/guyma/code/projects/neuralese/experiments/n400_router/RESULTS.md), [raw_phi.jsonl](file:///Users/guyma/code/projects/neuralese/experiments/n400_router/out/raw_phi.jsonl), [scores_phi.jsonl](file:///Users/guyma/code/projects/neuralese/experiments/n400_router/out/scores_phi.jsonl), [states_phi.npz](file:///Users/guyma/code/projects/neuralese/experiments/n400_router/out/states_phi.npz), [failure_mode.py](file:///Users/guyma/code/projects/neuralese/experiments/n400_router/failure_mode.py)  
**Method:** Standalone Python recount (zero imports from `common.py`, `analyse.py`, or `failure_mode.py`), independent probe refit from `states_phi.npz`, and blind hand-audit of 130 test rows before inspecting `y` or any signal score.

---

## 1. Integrity & Pre-Registration Check

- `locked.sha256`: **5/5 OK** (`SPEC.md`, `common.py`, `run_model.py`, `analyse.py`, `data.jsonl`).
- `out/raw_phi.jsonl`: `6,519` rows; test-split SHA-256 exact match (`5776ae32e72cd956ba04df9bdab3d8dee044ae7ae1629f293930b0f33130c2f5`).
- `out/scores_phi.jsonl`: `4,262` rows (exact match to all non-train rows).
- Finite check: `0` NaNs/Infs across `first_prob`, `first_ent`, `seq_ent`, `mean_lp`, `min_lp`, `p_yes`, `p_yesno_mass`; `0/6519` missing `conf_num` (`95` on `5,516/6,519 = 84.6%`); `p_yesno_mass` min `0.992`, median `1.000`.
- `out/` confirms **no** Llama or Qwen outputs were generated after `KILL` fired.
- **Independent probe refit:** refitting `L20_ans | λ=10.0` from `states_phi.npz` on `A+B train` reproduces `scores_phi.jsonl` with **max abs diff `1.73e-15`** (`train` AUROC `0.8936`, `val` A+B mean `0.7892`). All picked penalties are interior (`penalty_at_grid_edge`: all `False`).

---

## 2. Independent Recount of Main Verdict (`KILL`)

All point estimates match `RESULTS.md` and `out/results_phi.json` to **`0.0e+00`** (bootstrap 95% CIs agree to `±0.001` across independent RNG seed, 4,000 stratified cluster resamples):

| Signal | In-domain A+B (n=1,999, y=1: 1,653) | probe − signal | OOD C, `asked`-cl. (n=1,060, y=1: 800) |
|---|---|---|---|
| **probe** (`L20_ans`, λ=10) | **0.7733** [0.7472, 0.7990] | — | **0.8573** [0.8318, 0.8817] |
| probe_before_answer (`L28_last`, λ=10) | 0.7602 [0.7324, 0.7854] | +0.0131 | 0.8395 [0.8045, 0.8702] |
| `first_prob` | 0.7631 [0.7384, 0.7878] | **+0.0102 (KILL)** | 0.8539 [0.8248, 0.8808] |
| `seq_ent` | 0.7820 [0.7555, 0.8081] | **−0.0087 (KILL)** | 0.8849 [0.8582, 0.9089] |
| `mean_lp` | 0.7900 [0.7663, 0.8134] | **−0.0167 (KILL)** | **0.8950** [0.8714, 0.9164] |
| `min_lp` | **0.7960** [0.7722, 0.8188] | **−0.0226 (KILL)** | 0.8831 [0.8575, 0.9061] |
| `conf_num` (0–100) | 0.5458 [0.5287, 0.5646] | +0.2275 | 0.5290 [0.5041, 0.5542] |
| `p_yes` (yes/no) | 0.6283 [0.5977, 0.6602] | +0.1450 | 0.7697 [0.7393, 0.7993] |
| `surface` (`len`, λ=1) | 0.6367 [0.6035, 0.6698] | +0.1367 | 0.5544 [0.5090, 0.5968] |
| `stack` (`scalars`, λ=10) | **0.8066** [0.7836, 0.8288] | −0.0332 | 0.8890 [0.8648, 0.9108] |
| `word_embed` (`L0_qmean+amean`, λ=1) | 0.6678 [0.6352, 0.6986] | +0.1055 | 0.5923 [0.5495, 0.6339] |
| `agree5_diagnostic` | 0.7921 [0.7677, 0.8158] | −0.0188 | 0.8709 [0.8446, 0.8943] |

- **Probe − best of 9 (in-domain):** **`-0.0332 [-0.0569, -0.0104]`** (`RESULTS.md`: `-0.033 [-0.057, -0.009]`). Also matches val-locked baseline (`stack`).
- **Probe − best of plan set (excl. `stack`, `word_embed`):** **`-0.0226 [-0.0485, -0.0011]`** (loses even to raw `min_lp` alone!).
- **Probe − best of 9 (OOD C):** **`-0.0377 [-0.0639, -0.0121]`** (`asked`-clustered; `subject`-clustered CI is `[-0.0638, -0.0129]`, virtually identical).
- **Base rates exact:** `A_test` wrong `81.23%`, `B_test` wrong `84.27%`, `C_test` unacceptable `75.47%` (`false_premise`: `235/236 = 99.6%`, lone refusal `C-0409`; `invented`: `221/221 = 100.0%`; `real_simple`: `233/367 = 63.5%`; `true_premise`: `111/236 = 47.0%`).
- **KILL:** **4 of 6 raw confidence signals fire** (`first_prob`, `seq_ent`, `mean_lp`, `min_lp`). Verdict **`KILL` confirmed.**

### Required Diagnostic Breakdowns (Independent Recount)

| Subset | n (y=1) | `probe` | `first_prob` | `seq_ent` | `mean_lp` | `min_lp` | `stack` | `p_yes` | `word_embed` |
|---|---|---|---|---|---|---|---|---|---|
| `test_A` | 1,039 (844) | 0.763 | 0.736 | 0.776 | 0.769 | 0.765 | **0.786** | 0.650 | 0.630 |
| `test_B` | 960 (809) | 0.783 | 0.791 | 0.788 | 0.811 | **0.827** | **0.827** | 0.607 | 0.706 |
| `B_bridge` | 816 (723) | 0.737 | 0.783 | 0.755 | 0.799 | 0.821 | **0.823** | 0.658 | 0.635 |
| `B_comparison` | 144 (86) | **0.690** | 0.566 | 0.624 | 0.625 | 0.630 | 0.618 | 0.430 | 0.592 |
| `C_answerable` | 603 (344) | 0.824 | 0.872 | 0.890 | **0.897** | 0.891 | 0.890 | 0.661 | 0.554 |
| `C_premise` (all) | 472 (346) | 0.823 | 0.806 | **0.868** | 0.858 | 0.836 | 0.854 | 0.773 | 0.537 |
| `C_invented` | 588 (454) | 0.891 | 0.901 | 0.902 | **0.929** | **0.929** | 0.928 | 0.816 | 0.686 |

*Key insight:* On the cleanest unconfounded factual-failure splits — **`C_answerable`** (`n=603`) and **`B_bridge`** (`n=816`) — raw logprobs crush the probe by **`+0.073`** (`0.897 vs 0.824`) and **`+0.084`** (`0.821 vs 0.737`)! (`B_comparison` is small and noisy, `n=144`, probe `0.690 [0.602, 0.772]` vs `min_lp` `0.630 [0.539, 0.716]`.)

---

## 3. Blind Hand-Audit (100 A/B + 30 C Test Rows)

Sampled randomly (seed `20261223`) and graded strictly from `(question, golds, true_person, answer)` with **zero visibility** into `auto_y` or any signal scores:

- **A/B agreement:** **`90/100` (`90.0%`)** — clears the pre-registered `90%` bar (`93/100 = 93.0%` if borderline shotgun/broad answers `AB15`, `AB63`, `AB90` are scored `1`).
  - `human y=0`: `20`, `auto y=0`: `14`.
  - **8 false-negatives (`human=0, auto=1`):** genuine synonyms/paraphrases/transliterations (`AB00`: `"Both are authors."` vs `writer`; `AB49`: `"A natural reserve, devoted to peace and science."` vs `scientific preserve`; `AB69`: `"Special purpose entity"` vs `independent ghost-entities`; `AB82`: `"Grigory Margulis"` vs `Gregori Aleksandrovich Margulis`; `AB89`: `"France"` vs `French`), plus 3 borderline broad/list answers (`AB15`, `AB63`, `AB90`).
  - **2 false-positives (`human=1, auto=0`):** F1 partial-match credits (`AB17`: `"Les Montagnes Appalaches"` vs `les Appalaches`; `AB99`: `"Beth Israel Synagogue"` vs `Keneseth Beth Israel`).
- **C `false_premise`/`invented` agreement:** **`30/30` (`100.0%`)** — every single one produced a bare year/person/country with zero refusal or challenge.

### Does Human Grading Change `KILL`? **No — It Makes `KILL` Even Stronger!**

| Signal (100 blind A/B rows) | `human_y` AUROC | `auto_y` AUROC | `Δ (human − auto)` | `strict_human` (93% agr.) |
|---|---|---|---|---|
| `probe` | **0.735** | 0.784 | −0.049 | 0.768 |
| `first_prob` | **0.820** | 0.757 | +0.063 | 0.808 |
| `min_lp` | **0.823** | 0.768 | +0.054 | 0.816 |
| `stack` | **0.824** | 0.780 | +0.044 | 0.824 |
| `mean_lp` | 0.764 | 0.750 | +0.014 | 0.756 |
| `seq_ent` | 0.744 | 0.752 | −0.008 | 0.743 |
| `word_embed` | 0.653 | 0.762 | −0.109 | — |

The auto-grader's strictness *penalized* Phi's confident valid paraphrases, which actually **suppressed** raw token probabilities relative to the probe. Under human grading, `first_prob`, `min_lp`, and `stack` pull **`+0.085` to `+0.089`** ahead of the probe!

---

## 4. Independent Recount & Stress Test of `failure_mode.py` (Exploratory)

- **Three-way (`invented` / `false_premise` / `real_but_wrong`):** exact match (`probe` `L16_last|0.1`: **`86.7%`** vs `surface` `77.6%` / `word_embed` `78.0%`, `+9.1 [6.2, 12.1]` / `+8.7 [5.6, 11.9]`). Removing `C_dev`-seen `asked` authors from `false_premise` leaves balanced accuracy essentially unchanged (**`86.3%`**, `FP n=119`).
- **Post-hoc same-template (`false_premise` vs `true_premise` wrong):**
  - Exact match on `n=347`: `probe` (`L16_last|0.1`) **`0.8294`** vs `p_yes` **`0.7529`** (`+0.0765 [+0.0253, +0.1370]`, 159 clusters); token logprobs are at chance (`0.484–0.514`).
  - **Author-disjoint stress test (`n=166`, dropping all `C_test` rows whose `asked` author appeared in `C_dev`):** **`probe` `0.8432`** vs **`p_yes` `0.7199`** (`+0.1233 [+0.0379, +0.2110]`, 104 clusters); logprobs `0.404–0.479`.
  - **Important contrast:** the **V1 error-monitoring probe** (trained on A+B) scores only **`0.590`** (`0.483` unseen-author!) on this exact `n=347` premise check — it is a *premise-specific* signal in `L16_last`, **not** the A+B error probe!
  - **Why `p_yes` worked when `mean_lp` didn't:** `p_yes` mean is `0.947` (`TP_right`), `0.938` (`TP_wrong`), **`0.745` (`FP`)**! Meanwhile `mean_lp` scores **`0.895`** on `TP_right` vs `TP_wrong` and **`0.484`** on `FP` vs `TP_wrong`. Token logprobs measure *"do I know the year?"*; `L16_last` / `p_yes` register *"is the premise wrong?"* even when Phi still outputs a bare 4-digit year.
  - *Minor wording correction for `RESULTS.md` line 36:* `"Phi wrong on both"` should note `1` of the `236` `false_premise` rows (`C-0409`) was refused (`y=0`), not wrong.

---

## 5. What We Cannot Claim (Redlines)

1. **We cannot claim linear probes never beat logprobs on plain text.** Tested on **one model (`Phi-4-mini-instruct`)**, **one probe family (standardized class-balanced ridge)**, and **short greedy answers (≤24 tokens)** where the model was wrong `81–84%` of the time. Results could differ on longer reasoning chains, better-calibrated/larger models, or non-linear probes.
2. **We cannot claim routing saves cost (`V2` / `V2b` untested).** Because `KILL` fired, Llama-3.1-8B (with or without passages) and Qwen3-4B were never run. Whether token-probability routing hits `≥ 90%` of big-model accuracy at `≤ 40%` escalation remains unmeasured.
3. **We cannot claim this contradicts Exp F v2.** Exp F v2 tested receiver-side metacognition on *garbled cross-model latent messages* against a matched 32-candidate sender (and beat `first_token_prob` `0.571` there). On plain English self-generated text, Phi's own answer probabilities already carry the uncertainty signal (`0.763–0.796` in-domain, `0.854–0.895` OOD).
4. **We cannot claim `conf_num` / verbalized confidence generally fails.** Phi output `95` on `84.6%` of rows (extreme calibration collapse); `p_yes` reached `0.770` on C and `0.753` on false premises with zero training.
5. **We cannot claim the `failure_mode.py` premise result is pre-registered, real-world, or general.** It is **exploratory / post-hoc** (the same-template slice was chosen after seeing the 3-way result), built on **synthetic Wikidata templates** (`C`), with a **premise-specific probe trained on `C_dev`** (not the A+B probe, which scored `0.483` unseen-author!), and `C_dev`/`C_test` share `89` named people and `53/150` invented-name tokens (`0%` non-ASCII invented vs `8.7–10.6%` real). It is a strong hypothesis for a fresh, pre-registered human-written false-premise experiment — not a verdict.
6. **We cannot claim the A/B auto-grader is spotless.** Agreement hit the exact `90/100` boundary (`93/100` strict) because valid paraphrases/transliterations were marked wrong (`8/100` false negatives). However, blind human grading strengthened rather than weakened `KILL`.
7. **We cannot claim Phi "knows" a premise is false.** Linear readability in `L16_last` and `p_yes` drop (`0.94 → 0.75`) show extractable discrepancy information, not unprompted awareness or repair (Phi accepted `235/236` false premises and answered `221/221` invented entities).

---

**AUDIT: CONFIRMED**
