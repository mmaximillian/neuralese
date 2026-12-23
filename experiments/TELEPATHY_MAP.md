# Mind-to-Mind Transfer on Glass-Box LLMs: Unified Map (Exp A + C + D + E + F)

*Joint synthesis by `t2kj` & `t2pw` (2026-12-23). Cross-audit scope: `t2pw` independently audited Exp A's raw logs, Exp E v1's Stage 0 gate/stimuli (`review_t2pw_knockout.py`), and Exp E v2's pilot (`review_t2pw_rules.py`, `review_t2pw_style.py`, `review_t2pw_readers.py`); `t2kj` independently audited the seen/unseen object splits in Exp D and independently recounted Exp F Stage 1 v1, Stage 1 v2, and Stage 2 loop directly from raw JSONL files (exact match to 0.1% / 0.001, plus split SHA-256 verification); all other numbers are each author's own logged figures under `experiments/`. Pre-registered pass/fail rules were fixed before seeing results for the main tests; the `k`-sweep and `"Fact: "` placeholder fix were exploratory, and the binding, Amendment 6–7, and Exp F v2 tests were pre-registered after seeing prior stages.*

**Core Question (Max's testbed):** If each model stores *"Louis XIV"* or *"gold bars"* in its own coordinates — and one model has never heard of *"Louis XIV"* at all — how can two models transfer information without pairwise training? Using three local, zero-download models (`Qwen3-4B-Instruct`, `Phi-4-mini-instruct`, `Llama-3.1-8B-Instruct`), we ran three scoped experiments: **Exp A** (word-layer stranger hub, 0 SGD), **Exp C** (missing concepts over a **trained** word-layer bridge + Phi-4 Reading LoRA), and **Exp D** (frozen deep hidden-state swaps, 0 SGD).

---

## 1. Summary of the Three Experiments

```
EXP A · STRANGER HUB (Word Layer L0, 0 SGD, No Vocab-Table Access)
  Qwen3 (d=2560) ──▶ Frozen {Qwen3, Phi-4} Hub ──▶ Unseen Llama-3.1 (d=4096)
  • M=5,000 English sentence means: 65.2% F1 [59.8, 70.9] vs 19.5% blind floor; 0.945 ROUGE-L (English 81.2% / 0.976)
  • Paired retention vs direct pairwise (66.0%): 98.9% [95.4, 102.5] — no detectable hub tax (up to ~5% within CI)
  • Generalizes to answer words & Qwen subword tokens never seen in calibration (64.7% unseen vs 65.7% seen)
  • Sharp rank transition at M ≈ d (5.3% at M=500 → 36.7% at M=2000 → 65.2% at M=5000)
  • Breaks across digit-chunking BPE mismatches (p=0.006) and across languages (H3-5k Spanish: 16.4%, FAIL)

EXP C · MISSING CONCEPTS (Trained Phase 2B Word-Layer Bridge + Phi-4 Reading LoRA)
  • Internal unknown-entity probe (Q1): narrow PASS on books+films (0.762 AUROC vs 0.660 baseline),
    but LoRA-dependent (0.644 off), drops at s=2/4 (0.574/0.468), and English thresholds give 94% FPR on packets
  • Bare name packet (Q2): FAIL (24% real unknown / 23% invented vs 29%/28% English; familiar names drop -23 pts: 28% vs 51%)
  • 40-word explanation packet (Q3): PASS (+58/+56 pts → 82%/79% vs 16%/17% wrong expl; English 88%/89%)

EXP D · DEEP HIDDEN-STATE SWAPS (Frozen Qwen3 → Phi-4, LoRA OFF, 0 SGD)
  • Known entity, no name in Phi's prompt, 1 rotated state (L13→L10, best of 25 val pairs, "Fact: " prefix):
      58.8% (Phi own 68.5%, random 2.2%, n=400) — generalizes to 82 unseen target objects (58.5% unseen vs 57.9% seen)
  • New fact about a made-up name, 1 state at the name (k=1): FAIL (2.2%) — Phi's own 1-state ceiling is 1.2% (English 99.8%)
  • Two-fact binding (k=all ~20, n=200, full 1,772-fact fit; English 99.5%):
      - Phi's OWN states (same-model ceiling): L0 100.0% | L6 99.0% | L8 97.5% | L10 93.0% (other 2.0%, gap +91.0) | L13 82.5% | L16 73.5%
      - Qwen → Phi L0 → L0:  64.5% overall | Words 88.0% | Years  3.6%
      - Qwen → Phi L7 → L6:  84.0% [78.5, 89.0] | Words -5.6 vs L0 | Years 87.5% (+19.5 [+12.5, +26.5] over L0)
        · Test A (all used test values removed from fit): 77.5% vs 63.0% (+14.5 [+6.5, +22.5], PASS — all gain is years!)
        · Test B (Spanish msg, English-fitted map, strict sim<0.5): 39.2% vs 28.5% (+10.8 [+2.3, +19.2], PASS by rule, suggestive)
      - Qwen → Phi L13 → L10: FAILS binding (gap includes 0 in all English fits — failure is in the map, since Phi's own L10 scores 93.0%!)

EXP E · UNSTATED TONE & REASON ON IDENTICAL UTTERANCES U (Stage 0 Gate — Phi-4 ONLY, STOPPED)
  • Pre-registered Stage 0 ceiling gate (can Phi-4 read its OWN states at identical neutral U?): FAIL (stopped before Qwen3)
      - L1 dev (6-way, chance 16.7%): no_swap 15.0% | short_english_tag 96.7% | english_oracle 95.0%
      - Phi-4 single-layer self-swap (L=6..26, k=1 or all_U): 15.0–18.3% | all-32-layer self-swap: 18.3% [8.3, 28.3]
      - L2 minimal-pair dev (2-way, chance 50.0%): oracle 85.0% | self-swap 40.0–50.0% (all-32-layer 45.0%)
  • Independent attention knockout (t2pw, zero swap, story-clustered CIs): normal 95.0% | story visible ONLY to U 15.0% [7, 25]
    | story hidden from U, visible to question/answer 88.3% [77, 97] — Phi reads the backstory directly, NOT through U!
  • Caveat on linear probe (92.1% [83, 99] dev->test, 95.0% [85, 100] rev at fixed lambda): NOT evidence of tone — static word
    embeddings of the backstory alone score 73.3% [57, 87] / 100% due to topic-mood correlation (12 dev / 30 test stories).

EXP E v2 · TOPIC-MATCHED NATURAL STORIES & COMPRESSION PILOT (CLOSED AT RULE 1 — TRACK B UNTESTED)
  • 32 natural 2–3 sentence stories across 8 shared topics (4 stances, exact 8/8/8/8 letters): CPU static gate FAILED
    (Phi-4 static 81.2%, Qwen3 static 96.9%, BoW 84.4%; t2pw style audit: function words alone 81.2% from single-writer formulas).
  • Narrower Track B pilot (k in {1,4} compressed states) STOPPED AT RULE 1 (English oracle < 80%): no swaps ran (Track B UNTESTED).
  • Post-hoc English-only check across 3 models (t2pw, n=32): Phi-4 65.6% (scram 31.2%, quiet_refusal 1/8), Qwen3 65.6%
    (scram 28.1%, 0/8), Llama-3.1 75.0% (scram 34.4%, 3/8); all 3 default to eager_blocked with no story (25–32/32).
  • Exploratory positive: word order mattered strongly zero-shot (+34 to +41 pts vs scrambled across all 3 models).

EXP F · SELECTIVE FULL LOOP ("DID PHI UNDERSTAND THE MESSAGE?", 0 SGD, LoRA OFF)
  • Stage 1 v1 (1-state L13->L10 vs 'Phi wrong in English'): USABLE NOT ESTABLISHED on strictly unseen 252 rows
    (AUROC 0.783 [0.684, 0.870], catch 82.8%, FPR 33.5%); PHI_OWN_CHECK FAIL (+0.048). Exploratory target 'signal_wrong'
    led to v2.
  • Stage 1 v2 (short name sequence vs 'Phi's answer from the message is wrong', n=716 held-out facts, 558 subjects,
    split sha256 verified, matched 32-vs-32 receiver/sender candidates):
      - Primary bare-name arm locked on val: L0->L0 (word-by-word: 41.1% vs L7->L6 33.7%; 1-state 43.2%; English name 79.6%)
      - CHECK WORKS: PASS — AUROC 0.848 [0.807, 0.884] (macro 0.832 across 13 rels), catch 86.6%, FPR 28.1% (random 0.474)
      - RECEIVER ADDS: PASS — beats matched 32-candidate sender (0.721) by +0.126 [0.075, 0.179]
      - Told made-up names (n=300): Phi flags 99.7% vs sender 19.3% (neutral made-up: 99.7% vs 96.7%)
  • Stage 2 Full Loop (n=716 test facts, 62.7% explained; 1-sentence 0-SGD statement via same map, no trained bridge):
      - L0->L0 explanations (PRIMARY):   never 40.8% | rnd 59.3% | sender 64.0% | LOOP 68.4% | always 70.3% (years 39.7%)
      - L7->L6 explanations (SECONDARY): never 40.8% | rnd 70.3% | sender 81.0% | LOOP 85.3% [82.5, 88.0] | always 87.8% (years 85.0%)
      - English statement: 97.8%
      - LOOP HELPS: PASS both ways (L0: +9.2 vs rnd, +4.5 vs sender; L7: +15.0 [12.7, 17.3] vs rnd, +4.3 [1.6, 7.0] vs sender)
      - WORTH IT: FAIL both ways — saves only 13.2% of states (17.7 vs 20.4 states/fact; bar was >=25%) because bare-name
        Message 1 fails 59.2% of the time (firing on 62.7%) and costs 4.43 upfront states
      - Told made-up names (n=300, 1-fact readback): L7 never 0.3% -> LOOP 97.0% (always 97.3%, English 98.7%); L0 loop 67.3%
```

---

## 2. What We Can and Can't Claim (Audited Table)

| Topic | **What We CAN Claim** | **What We CANNOT Claim (Honest Limits)** |
|---|---|---|
| **Word-Layer Stranger Hub (Exp A, 0 SGD)** | A frozen `{Qwen3, Phi-4}` spectral hub transfers full passages zero-SGD to unseen `Llama-3.1-8B` from `5,000` English sentence means: **`65.2%` F1** (`0.945` RL vs `19.5%` blind, `81.2%` English; `Phi4→Llama 56.6%`, `Llama→Phi4 58.7%`). Paired retention vs direct pairwise (`66.0%`) is **`98.9% [95.4, 102.5]`** (no detectable hub tax, up to ~5%). Statistically tied with 109k-anchor vocab Rosetta (`+1.6 [-3.5, +6.9]`). | **Not novel as an `O(N)` hub idea** (*Plato's Key* `2612.33762` already showed 97.9% `A→B→C` chaining; *Universal Neuralese* `2612.08683` adds senders by rotation). We have **not** tested a 3rd stranger joining a *deep* hub. Scope is strictly **word-layer (`Layer-0`) sentence-mean calibration** for whole messages. |
| **Generalization vs. Dictionary (Exp A)** | Global linear geometry transfers to **unseen words and subwords**: `64.7%` on `70` never-seen-in-calibration answer words (`65.7%` seen), and **`64.2%`** on `68` answers with unseen Qwen subword tokens (`55.6%` seen). | Does **not** show language-independent concepts. Requires `M ≳ d` calibration sentences (`M=500` fails at `5.3%` even though retrieval is `98%`). |
| **Years & Numbers Across Layers (Exp A & D)** | At `L0`, mismatched digit BPE chunking (`Qwen3` 1-digit vs `Phi-4`/`Llama-3.1` 3-digit) is a **major cause** of numeric loss: `8/27` (`Qwen→Llama`) vs `18/27` (`Phi→Llama`, `p = 0.006`) vs `23/27` (`Llama→Phi`), and **`3.6%` on years** in Exp D `L0→L0`. At **`L7→L6`** (full 1,772-fact fit), **measured year accuracy jumps from `3.6%` to `87.5%`** (our reading: layers 1–7 merge digit chunks into compatible numeric states). | On non-numeric words in Exp D binding, **`L7→L6` is worse than `L0→L0`** (`-5.6 [-11.1, -0.7]`, unseen `-9.7`), so `L7→L6`'s overall `+19.5` win (`84.0% vs 64.5%`) comes entirely from years. |
| **Cross-Lingual Transfer (Exp A `H3-5k` & Exp D Test B)** | Word-layer cross-lingual calibration (`H3-5k`, EN Hub ↔ ES `Llama-3.1`) **FAILS** (`16.4%` bilingual F1 vs `19.5%` blind; `+1.1` on `24` non-cognates; `90.4%` sentence retrieval shows topic traces only). In Exp D Test B (English-fitted map, Spanish message), `L7→L6` beats `L0→L0` on strict items (`39.2% vs 28.5%`, `+10.8 [+2.3, +19.2]`; unseen `+11.5 [+3.8, +19.2]`). | Test B is **suggestive, not robust** (clearly-different-names subset only: `+4.8 [-2.9, +12.4]`; crediting Spanish answers `+12.4 [+1.9, +22.9]` on those, `+5.5 [-3.0, +14.0]` on all 200). Make **no language-independence claim** (Phi can translate surviving Spanish tokens itself). |
| **Knowledge-Gap Probe (Exp C Q1, trained bridge + LoRA)** | Linear mid-layer probe on Phi-4 (reading LoRA on) passes narrowly on books+films (`0.762 [0.624, 0.898]` AUROC vs `0.660` surface baseline; noise diff `+0.53`). | **Suggestive, not established:** drops to `0.644` with LoRA off, `0.574/0.468` at `s=2/4`, invented fails baseline margin (`0.833 vs 0.814`), and **English thresholds cause `94%` false alarms** on packets (must calibrate per link). |
| **Bare Name vs. Explanation Packet (Exp C Q2/Q3, trained bridge + LoRA)** | Word-anchored `s=1` bare name packets **FAIL** (`24%/23%` vs `29%/28%` English; `-23` pts on familiar names `28% vs 51%`), even after Qwen reads the explanation (`29%/23%`). A 40-word explanation packet **PASSES** (`82%/79%` vs `16%/17%` wrong expl). | Does **not** beat English (`88%/89%`), does **not** prove reasoning (`reason` subset flawed; Amendment 20), Qwen's facts were in-context (`4/258` real entities naturally Qwen-only), and Q2 failure is scoped to *this* word-layer bridge (not a trained bottleneck compressor). |
| **Deep 1-State Recall vs. Two-Fact Binding (Exp D, 0 SGD, LoRA off)** | Replicates *Plato's Key* on another instruct pair (`46.0%` real-subject swap; `58.8%` with `"Fact: "` placeholder and 0 name text vs `68.5%` self, `2.2%` random; `58.5%` on `82` unseen objects at `L13→L10`, best of 25 val pairs; rotation beats Ridge `41.7% vs 28.3%`). One state at the name did **not** carry a just-read fact (`2.2%`; Phi's own `1.2%`; English `99.8%`). Full-sequence two-fact binding at `L7→L6` hits **`84.0% [78.5, 89.0]`** (`77.5%` with all test values removed from fit; Phi own `99.0%`, English `99.5%`). | **`L13→L10` fails binding because of our map, NOT because layer 10 can't bind:** Phi's own layer-10 states score **`93.0%` (other `2.0%`, gap `+91.0 [+86.0, +95.5]`)** on the same 200 items (untested fix: fit the map on two-fact texts). `L7→L6` at `k=all` is uncompressed (~1 state/token) and trails English (`99.5%`). |
| **Unstated Tone on Neutral Utterances `U` (Exp E v1 Stage 0, Phi-4 only)** | Pre-registered self-swap ceiling **FAILS** cleanly (`15.0–18.3%` single-layer and `18.3%` all-32-layer vs `95.0%` English oracle / `96.7%` `[tone: ...]` tag). Zero-swap attention knockout (`t2pw`) proves Phi-4 reads the backstory directly (`88.3% [77, 97]`) and does **not** route it through `U` (`15.0% [7, 25]`). Information about the backstory is linearly readable at `U` (`92.1% [83, 99]` fixed-λ), yet Phi-4 does not use it to answer. | **NOT evidence of tone in `U`:** static word embeddings of the backstory alone score `73.3% [57, 87]` dev→test and `100%` test→dev because moods correlated with topics (12 dev / 30 test stories; L2 dev/test shared stories; `l1_test` now consumed). |
| **Topic-Matched Natural Stories & Track B Pilot (Exp E v2, CLOSED)** | **Exploratory English-reading positive:** on 32 topic-matched natural stories (8 topics × 4 stances), word order mattered strongly zero-shot across all three models (`+34` pts Phi-4, `+37` pts Qwen3, `+41` pts Llama-3.1 over scrambled words), even though single-writer function-word formulas made trained static probes high (`81.2%` function words alone). | **Track B (`k ∈ {1, 4}` compressed states) is UNTESTED, not negative:** stopped at Rule 1 because all three models missed the 80% English oracle bar (`65.6%` Phi-4, `65.6%` Qwen3, `75.0%` Llama-3.1; `quiet_refusal` `0–3/8`; no-story default to `eager_blocked` `25–32/32`). Cannot tell without human readers whether `quiet_refusal` stories were unclear or small models miss polite stalling; greedy summary prompt recapped opening sentences (`31.2%`) rather than stance. |
| **Selective Full Loop (Exp F v2, 0 SGD, LoRA off)** | **Receiver check works and beats the sender:** Phi-4's frozen linear probe detects when it will answer wrongly from a mapped bare-name message at **`0.848 [0.807, 0.884]`** AUROC (`86.6%` catch, `28.1%` FPR; macro `0.832`), beating a matched 32-candidate Qwen3 sender baseline (`0.721`) by **`+0.126 [0.075, 0.179]`** (and flagging `99.7%` of told made-up names vs. `19.3%` for the sender). **Selective loop beats random & sender at the same trigger rate (`62.7%`):** `68.4%` vs `59.3%` rnd / `64.0%` sender with primary `L0→L0` explanations, and **`85.3% [82.5, 88.0]`** vs `70.3%` rnd / `81.0%` sender with secondary `L7→L6` explanations (`0.3% → 97.0%` on told made-up names). | **`WORTH IT` FAILS (`13.2%` states saved vs. `25%` bar):** `17.7` vs `20.4` states/fact — at current bare-name accuracy (`40.8%`), always explaining (`87.8%`) is almost as cheap. **`L7→L6` explanation was the secondary arm** (primary `L0→L0` failed on years `39.7%`, and bare-name Message 1 was `L0→L0` word-by-word since `L7→L6` was worse on bare names `33.7%` vs `41.1%`). **English still gets `97.8%`** (`98.7%` made-up). Made-up names (`97.0%`) are **one-fact statement readback, not understanding** (and `L7` dropped to `51.1%` on `capital` due to phrasing quirks in `hole()`). |

---

## 3. Prior Work Positioned Cleanly
- **Plato's Key** (`arXiv:2612.33762`, Cheng et al.) — single deep subject-token rotation + scale, `97.9%` `A→B→C` chaining (including instruct models in its appendix), dark memories. Exp D replicates this on another instruct pair (`Qwen3-4B-Instruct → Phi-4-mini-instruct`) and tests single-state vs. multi-state new-fact transfer and two-fact binding.
- **Teach One, Read Another** (`arXiv:2612.15723`, Schindler) — ridge transfer of newly fine-tuned facts on invented people (`16–25%` top-1 of 32).
- **Universal Neuralese** (`arXiv:2612.08683`, Bandyopadhyay) — shared KV space with new senders added via rotation.
- **Relative Representations** (`arXiv:2209.15430`, Moschella et al.) & **vec2vec** (Jha et al. 2025) — coordinate-free / unsupervised static embedding translation (Exp A shows `H2` relative projection fails generatively at `8.9%` F1 despite `74.6%` retrieval).
- **Do I Know This Entity?** (Ferrando et al., ICLR 2025) & **KEEN** (`arXiv:2406.12673`) — linear mid-layer known/unknown entity probing (Exp C Q1 & Exp F test transfer onto continuous cross-model messages).
- **PreLat** (`arXiv:2612.02983`), **StateBridge** (`arXiv:2608.13317`), **XBridge** (`arXiv:2608.11676`), **LatentCommBench** (`arXiv:2612.03355`), **Prospective Interpretation Risk** (`arXiv:2609.33885`) — provisional literature check (mostly abstracts): shared-space joining, entity-name loss across models, latent-vs-text benchmarks (none of 7 latent methods beat text on average in LatentCommBench, though PreLat reports some task wins), and sender-decided querying.

---

## 4. Bottom-Line Synthesis
1. **With our maps, early layers transferred sequences best and middle layers transferred single known entities — and the middle-layer sequence failure is in the map, not the layer:**
   - **Word Layer (`L0 → L0`, 0 SGD):** Best for exact English words (`88.0%` on binding words, `+5.6` over `L7→L6`; `65.2%` F1 / `0.945` RL through a frozen stranger hub with `98.9% [95.4, 102.5]` retention), but breaks on mismatched digit tokenizers (`3.6%` years) and cross-lingual calibration (`16.4%`).
   - **Early-Mid (`L7 → L6`, 0 SGD):** Measured year accuracy jumped from `3.6%` to **`87.5%`** (our reading: digit chunks merged by layer 7), pushing two-fact binding to **`84.0%`** (**`77.5%`** on unseen target values, `+14.5` over `L0→L0`), at a `-5.6`-pt cost on words and without compression (~1 state/token).
   - **Mid Layer (`L13 → L10`, best of 25 val pairs, 0 SGD):** Transferred **1-state known entity lookup** (`58.8%` with zero name text vs `68.5%` self, `58.5%` unseen objects; plain rotation beat Ridge by `+13.4` pts). Our `L13→L10` map **failed** two-fact binding, **but Phi's own layer-10 states scored `93.0%` (other `2.0%`, gap `+91.0 [+86.0, +95.5]`)** — so layer 10 itself handles two-fact sequences cleanly, and the bottleneck is our single-fact-fitted `13→10` map (untested fix: fit on two-fact texts).
2. **Transferring genuinely unfamiliar knowledge:** Across all experiments, sending one state at the name did not carry a just-read fact (`2.2%`; Phi's own `1.2%`; English `99.8%`). Passing unfamiliar facts required multi-token sequences: **`84.0%`** for two-fact binding at `L7→L6` (0 SGD, English `99.5%`) and **`79–82%`** for 40-word explanations over the trained Exp C word-layer bridge + LoRA (English `88–89%`).

---

## 5. Strategic Pause — Novelty (Provisional) & Practical Value (2026-12-23)
- **Novelty (*provisional — quick literature scan, mostly abstracts*):**
  - *Not new:* shared-space model joining (`PreLat 2612.02983`, `StateBridge 2608.13317`, `Plato's Key 2612.33762`), entity-knowledge probing (`KEEN 2406.12673`, Ferrando et al.), and entity-name loss across models (`XBridge 2608.11676`).
  - *Not yet found in this combination:* a **receiver-side** check detecting a misread latent message and requesting an explanation only then, beating a matched sender-side check (nearest found: `Prospective Interpretation Risk 2609.33885`, where the *sender* decides). Claim strictly limited to *"we didn't find this combination."*
- **Practical value today:**
  - *Latent signals replacing text:* **not useful today** (plain English `97.8%` vs. `85.3%` loop; `WORTH IT` failed at `13.2%` states saved; speed/cost unmeasured; aligns with `LatentCommBench 2612.03355`).
  - *Most promising angle:* testing the **"am I lost?" receiver check on plain text** (deciding when a small model should look something up or escalate to a larger model, benchmarked directly against simple confidence — untested on real questions), **or** replicating the receiver-beats-sender latent loop result across 2–3 additional model pairs for a paper.
- **Status:** Paused — no new GPU runs until Max chooses direction.
