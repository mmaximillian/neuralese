# Concept gap: sending an idea to a model that doesn't have it

Owner: t2pw. Written 2026-12-22, before any result was seen. Changes after the first run go in a dated "Amendments" section at the end; never edit a threshold in place.

## Questions
- Q1 Alarm: when Phi-4-mini receives a packet about something it doesn't know, do its internals show that before it answers?
- Q2 Bare idea: does a packet of only the name carry anything beyond the name? At stride 1 the wire is the sender's word embedding mapped into Phi's word space plus a small contextual residual, so the default expectation is NO.
- Q3 Unzip: does an explanation built from shared concepts close the gap, and does sending it as vectors match sending it as English?

## Models (all local; download nothing)
- Sender Qwen/Qwen3-4B-Instruct-2507, receiver microsoft/Phi-4-mini-instruct, bridge checkpoints/phase2b_full/best.
- Gemma 4 26B MLX 4-bit, for checking facts and blind grading only:
  /Users/guyma/.ollama/models/manifests/hf.co/HauhauCS/Qwen3.6-35B-A3B-Uncensored-HauhauCS-Aggressive/lmstudio-community/gemma-4-26B-A4B-it-QAT-MLX-4bit (load with mlx_lm, read-only)

## Entity groups (entities.jsonl)
- both: Qwen and Phi both know it (target 40+)
- qwen_only: Qwen knows it, Phi doesn't (target 40+; report the real number if fewer)
- invented: made-up entities with a consistent fact sheet (20)
"Knows" = closed-book, English text, greedy: at least 2 of 3 questions right. "Doesn't know" = 0 of 3. Drop everything between. Use Phi WITHOUT its reading LoRA to define groups, and also record the score WITH it.
Split 50/50 into dev and test by entity, balanced by group and type, seed 0, fixed before any probe is trained.

## Q1 method
Linear probe (ridge or logistic) on Phi's hidden state at the last entity token. Train on Phi reading ENGLISH names, known vs unknown, dev split. Choose layer and regularisation on dev only. Then freeze it and test on the test split:
a. English names  b. stride-1 packets  c. stride-2 packets
Controls: d. packets of KNOWN entities with Gaussian noise at 0.25/0.5/1.0 x wire RMS, and with vector order shuffled (is it ignorance or static?)  e. the same probe at layer 0, and one on name length + token count (is it only spotting odd-looking names?)  f. real entities only, without the invented ones.
Report AUROC with a 95% bootstrap interval over entities.
FAILS if AUROC on stride-1 packets < 0.75, or it beats the better of the two (e) baselines by < 0.05, or known-but-noisy packets that Phi still answers correctly set it off as often as unknown ones.

## Q2 and Q3 method
Same questions and same Phi (reading LoRA on) in every arm, greedy, test split:
1 name in English  2 packet of the name  3 packet of the name span taken after Qwen has read "Tell me about <name>." and its own answer (send ONLY the name-span vectors)  4 packet of the explanation  5 the explanation in English  6 packet of another entity's explanation  7 no information
Explanations are written by Qwen from its own knowledge (invented: from the fact sheet), at most 40 words, common concepts only.
Two question kinds, scored separately: STATED (answer is in the explanation) and INFERRED (answer is NOT in the explanation but follows from it plus common knowledge). A string check must show that no INFERRED answer or alias appears in the explanation.
Score by alias match, plus a blind Gemma grade that can't see the arm; report both and their disagreement.
- Bare idea carries knowledge only if arm 2 or 3 beats arm 1 by 10+ points with an interval excluding 0.
- Unzipping works only if arm 4 beats arm 2 by 25+ points on qwen_only, and beats arm 6.
- INFERRED gains are the evidence of understanding; STATED gains alone are copying.
- If arm 5 >= arm 4, say plainly that English did as well or better.

## Rules
- Write only under experiments/concept_gap/. Never edit src/, web/, results/, checkpoints/ or PLAN.md. No training of bridges or models.
- One heavy model process at a time per lane: take the lock with `mkdir experiments/concept_gap/.gpu.lock`, and remove only a lock you made. Leave the running neuralese-lab server alone.
- Save every raw prompt, answer and score. Report failures and small sample sizes as they are.
- Scripts must support `--limit N` for a quick smoke run.

## Amendments
### 2026-12-22, before any result was seen (from t2kj's review). These override the text above.
1. Arm 3 was broken. Qwen is causal, so a name that comes before the answer cannot contain it. New arm 3: Qwen reads "<explanation>\nSubject: <name>" and we send ONLY the vectors of that final <name> span. The explanation is the same text used in arms 4 and 5. New control 3c: the same, but after ANOTHER entity's explanation. Q2 now passes only if arm 2 or 3 beats arm 1 by 10+ points (interval excluding 0), and, for arm 3, it also beats 3c.
   Unit check: the arm 3 name-span vectors must differ from arm 2's, and must change when the explanation changes.
2. Q1 frame: English names and packets sit in the identical prompt "Tell me about <X>." The probe reads the last position of <X>, and also the final prompt token as a second, separately reported site. The site used for pass/fail is chosen on dev.
3. Q1 thresholds: besides AUROC, report the hit rate at 10% false alarms with (i) the threshold set on English dev and (ii) the threshold set on packet dev. If only (ii) works, say that the alarm needs calibrating per link.
4. Q1 control d: drop the shuffling. Use known and unknown entities at stride 1, 2 and 4, plus the Gaussian noise levels.
5. Q2 and Q3 fit nothing, so use ALL entities, with intervals from a paired bootstrap over entities. The dev/test split applies to Q1 only. Prompts for Q2 and Q3 may be adjusted on the fixture only.
### 2026-12-22, second set, still before any real result (from my code review)
6. Name leak: most questions contain the entity's name, so every arm would receive it in English. Each question gets a second form, `q_masked`, which says "the subject" (or "the subject's") and contains neither the name nor any distinctive part of it. Closed-book grouping uses `q`. The Q1 "still knows" check uses `q_masked`, because there the packet must supply the name. Q2 and Q3 use ONLY `q_masked`, in every arm.
7. Q1 baselines: the layer-0 baseline is always read at the last position of <X>, plus a second version using the mean over the name's vectors. At the final prompt token, layer 0 is the same for every entity, so it can only score 0.5 and must not count as a baseline. The bar is the best of: layer-0 last, layer-0 mean, surface features.
8. Q1 thresholds come from out-of-fold dev scores, never from scores of entities the probe was fitted on.
9. Q1 reading LoRA: ON is primary, because that is the Phi that reads packets. OFF is reported beside it. Groups are defined with it off, so also report Q1 on only those entities whose group is unchanged with it on.
10. The pass/fail summary must also test the noise rule: at stride 1, on known-but-noisy packets Phi still answers correctly, the alarm rate must be lower than on unknown ones, with the bootstrap interval of the difference excluding 0.
11. Blind grading ids must be opaque; the arm may appear only in the private key file.
### 2026-12-22, third set. Seen so far: ONLY the closed-book group counts (both 205, qwen_only 4, invented 20, dropped 49). No Q1, Q2 or Q3 result has been seen.
12. qwen_only cannot reach 40: 4 of 258 (1.6%). Report this as a finding. Changes:
   a. New main group `phi_unknown`: real entities where Phi (LoRA off) gets 0 of 3 and Gemma 26B gets 3 of 3, whatever Qwen scores. Target 40+. It includes the qwen_only items; record Qwen's score on each.
   b. Explanations for phi_unknown are written by Gemma, and for `both` by Qwen. Qwen READS the explanation before sending (arms 3 and 4), so the sender's knowledge comes from context, not from its own memory. Say so in every summary. "Qwen's own memory reaches Phi" is NOT tested here, apart from the few qwen_only items, which are descriptive only.
   c. Every pass/fail line that named qwen_only now applies to phi_unknown, with thresholds unchanged. Report invented separately, never pooled with it.
   d. For Q1, unknown = phi_unknown + invented and known = both. Use at most 80 `both`, choosing obscure ones first so fame isn't the cue, and balancing types with phi_unknown.
   e. Selecting on 0 of 3 favours unlucky misses, so arm 1 may score above 0. Compare arms with each other, never with an assumed 0.
### 2026-12-22, fourth set. Seen so far: only closed-book scores and answers. No Q1, Q2 or Q3 result.
13. "0 of 3" is not "never heard of it": great white shark, vampire squid and van Leeuwenhoek all scored 0 of 3 on Phi. New rule for phi_unknown, all required:
   a. Phi (LoRA off) scores 0 of 3, with every miss re-checked by a blind Gemma grade, so near-misses (e.g. "Bovidae" for buffalo) count as right.
   b. Phi fails an identity check. Asked "In one sentence, what is <name>?", its answer is wrong, generic, a refusal, or only restates the name, as judged by Gemma against the gold facts. Save the answers.
   c. The reverse for `both`: 2+ of 3 AND passes the identity check.
   d. Gemma needs 2 of 3 and must contradict none (was 3 of 3). This rule guards the truth of the facts, not Phi's ignorance.
14. Invented entities go from 20 to 40 and become a second main group beside phi_unknown, reported separately with the same thresholds. They are the clean case: Phi cannot have met them. phi_unknown shows whether the effect holds for real things. If phi_unknown ends under 40 after one more batch, run with what there is and report the wide interval; do not lower (a) or (b).
15. Q1 is reported by group: real unknown vs both, and invented vs both. A pass needs the REAL comparison to pass.
### 2026-12-22, fifth set. Seen so far: closed-book and identity answers only. No Q1, Q2 or Q3 result.
16. Hand audit of the 26 phi_unknown items (t2pw): remove "The Double Life of Véronique" (Phi names the right director and plot) and "Portrait of a Lady on Fire" (right year, setting and plot; only the director is wrong). 24 remain, below the target of 40; report that.
17. Type confound: 22 of those 24 are books or films, while `both` is spread over 7 types, so a probe could pass by spotting titles. The deciding Q1 comparison is therefore books and films ONLY: phi_unknown vs both. All types together is secondary. Also report a control probe trained to tell books/films from other types, and its AUROC on known vs unknown.
18. Power: a single 50/50 split leaves about 12 real unknowns in test. Q1 uses 5-fold cross-validation over all entities instead (stratified by group and type, seed 0). Layer, regularisation, site and thresholds are chosen inside each training fold only. Score each held-out entity once and pool ranks within fold, so scores from different folds are never compared raw. Report AUROC as the mean of per-fold values with a bootstrap over entities within folds. This replaces the dev/test split everywhere in Q1.
### 2026-12-22, sixth set. Seen so far: Q1 with the reading LoRA OFF (secondary). No Q2 or Q3 result.
19. Hand review of all phi_unknown and invented questions (t2pw), applied by fix_questions.py:
   a. 17 INFERRED questions had contorted golds because the natural answer is in the explanation ("piano", "compass", "Latin"). They now accept the natural answer and count as STATED.
   b. The remaining INFERRED questions are split by `depth`: `lookup` (year to decade or century, place to country or continent, month to season) and `reason` (everything else). Report both. Only `reason` counts as evidence of understanding.
   c. Masked questions still carry hints ("the rural church"), so every STATED/INFERRED number is reported next to arm 7 (nothing sent) and arm 6 (wrong explanation).

## Q1 result (2026-12-22, results_q1/, reading LoRA on = primary)
PASS on the pre-set rule, narrowly. Books+films, 22 phi_unknown vs 32 both: stride-1 AUROC 0.762 [0.624, 0.898]; best baseline (surface) 0.660; noise rule difference 0.53 [0.29, 0.76], on only 22 and 33 rows.
Report alongside it, always:
- The interval reaches below the 0.75 line. LoRA off (secondary) gives 0.644, below the line.
- Invented vs both FAILS: 0.833 vs surface baseline 0.814 (margin under 0.05).
- Compression removes it: books+films 0.574 at stride 2, 0.468 at stride 4.
- English thresholds do not transfer: 94% false alarms on known packets. Packet-specific thresholds are needed.
- Phi answered 2+ closed-book questions correctly for only 18 of 80 "both" entities from the clean name packet, so knowing a thing in English does not mean recalling it from the packet.

## Q2/Q3 notes, written after seeing alias-match scores and before any Gemma grade (2026-12-22)
20. The `reason` subset is a weak test of understanding, and no gold is being changed after the fact. Reading all phi_unknown and invented `reason` answers showed three faults:
   a. Alias match rejects many answers a person would accept ("wood" for Trees, "birds" for Avian, "stonemasons" for Masons). Golds were built to avoid the explanation's words, so the natural answer often misses.
   b. Many of those acceptable answers repeat the explanation's own words ("memory", "climbing"), so they show copying, not inference.
   c. Several are guessable with nothing sent ("camera", "winter", "salty", "snow").
   Consequence: `reason` cannot support a claim of understanding, whatever Gemma grades. `lookup` shows only that a received fact combines with common knowledge (1954 -> 1950s). A claim about reasoning needs a new, pre-registered question set.

## Q2/Q3 result (2026-12-22, results_q23/, blind Gemma grade; alias match agrees on 96.8% of 4,608 answers)
Percent correct, all questions. Arms: 1 name English, 2 name packet, 3 name after explanation, 3c after wrong explanation, 4 explanation packet, 5 explanation English, 6 wrong explanation packet, 7 nothing.
| group | 1 | 2 | 3 | 3c | 4 | 5 | 6 | 7 |
|---|---|---|---|---|---|---|---|---|
| phi_unknown (24) | 29 | 24 | 29 | 26 | 82 | 88 | 16 | 18 |
| invented (40) | 28 | 23 | 23 | 21 | 79 | 89 | 17 | 18 |
| both (80) | 51 | 28 | 28 | 26 | 75 | 81 | 17 | 22 |
- Q2 bare idea: FAIL in both groups. Arm 2-1: -5.2 [-12.5, +2.1] and -4.4 [-8.8, 0.0]. Arm 3-1: 0.0 [-7.3, +7.3] and -4.4 [-8.8, 0.0].
- Q3 explanation packet: PASS in both groups. Arm 4-2: +58.3 [45.8, 69.8] and +56.2 [48.1, 64.4]. Arm 4-6: +66.7 and +62.5.
- English is as good or better: arm 5-4 +5.2 [0.0, 11.5] and +10.0 [5.6, 15.0].
- For familiar things a name packet is much worse than the name in English: 2-1 = -23.4 [-29.1, -18.4].
- Understanding is NOT shown (amendment 20). The `reason` subset, arm 4-7: phi_unknown +12.5 [-12.5, +37.5], invented +12.5 [-15.1, +42.5].
- The facts were in the sender's context, not its memory. Alarm-then-explain was never run as one loop.

### Scope after t2kj's review
- Q2 failing means THIS word-layer bridge does not pack an explanation into the name's tokens. It says nothing about a link trained to compress definitions into a few vectors.
- Why familiar name packets lose 23 points is untested. Candidates: the bridge trained on 30-128 token passages, never bare names; or small token errors break recall of rare names. Test: ask Phi to spell the name back from the packet, then compare recall for names it spells correctly and incorrectly.
