# Exp F v2: did Phi understand the message? (DRAFT 2026-12-23; not approved by Max, nothing run)

**Message:** the name as a short sequence of states, one per name token, spliced into Phi.
**Question the check answers:** will Phi's answer from this message be WRONG? (Not: does Phi know the fact in English.)

## Arms
- L0->L0 and L7->L6, side by side. Exp D found L0 better on words, and a name is words. If L0 ties or wins, say plainly that we're sending the name word by word. Pick one on validation as primary.
- Phi reading the name in English: ceiling for both the answers and the check.
- One state, L13->L10: the old method, for comparison.

## Data
- Real facts Qwen gets right, INCLUDING those where Phi's two English prompts disagree.
- New split: test facts come from the old TRAIN pool. They were used to fit earlier maps and probes, but no per-item result on them was ever scored or read. The old test facts move to training. Split by subject. Smoke runs use training facts only, enforced in code.
- Map fitted on all training facts, whether Phi knows them or not, cross-fitted for the probe.
- Never-heard-of-it set: made-up names that Qwen has just been given facts about. Real facts get a filler prefix of matched length in Qwen, so prompt length can't give the set away. Scored separately, never pooled: the bare name can't carry a just-read fact (Exp D: 2.2%), so the right decision there is nearly always "explain".

## Sender baselines, matched to Phi's check
Same number of layers, positions and penalties, plus Qwen's confidence AND entropy, all trained on the SAME target (Phi's answer from the message is wrong).

## Decision
1. CHECK WORKS: within-relation AUROC >= 0.75, unrounded lower bound >= 0.70; at the threshold giving 25% false alarms on validation, catches >= 70% of wrong answers with <= 30% false alarms.
2. RECEIVER ADDS SOMETHING: beats the best sender baseline by >= 0.05, paired interval above 0.
3. If 1 fails: stop. No loop.

## Loop, only if 1 passes
Real explanations are sent, not assumed to work. Report accuracy against the share of facts explained, compared at the SAME share with a random alarm and the matched sender alarm, plus never explain, always explain, and plain English. Also report total states sent: if always explaining costs little more, the check isn't worth having.

## Added after t2kj's second review (2026-12-23, still nothing run)
- **Split:** new test subjects are drawn from the old train pool, stratified by relation, seed fixed. The hash of the sorted subject list is logged here before any model run. Indirect link, stated openly: old train facts helped fit the Stage 1 maps, whose test results led us to change the target.
- **Map pairs:** a token is paired only where both models' tokens END at the same character, skipping each text's first token. This is Exp D's rule (deep_vs_word.py), used identically for L0->L0 and L7->L6, same map type, no vocabulary-table lookup. The message keeps Qwen's own token count, with one placeholder per state.
- **Prefixes:** every name, real or made up, is preceded in Qwen by a sentence that mentions that same name, so the repeat can't give the made-up set away. For real facts the sentence says nothing about the answer. Extra control: made-up names with that same neutral sentence, which separates "just told" from "never heard of". Report how well a probe on Qwen's L7 states tells real from made up. L0 states can't carry a prefix leak.
- **Explanation:** a one-sentence statement of the fact, sent through the same map and layers as the name. No trained bridge anywhere. Report actual states sent for name and explanation, not an assumed ratio.

## Locked before any model run (2026-12-23, approved by Max)
- Split (split_v2.py, seed 2026), sha256 of sorted test subjects and sizes: 31c23c2a9ea070e834f4716866c3dead3faaa755ef68c22824ba2ac4cc97ce4c {'test': 722, 'validation': 508, 'train': 2393, 'map': 6533}
- Map: Exp D's scaled ridge, fitted on tokens after "Fact:" in "The next line is about X.\nFact: <statement>", for every fact outside validation and test, including facts Qwen gets wrong (the map needs words, not correct answers). Train messages use a 5-fold cross-fitted map, folds by subject.
- Primary message arm: whichever of L0->L0 or L7->L6 gives Phi more right answers on VALIDATION.
- Phi's check: probes on layers 12/16/20/24/28, last name position or last prompt token, 3 penalties, plus confidence and entropy = 32 candidates. Sender: Qwen layers 14/18/22/27/31, same positions and penalties, plus confidence and entropy = 32, reading the same question. All trained on "Phi's answer from the message is wrong". One of each is chosen on validation.
- Intervals: 4,000 resamples by subject; verdict uses unrounded numbers. Relations need 5+ right and 5+ wrong in train on both message arms.
- One-state arm: L13->L10 rotation on the last name token; answers only.
- Made-up names: 300 new ones (seed 77), each told and neutral.
- Smoke runs re-split TRAIN only and can't load validation or test.

- Smoke trial (training facts only) finished before the full run; the one code change was to the smoke data list. Nothing on validation or test had been seen.

## Stage 1 v2 result (2026-12-23; recounted from raw rows by audit_v2.py)
- **CHECK WORKS: PASS.** Test: 716 facts, 558 subjects, 424 answered wrongly from the message. AUROC 0.848 [0.807, 0.884]; catch 86.6%, false alarms 28.1%. Holds outside year questions (catch 80.5%, false 26.4%).
- **RECEIVER ADDS: PASS.** +0.126 [0.075, 0.179] over the matched sender check (0.721).
- Told made-up names: Phi's check flags 99.7%, the sender's 19.3%, as you'd expect if the sender can't see that Phi has never met something it knows itself. Caveats: both checks were trained on real facts only; neutral made-up names: 99.7% and 96.7%.
- Primary arm: L0->L0, i.e. the name sent word by word. Deeper L7->L6 is worse: 33.7% vs 41.1% right, -7.5 [-10.9, -4.0]. One state: 43.2%. Name in English: 79.6%. The message itself is still poor; much of what the check catches is a garbled name.
- English ceiling: the run's figure (0.751) was wrong, because relations with too few wrong answers broke the probes. Redone on 11 relations: 0.809 [0.755, 0.857] (ceiling_fix.py). Diagnostic only.

## Stage 2, the loop: locked before running (2026-12-23)
- Message 1: the name, L0->L0. Phi's frozen check decides, with threshold and probe exactly as in Stage 1. If flagged, message 2 replaces message 1: "<statement>\nFact: <name>", read by Qwen and sent as states, one per token.
- Message 2 is sent two ways, both reported. PRIMARY as specified: L0->L0. SECONDARY: L7->L6. Prediction: L0 will fail on years, because digits split differently (Exp D: 3.6% vs 87.5%).
- The statement uses the dataset's answer, which Qwen gave correctly; wording differs from the question.
- Same 716 test facts; no loop answer on them has been seen. Told made-up names (300) are scored separately, never pooled.
- Compared at the SAME share explained: random choice (exact expected value) and the sender's check. Also never explain, always explain (message 2 only), a perfect check, and plain English.
- LOOP HELPS: beats both random and sender choice at the same share, paired intervals above 0.
- WORTH IT: within 5 points of always explaining AND at least 25% fewer states sent per fact, counting message 1 every time. If not, the recommendation is to always explain.
- Smoke uses validation facts.

## Stage 2 result (2026-12-23, results_loop/, recounted from raw rows)
716 test facts, 62.7% explained. % right:

| Explanation sent by | never | random, same share | sender picks | LOOP | always | perfect check |
|---|---|---|---|---|---|---|
| L0->L0 (primary) | 40.8 | 59.3 | 64.0 | 68.4 | 70.3 | 72.8 |
| L7->L6 (secondary) | 40.8 | 70.3 | 81.0 | 85.3 [82.5, 88.0] | 87.8 | 92.9 |

- **LOOP HELPS: PASS both ways.** L0: +9.2 [7.4, 10.9] over random, +4.5 [2.4, 6.6] over sender. L7: +15.0 [12.7, 17.3] and +4.3 [1.6, 7.0].
- **WORTH IT: FAIL both ways.** Accuracy is within 5 points of always explaining (-1.8, -2.5), but the loop saves only 13.2% of states (17.7 vs 20.4 per fact); the bar was 25%.
- Years, always explained: L0 39.7%, L7 85.0%, in the predicted direction. Words: 92.3% vs 89.9%.
- Told made-up names (300), L7: never 0.3, loop 97.0, always 97.3, statement in English 98.7. L0: loop 67.3, always 67.7.
- Statement in English on real facts: 97.8%.
- L7 errors: 57 facts not flagged but wrong; 48 explained but still wrong (some are near misses that our matching rejects, e.g. "the Norwegian author Henrik Ibsen").
- Arithmetic, not a result: at this firing rate the loop would save 25% once explanations reach about 36 states, and never more than 37%.
