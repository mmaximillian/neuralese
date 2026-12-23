# Exp F: the full loop. Stage 1: can Phi tell when it doesn't know what one signal points to?

Owner: t2pw. Written 2026-12-23. Seen so far: only which facts each model answers in English (Exp D cache). No alarm score has been seen. Changes go in dated amendments; no threshold is edited in place.

## Loop
Qwen sends ONE state (layer 13, last token of the name) -> mapped into Phi layer 10 at the placeholder " Entity" -> Phi checks whether it knows the idea -> only if not, Qwen sends an explanation. Stage 1 tests the check only. Stage 2 (the loop) is run only if Stage 1 is USABLE.

## Data
- Plato's Key facts, own train/validation/test splits (no subject is in two splits). Only facts Qwen answers correctly, so the sender always knows.
- Every prompt starts "Fact: ". KNOWN = Phi right in English both with and without that prefix. UNKNOWN = wrong both times. The rest are dropped and counted. UNKNOWN means "Phi can't give this fact", not "never heard of it".
- Relations need 5+ of each class in train. All comparisons are WITHIN relation, so an alarm can't win by learning that birth years are hard.
- NEVER HEARD OF IT: Exp D's 400 made-up test names, bare. Secondary.

## Signal
Rotation + one scale, fitted on train KNOWN facts only. Train signals are cross-fitted in 5 folds, because a map fitted on an item makes that item look unnaturally clean. Validation and test use the full map.

## Alarms (higher = "I don't know this")
- A unsure: 1 - probability of Phi's first answer token, or entropy. No probe.
- B English probe: ridge probe trained on Phi reading ENGLISH names, applied to signals.
- C signal probe: the same, trained on signals.
Probes read Phi layers 12/16/20/24/28 at the entity or the last prompt token. Scores are centred per relation on train. Every choice is made on validation; ONE alarm is locked, then scored on test once.

## Baselines
Surface features of the name; Qwen's own confidence in the answer; a probe on Qwen's raw layer-13 state. The last two ask whether the SENDER could have guessed that Phi wouldn't know.

## Verdicts on test (separate)
1. USABLE: within-relation AUROC >= 0.75 with 95% lower bound >= 0.70, AND at the threshold giving 25% false alarms on validation, it catches >= 70% of UNKNOWN with <= 30% false alarms.
2. PHI'S OWN CHECK: beats the best baseline by >= 0.05, paired interval above 0. If only verdict 1 passes, the loop can still run, but we say the sender could have decided.
If USABLE fails: stop and report. No new alarm is tried on this test set.

## Also reported, never deciding
Each alarm A/B/C on test; the English ceiling (B on English); random-rotation signals (AUROC should be near 0.5); made-up names; how often the signal alone gives Phi the right answer in each group; AUROC for "Phi's answer from the signal is wrong".

## Amendments
1. 2026-12-23, before the full run. The smoke trial (300 facts per split) printed scores for part of the TEST set: 132 known, 18 unknown (locked alarm B 0.616, A 0.742, C 0.707, Qwen confidence 0.820). It should have used validation only. Nothing in the method, thresholds or code was changed after seeing it; the only earlier edit fixed capitalised names. Those items stay in the test set, so the test is not fully unseen.
2. 2026-12-23, Stage 1 result (results_stage1/, stage1.log; audit in audit1.py). Test: 326 known, 76 unknown, 347 subjects. Locked alarm: C, Phi layer 20, last token.
   - USABLE: PASS as run, but on a knife edge. AUROC 0.786, interval [0.700, 0.856]; catch 76.3%, false alarms 25.8%. The code compared the ROUNDED lower bound. Unrounded with 4,000 resamples, it falls between 0.6989 and 0.7045 over six seeds, below 0.70 in two. Read it as borderline.
   - PHI'S OWN CHECK: FAIL. +0.048 [-0.024, 0.126] over a probe on Qwen's raw state (0.738). Qwen's confidence alone gives 0.729. The sender could decide about as well.
   - Controls: random-rotation signals 0.474; surface 0.541; Phi's plain confidence 0.571; English-trained probe on signals 0.692 (needs calibrating per link).
   - UNKNOWN is mostly a wrong detail about someone Phi may well know (Fred Rogers, Stan Getz): 36 of 76 are birth or death years. Outside those, catch is 28/40 and false alarms 66/280. It is not a test of "never heard of it".
   - Made-up names: 90% caught, AUROC 0.930, but Qwen hadn't heard of them either (its confidence alone: 0.949). "Qwen knows it, Phi has never heard of it" is still untested.
   - 101 of 569 test facts were dropped because the two English prompts disagreed. Those are borderline cases, so real use would probably be harder.
   - The signal is the bigger limit. Phi answers from it correctly on 56.1% of KNOWN and 11.8% of UNKNOWN facts. Among answers with no alarm, 160 of 260 (61.5%) are right. If every explanation worked perfectly, explaining the 142 flagged facts would give 302/402 = 75%, against 48% with the signal alone and about 66% when explaining the same number at random.
3. 2026-12-23, after t2kj's review (audit2.py, CPU only, post hoc). **USABLE is downgraded to NOT ESTABLISHED.** On the 252 test facts the smoke trial had not touched: AUROC 0.783 [0.684, 0.870], catch 82.8%, false alarms 33.5%. That misses two parts of the rule (lower bound 0.70, false alarms 30%). The relation mix differs between the two parts, so this isn't proof that it fails, only that the pass leans on rows already seen.
   - Better target (t2kj): "Phi's answer FROM THE SIGNAL is wrong", which is what the loop has to catch. The locked alarm scores 0.725 [0.660, 0.787] and beats Qwen's state by +0.110 [0.048, 0.176] and Qwen's confidence by +0.143 [0.045, 0.247]; on unseen rows, 0.698, +0.121 and +0.239. So Phi may notice something the sender can't: whether the signal arrived well. Exploratory: the target was chosen after seeing results, and every probe was trained on the old target. At the locked threshold it catches only 52.4% of wrong answers.
   - One state supplying a fact Phi lacks: 6/18 on smoke rows but 3/58 on the rest, 9/76 (11.8%) overall. Country 4/10, years 2/48. The 7/18 in the smoke run did not hold up.
   - Accepted: made-up names test "Qwen sent an unfamiliar state"; the sender baselines had fewer configurations than Phi's alarm; the rotation is fitted on KNOWN facts only.
   - Any next stage needs new test facts. This test set is used up.
