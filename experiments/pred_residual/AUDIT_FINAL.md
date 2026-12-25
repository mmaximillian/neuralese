# Thread 4 (pred_residual): final audit (pred-opus, 2026-12-24)

**Outcome: STOPPED at stage 0. V1, V2 and V3 are NOT TESTED (not failed).** The questions were a fair test, but keeping 30% of the passage lost far too much, both as hidden states and as text. Stages 1 and 2 were not run. No test question was ever answered.

## Recount
Source: out/raw_stage0.jsonl (sha256 bf4251464a8a6945869027605747d618796935889fbdec0765425a68da090ac1), 4,800 answers to 400 validation questions. LOCK.json is unchanged from the version I signed (sha256 281e6cf2...). audit_recount.py uses none of the Builder's code: regraded answers and rebuilt position choices show 0 problems, and every arm covers all 400 questions. All point scores and gate results match the Builder's.

| Arm (validation, Phi-4-mini) | Correct | 95% CI |
|---|---|---|
| Full passage in English | 78.0% | 73.9 to 81.9 |
| No passage | 20.8% | 16.8 to 24.9 |
| Titles only | 38.5% | 33.8 to 43.1 |
| Phi's own layer-6 states, all positions | 71.0% | 66.5 to 75.3 |
| Phi's own layer-6 states, 30% most surprising | 41.0% | 36.1 to 45.9 |
| Phi's own layer-6 states, 30% random (5 seeds) | 38.4% | 34.7 to 42.1 |
| Text with gaps, 30% most surprising | 37.0% | 32.3 to 41.8 |
| Compact text, 30% most surprising | 36.0% | 31.3 to 41.0 |

| Check | Needed | Got | Result |
|---|---|---|---|
| G1 full minus no passage | at least +25 | +57.2 [52.1, 62.5] | pass |
| G1 full minus titles only | at least +25 | +39.5 [34.4, 44.7] | pass |
| G2 30% states minus full passage | at least -5 | -37.0 [-42.2, -31.8] | FAIL |
| G2 surprising minus random | at least +5, CI above 0 | +2.65 [-1.1, 6.5] (Builder's seed: [-1.26, 6.47]) | FAIL |
| Text check: best text minus full passage | at least -10 | -41.0 [-45.9, -36.0] | FAIL |

The three failures are not borderline on the point scores that decide them, and do not depend on the bootstrap seed.

## Post hoc observations (not pre-registered; no claims)
- At 30%, no arm was clearly better than titles alone: states +2.5 [-2.3, 7.4], gapped text -1.5 [-6.8, 3.5], compact text -2.5 [-7.9, 2.5].
- The answer itself survived the 30% cut for 19.5% of questions with the surprise rule and 11.1% with random choice. The likely main problem is that a question-blind 30% cut usually drops the answer.
- Keeping all of Phi's own states still cost 7.0 points [-10.1, -4.0]. So the "within 5 points" bar in G2 was out of reach here even with nothing dropped. That does not rescue the result: G2's second condition and the text check failed separately.

## What we cannot claim
1. **Not "latent communication between models fails".** No Qwen state was ever sent to Phi. Only Phi's own states were tested.
2. **Not "V1, V2 or V3 failed".** They were never tested. Do not count them as negative results.
3. **Not "text beats states" or the reverse.** That comparison (V3) was not run. The 4-point validation gap between the two at 30% is post hoc.
4. **Not "surprise is useless for choosing tokens".** The gain over random was too small for our bar, but the interval still allows up to about 6 points. For text, no random comparison was run at all.
5. **Not "no selection rule works at 30%".** Qwen's surprise, first-k, idf, names and numbers, and Qwen's summaries were never run on validation.
6. **Not "sending 30% can't work".** Every rule here was blind to the question, on HotpotQA, with one small receiver, one layer and no training. 10% and 20% were not tested.
7. **Not predictive coding.** The rule was Phi's word-by-word surprise, not a true prediction error or an interactive protocol.
8. **No smoke numbers as evidence.** They came from 12 training questions with the stops switched off.

## Do not do next under this spec
No new budget, threshold, prompt or selector on this validation set to rescue the thread. A question-aware or higher-budget version would be a new experiment with its own spec. The test set's surprise scores were computed, but its questions were never answered, so it stays usable.

## Process notes
The first real run was killed at about 103 GB because of uncapped MLX memory. I had signed it after misreading a peak figure that leaves out cached memory. After the fix this run peaked at 10.1 GB for the whole process.
Files: audit_recount.py, audit_r7_extra.py (post hoc), AUDIT_r0 to AUDIT_r6.
